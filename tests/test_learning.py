"""Integration checks: objective isolation, exact CPU resume, and source-only inference."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from synart_mech.data import load_record
from synart_mech.ledger import apply_event, Edit, Event
from synart_mech.learning import train, load_model, record_objective, tensor_input, canonical_candidates
from synart_mech.model import MechanismModel, ModelConfig
from synart_mech.inference import (predict, state_from_record, chemical_key, LedgerExecutor,
                                   StateFeatureProvider, NeuralScorer)
from synart_mech.search import Event as SearchEvent, FeatureUnavailableError


def fixture(directory):
    """Explicit-atom OH- + HCl -> H2O + Cl-; artificial descriptors, not QM claims."""
    rng = np.random.default_rng(17)
    n = 4
    be = np.diag([6, 0, 6, 0]).astype(np.float32)
    be[0, 1] = be[1, 0] = 1
    be[2, 3] = be[3, 2] = 1
    values = {"be": be, "atomic_numbers": np.array([8, 1, 17, 1]),
              "atom_maps": np.arange(1, 5), "atom_stereo": np.zeros(n, dtype=np.int64),
              "component_id": np.array([0, 0, 1, 1]),
              "coordinates": rng.normal(size=(n, 3)).astype(np.float32),
              "frames": np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)),
              "frame_quality": np.full(n, 2, dtype=np.int64), "geometry_mask": np.ones(n, bool),
              "modality_mask": np.ones((n, 3), bool)}
    for name, width in (("esp", 5), ("steric", 5), ("orbital", 8)):
        values[name] = rng.normal(size=(n, 3, width)).astype(np.float32)
        values[name + "_mask"] = np.ones((n, 3), dtype=bool)
    values["orbital"][..., 7] = 1
    values["orbital_direction_mask"] = np.ones((n, 3), dtype=bool)
    edits = Event((Edit(0, 0, -2), Edit(0, 3, 1), Edit(2, 2, 2), Edit(2, 3, -1)))
    target = copy.deepcopy(values)
    target["be"] = apply_event(be, edits)
    np.savez_compressed(directory / "source.npz", **values)
    np.savez_compressed(directory / "target.npz", **target)
    manifest = directory / "training.jsonl"
    manifest.write_text("\n".join(json.dumps({"source": "source.npz", "target": "target.npz",
                                            "sequence_id": str(i)}) for i in range(2)), encoding="utf-8")
    return manifest


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = fixture(self.root)
        torch.set_num_threads(1)
        self.model_config = dict(d_model=16, heads=2, token_layers=1, atom_layers=1,
                                fusion_layers=1, decoder_layers=1, scorer_layers=1,
                                ff_multiplier=2, max_event_edits=8, dropout=.1)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, folder, steps):
        return dict(train_manifest=str(self.manifest), output_dir=str(self.root / folder),
                    model=self.model_config, device="cpu", precision="fp32", seed=7,
                    epochs=2, max_steps=steps, batch_size=1, accumulation_steps=1,
                    data_workers=0, cpu_threads=1, save_every_steps=1)

    def test_cpu_resume_same_update_as_uninterrupted(self):
        validation = self.root / "validation.jsonl"
        validation.write_text(json.dumps({"source": "source.npz", "target": "target.npz", "sequence_id": "validation"}), encoding="utf-8")
        full_config, first_config, resumed_config = self.config("full", 4), self.config("split", 1), self.config("split", 4)
        for config in (full_config, first_config, resumed_config):
            config["validation_manifest"] = str(validation)
        train(full_config)
        train(first_config)
        train(resumed_config, resume=self.root / "split" / "last.pt")
        full, _ = load_model(self.root / "full" / "last.pt")
        split, state = load_model(self.root / "split" / "last.pt")
        self.assertEqual(state["progress"]["optimizer_step"], 4)
        for key, value in full.state_dict().items():
            torch.testing.assert_close(value, split.state_dict()[key], rtol=0, atol=0, msg=key)

    def test_source_only_inputs_and_gradients(self):
        record = load_record(self.manifest)
        batch = tensor_input(record)
        self.assertNotIn("be", batch["source"])
        self.assertNotIn("target_be", batch)
        model = MechanismModel(ModelConfig(**self.model_config))
        loss, metrics = record_objective(model, record)
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(metrics["feasibility_supervised"])
        loss.backward()
        for name in ("esp", "steric", "orbital"):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.encoders[name].parameters() if p.grad is not None), 0)

    def test_failed_candidate_is_not_positive_policy_label(self):
        record = load_record(self.manifest)
        record.update(feasibility_label=0, feasibility_mask=True)
        model = MechanismModel(ModelConfig(**self.model_config))
        loss, metrics = record_objective(model, record, train_feasibility=True)
        self.assertFalse(metrics["generator_supervised"])
        self.assertEqual(metrics["policy_loss"], 0)
        self.assertGreater(metrics["feasibility_loss"], 0)
        loss.backward()

    def test_resume_rejects_changed_data(self):
        train(self.config("split", 1))
        with self.manifest.open("a") as stream:
            stream.write("\n" + json.dumps({"source": "source.npz", "target": "target.npz"}))
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            train(self.config("split", 2), resume=self.root / "split" / "last.pt")

    def test_generation_needs_no_target_and_reports_uncalibrated(self):
        record = load_record(self.manifest)
        model = MechanismModel(ModelConfig(**self.model_config))
        result = predict(model, {"source": record["source"], "condition": record["condition"]},
                         beam_width=2, center_top_k=4, max_edits=2, edit_beam=2,
                         check_valence=False, cache_dir=self.root / "cache")
        self.assertIn("not calibrated", result["scope"])
        self.assertIsInstance(result["candidates"], list)
        for candidate in result["candidates"]:
            np.testing.assert_equal(np.sum(candidate["state"]["be"]), np.sum(record["source"]["be"]))

    def test_fresh_state_features_required(self):
        record = load_record(self.manifest)
        state = state_from_record(record)
        provider = StateFeatureProvider(state, record["source"], cache_dir=self.root / "cache")
        edits = tuple((e.i, e.j, e.delta) for e in record["event"].edits)
        next_state = LedgerExecutor(False).apply(state, SearchEvent(edits, -1.0))
        self.assertNotEqual(chemical_key(next_state), chemical_key(state))
        with self.assertRaises(FeatureUnavailableError):
            provider.get(next_state)

    def test_explicit_stop_can_complete_route_but_is_disabled_by_default(self):
        record = load_record(self.manifest)
        model = MechanismModel(ModelConfig(**self.model_config))
        result = predict(model, record, beam_width=2, max_steps=2, center_top_k=4,
                         max_edits=1, edit_beam=2, check_valence=False,
                         cache_dir=self.root / "cache", enable_stop=True)
        self.assertGreaterEqual(len(result["completed_routes"]), 1)
        self.assertTrue(result["completed_routes"][0]["steps"][-1]["terminal"])

    def test_resume_hyperparameters_and_weights_only_protect_existing_run(self):
        config = self.config("split", 1)
        train(config)
        with self.assertRaisesRegex(ValueError, "fresh output_dir"):
            train(config, resume=self.root / "split" / "last.pt", weights_only=True)
        changed = dict(config, learning_rate=.001)
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            train(changed, resume=self.root / "split" / "last.pt")

    def test_canonical_grammar_contains_targets_and_forbids_inverse_prefix(self):
        record = load_record(self.manifest)
        edits = [(e.i, e.j, e.delta) for e in record["event"].edits]
        for length, action in enumerate(edits):
            candidates = canonical_candidates(record["source"]["be"], edits[:length])
            self.assertIn(action, candidates)
            if length:
                i, j, delta = edits[length - 1]
                self.assertNotIn((i, j, -delta), candidates)
                self.assertTrue(all(x[:2] >= (i, j) for x in candidates))

    def test_ranking_invariant_to_common_source_offset_and_feasibility_hidden(self):
        record = load_record(self.manifest)
        state = state_from_record(record)
        model = MechanismModel(ModelConfig(**self.model_config))
        scorer = NeuralScorer(model)
        event = SearchEvent(tuple((e.i, e.j, e.delta) for e in record["event"].edits), -1)
        reference = scorer.score(state, record["source"], event)
        original = model.score_events
        def offset(*args, **kwargs):
            result = original(*args, **kwargs)
            result["ranking_score"] = result["ranking_score"] + 20
            return result
        model.score_events = offset
        self.assertAlmostEqual(reference, scorer.score(state, record["source"], event), places=5)
        self.assertFalse(scorer.feasibility(state, record["source"], event)["available"])

    def test_chemical_change_does_not_claim_remote_cip_retention(self):
        record = load_record(self.manifest)
        state = state_from_record(record)
        state["atom_stereo"][:] = 1
        event = SearchEvent(tuple((e.i, e.j, e.delta) for e in record["event"].edits), -1)
        output = LedgerExecutor(False).apply(state, event)
        self.assertTrue(np.all(output["atom_stereo"] == 0))

    def test_checkpoint_counts_only_labels_actually_used_for_updates(self):
        rows = [{"source": "source.npz", "target": "source.npz", "is_stop_label": True},
                {"source": "source.npz", "target": "target.npz", "is_stop_label": False}]
        self.manifest.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
        config = self.config("stop_partial", 1)
        config.update(train_stop=True, max_records=1)
        train(config)
        _, saved = load_model(self.root / "stop_partial" / "last.pt")
        counts = saved["supervision"]["stop_labels_seen"]
        self.assertEqual(counts, {"0": 0, "1": 1})
        self.assertFalse(saved["supervision"]["feasibility_labels_seen"].get("1", 0))


if __name__ == "__main__":
    unittest.main()
