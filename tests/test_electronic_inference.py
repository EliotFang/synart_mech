"""Bounded CPU-only inference contracts for external electronic constraints.

No checkpoints, training, real descriptors, xTB, or dataset downloads are used.
The deterministic decoder lets these tests check the actual probability scale
and multi-edit prefix behavior without depending on randomly initialized weights.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed in this test environment")

from synart_mech.inference import LedgerExecutor, NeuralPolicy, predict, state_from_record
from synart_mech.learning import canonical_candidates, edit_tensor
from synart_mech.search import Event


PROTON_TRANSFER = ((0, 0, -2), (0, 3, 1), (2, 2, 2), (2, 3, -1))


def reaction_record():
    """Explicit-atom OH- + HCl, with artificial source-only descriptors."""
    count = 4
    be = np.diag([6, 0, 6, 0]).astype(np.float32)
    be[0, 1] = be[1, 0] = 1
    be[2, 3] = be[3, 2] = 1
    source = {
        "be": be,
        "atomic_numbers": np.array([8, 1, 17, 1]),
        "atom_maps": np.arange(1, count + 1),
        "atom_stereo": np.zeros(count, dtype=np.int64),
        "coordinates": np.zeros((count, 3), dtype=np.float32),
        "frames": np.tile(np.eye(3, dtype=np.float32), (count, 1, 1)),
        "component_id": np.array([0, 0, 1, 1]),
        "geometry_mask": np.ones(count, bool),
        "frame_quality": np.ones(count, dtype=np.int64),
        "modality_mask": np.ones((count, 3), bool),
    }
    for name, width in (("esp", 5), ("steric", 5), ("orbital", 8)):
        source[name] = np.zeros((count, 2, width), dtype=np.float32)
        source[name + "_mask"] = np.ones((count, 2), dtype=bool)
    return {"source": source, "condition": {}, "target": object()}


class ScriptedModel(torch.nn.Module):
    """Only the chosen edit path and COMMIT have finite logits."""

    def __init__(self, path=PROTON_TRANSFER):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.125), requires_grad=False)
        self.config = SimpleNamespace(max_event_edits=8)
        self.path = tuple(path)
        self.encoded_inputs = []
        self.scored_events = []
        self.decoded_prefixes = []

    def encode(self, inputs):
        self.encoded_inputs.append(inputs)
        return inputs["atom_mask"].sum(-1)

    def propose(self, encoding):
        return torch.arange(int(encoding[0]), dtype=torch.float32)[None]

    def stop_logit(self, encoding):
        return torch.tensor([-2.0])

    def decode(self, encoding, prefix, prefix_mask, candidates, candidate_mask):
        prefix_values = tuple(tuple(x) for x in prefix[0, prefix_mask[0]].tolist())
        candidate_values = [tuple(x) for x in candidates[0, candidate_mask[0]].tolist()]
        self.decoded_prefixes.append(prefix_values)
        logits = torch.full((1, len(candidate_values) + 1), -torch.inf)
        logits[0, -1] = -0.75
        if prefix_values == self.path[:len(prefix_values)] and len(prefix_values) < len(self.path):
            desired = self.path[len(prefix_values)]
            if desired in candidate_values:
                logits[0, candidate_values.index(desired)] = 1.25
        return {"action_logits": logits}

    def score_events(self, encoding, edits, edit_mask):
        values = tuple(tuple(x) for x in edits[0, edit_mask[0]].tolist())
        self.scored_events.append(values)
        return {"ranking_score": torch.tensor([len(values) / 10.]),
                "feasibility_logit": torch.tensor([0.0])}


class RepairPathModel(ScriptedModel):
    """Beam chooses a too-long path; the shorter repaired path is still scoreable."""

    def __init__(self):
        super().__init__((PROTON_TRANSFER[0], PROTON_TRANSFER[1],
                          (2, 2, 1), (2, 2, 1), PROTON_TRANSFER[-1]))

    def decode(self, encoding, prefix, prefix_mask, candidates, candidate_mask):
        result = super().decode(encoding, prefix, prefix_mask, candidates, candidate_mask)
        values = tuple(tuple(x) for x in prefix[0, prefix_mask[0]].tolist())
        actions = [tuple(x) for x in candidates[0, candidate_mask[0]].tolist()]
        if values == PROTON_TRANSFER[:2] and (2, 2, 2) in actions:
            result["action_logits"][0, actions.index((2, 2, 2))] = 0.25
        elif values == PROTON_TRANSFER[:3] and PROTON_TRANSFER[-1] in actions:
            result["action_logits"][0, actions.index(PROTON_TRANSFER[-1])] = 0.5
        return result


def policy_signature(events):
    return [(event.edits, event.log_probability, event.terminal) for event in events]


def legacy_teacher_forced_logp(model, state, edits):
    """Independent reference: same old grammar, center set, and COMMIT mask."""
    encoding = torch.tensor([len(state["be"])])
    centers = list(range(len(state["be"])))
    executor = LedgerExecutor(check_valence=False)
    prefix = ()
    total = 0.0
    for next_edit in tuple(edits) + (None,):
        candidates = canonical_candidates(state["be"], prefix, centers)
        prefix_t, prefix_mask = edit_tensor(prefix, "cpu")
        candidates_t, candidate_mask = edit_tensor(candidates, "cpu")
        logits = model.decode(encoding, prefix_t, prefix_mask, candidates_t, candidate_mask)["action_logits"][0].float()
        try:
            executor.apply(state, Event(prefix, total))
        except ValueError:
            logits[-1] = -torch.inf
        index = len(candidates) if next_edit is None else candidates.index(next_edit)
        total += float(logits.log_softmax(-1)[index])
        if next_edit is not None:
            prefix += (next_edit,)
    return total


class ElectronicInferenceTests(unittest.TestCase):
    def setUp(self):
        self.record = reaction_record()
        self.state = state_from_record(self.record)

    def make_policy(self, mode=None, *, max_edits=4, model=None):
        options = {} if mode is None else {"electronic_constraints": {"mode": mode}}
        return NeuralPolicy(model or ScriptedModel(), max_edits=max_edits,
                            center_top_k=4, edit_beam=1, check_valence=False, **options)

    def test_omitted_off_and_audit_preserve_candidate_edits_and_probabilities(self):
        expected = self.make_policy().propose(self.state, self.record["source"], 20)
        for mode in ("off", "audit"):
            with self.subTest(mode=mode):
                actual = self.make_policy(mode).propose(self.state, self.record["source"], 20)
                self.assertEqual(policy_signature(actual), policy_signature(expected))

    def test_enforce_rejects_bad_commit_but_continues_same_prefix(self):
        policy = self.make_policy("enforce")
        actual = policy.propose(self.state, self.record["source"], 20)
        by_edits = {event.edits: event for event in actual}
        # At prefix length 2 the H has two bonds and charge -1. It is not
        # a valid output, but the last two edits complete a normal acid-base step.
        self.assertNotIn(PROTON_TRANSFER[:2], by_edits)
        self.assertIn(PROTON_TRANSFER, by_edits)
        self.assertIn(PROTON_TRANSFER[:2], policy.model.decoded_prefixes)
        self.assertIn(PROTON_TRANSFER[:3], policy.model.decoded_prefixes)

    def test_constraint_filter_does_not_renormalize_legacy_action_probabilities(self):
        original = self.make_policy().propose(self.state, self.record["source"], 20)
        constrained = self.make_policy("enforce").propose(self.state, self.record["source"], 20)
        expected = next(x for x in original if x.edits == PROTON_TRANSFER)
        actual = next(x for x in constrained if x.edits == PROTON_TRANSFER)
        self.assertAlmostEqual(expected.log_probability, actual.log_probability, places=6)
        self.assertAlmostEqual(actual.log_probability,
                               legacy_teacher_forced_logp(ScriptedModel(), self.state, PROTON_TRANSFER), places=6)

    def test_executor_applies_strict_checks_only_in_enforce_or_repair(self):
        invalid = Event(PROTON_TRANSFER[:2], -1.0)
        for mode in ("off", "audit"):
            result = LedgerExecutor(False, electronic_constraints={"mode": mode}).apply(self.state, invalid)
            self.assertEqual(result["be"][0, 3], 1)
            self.assertEqual(result["be"][2, 3], 1)
        for mode in ("enforce", "repair"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                LedgerExecutor(False, electronic_constraints={"mode": mode}).apply(self.state, invalid)

    def test_empty_result_is_not_fabricated_stop_or_completed_mechanism(self):
        result = predict(ScriptedModel(), self.record, max_edits=2, center_top_k=4,
                         edit_beam=1, beam_width=5, max_expansions=20,
                         electronic_constraints={"mode": "enforce"},
                         check_valence=False, include_smiles=False)
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["search_settings"]["stop_enabled"])

    def test_constraints_do_not_encode_be_target_or_modify_model_weights(self):
        model = ScriptedModel()
        before = copy.deepcopy(model.state_dict())
        source_before = copy.deepcopy(self.record["source"])
        result = predict(model, self.record, max_edits=4, center_top_k=4,
                         edit_beam=1, beam_width=5, max_expansions=20,
                         electronic_constraints={"mode": "enforce"},
                         check_valence=False, include_smiles=False)
        self.assertTrue(result["candidates"])
        self.assertEqual(len(model.encoded_inputs), 1)
        for inputs in model.encoded_inputs:
            self.assertNotIn("target", inputs)
            self.assertNotIn("target_be", inputs)
            self.assertNotIn("be", inputs["source"])
            for modality in ("esp", "steric", "orbital"):
                torch.testing.assert_close(inputs["source"][modality][0],
                                           torch.as_tensor(source_before[modality]))
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        for key, value in source_before.items():
            np.testing.assert_array_equal(value, self.record["source"][key])

    def test_repaired_structure_is_teacher_forced_and_ranked_as_its_new_event(self):
        model = RepairPathModel()
        corrected = LedgerExecutor(False).apply(self.state, Event(PROTON_TRANSFER, 0.0))
        repair_result = {"status": "repaired_unique", "candidates": [{
            "state": corrected, "kind": "test_hydrogen_assignment", "changes": []}],
            "diagnostics": {}}
        with mock.patch("synart_mech.electronic_repair.repair_state", return_value=repair_result) as repair:
            result = predict(model, self.record, max_edits=4, center_top_k=4,
                             edit_beam=1, beam_width=5, max_expansions=20,
                             electronic_constraints={"mode": "repair"},
                             check_valence=False, include_smiles=False)
        self.assertTrue(repair.called)
        found = [candidate for candidate in result["candidates"]
                 if tuple(tuple(x) for x in candidate["edits"]) == PROTON_TRANSFER]
        self.assertEqual(len(found), 1)
        expected = legacy_teacher_forced_logp(RepairPathModel(), self.state, PROTON_TRANSFER)
        parent_logp = legacy_teacher_forced_logp(RepairPathModel(), self.state, PROTON_TRANSFER[:2])
        actual = found[0]["policy_log_probability"]
        self.assertAlmostEqual(actual, expected, places=6)
        self.assertGreater(abs(actual - parent_logp), 0.1)
        self.assertIn(PROTON_TRANSFER, model.scored_events)
        self.assertNotIn(PROTON_TRANSFER[:2], model.scored_events)
        self.assertAlmostEqual(found[0]["ranking_score"], len(PROTON_TRANSFER) / 10., places=6)
        np.testing.assert_array_equal(found[0]["state"]["be"], corrected["be"])

    def test_repair_outside_original_center_set_cannot_be_silently_scored(self):
        # A source-global repair is not automatically an action the policy can
        # generate under its own center restriction. No parent score is reused.
        model = ScriptedModel()
        policy = self.make_policy("repair", model=model)
        corrected = LedgerExecutor(False).apply(self.state, Event(PROTON_TRANSFER, 0.0))
        encoding = torch.tensor([4])
        with self.assertRaises(ValueError):
            policy._rescore_repair(encoding, self.state, corrected,
                                   [0, 1], torch.device("cpu"), 0.0)


if __name__ == "__main__":
    unittest.main()
