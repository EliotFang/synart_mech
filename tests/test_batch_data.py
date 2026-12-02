"""Batching contracts. Authored for user-run validation; no quantum dependency."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler

from synart_mech.batching import BucketBatchSampler, collate_records
from synart_mech.data import ReactionDataset, read_npz_atom_count
from synart_mech.ledger import Edit, Event, apply_event


def record(n=3, lengths=(2, 3, 4), index=0, changed=True):
    source = {"atomic_numbers": np.full(n, 6, dtype=np.int64),
              "atom_maps": np.arange(1, n + 1, dtype=np.int64),
              "atom_stereo": np.zeros(n, dtype=np.int64),
              "atom_stereo_verified_mask": np.zeros(n, dtype=bool),
              "component_id": np.zeros(n, dtype=np.int64),
              "coordinates": np.zeros((n, 3), dtype=np.float32),
              "frames": np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)),
              "frame_quality": np.full(n, 2, dtype=np.int64),
              "geometry_mask": np.ones(n, dtype=bool),
              "modality_mask": np.ones((n, 3), dtype=bool),
              "be": np.eye(n, dtype=np.float32) * 4}
    for name, length, width in zip(("esp", "steric", "orbital"), lengths, (5, 5, 8)):
        source[name] = np.ones((n, length, width), dtype=np.float32)
        source[name + "_mask"] = np.ones((n, length), dtype=bool)
    source["orbital_direction_mask"] = np.ones((n, lengths[2]), dtype=bool)
    event = Event((Edit(0, 0, -2), Edit(1, 1, 2))) if changed else Event()
    return {"source": source, "target_be": apply_event(source["be"], event),
            "target_secret": np.ones(123), "event": event, "status": event.status,
            "condition": {"temperature_kelvin": 0., "temperature_mask": False},
            "feasibility_label": None, "feasibility_mask": False,
            "is_stop_label": None, "_record_index": index}


class CollationTests(unittest.TestCase):
    def test_padded_source_masks_and_target_isolation(self):
        first, second = record(3, index=10), record(5, (4, 5, 6), index=20)
        first["source"]["target_secret"] = np.ones((3, 17))
        batch = collate_records([first, second], pad_atoms_to=8,
                                pad_tokens_to={"esp": 6, "steric": 7, "orbital": 8})
        inputs, source = batch["inputs"], batch["inputs"]["source"]
        self.assertEqual(tuple(source["esp"].shape), (2, 8, 6, 5))
        self.assertEqual(tuple(batch["be"].shape), (2, 8, 8))
        self.assertEqual(inputs["atom_mask"].sum(-1).tolist(), [3, 5])
        self.assertFalse(source["esp_mask"][0, 3:].any())
        self.assertFalse(source["esp_mask"][0, :3, 2:].any())
        self.assertFalse(source["orbital_direction_mask"][0, :3, 4:].any())
        self.assertFalse(source["modality_mask"][0, 3:].any())
        self.assertFalse(source["coordinates"][0, 3:].any())
        for key in ("be", "target_be", "target_secret", "atom_maps"):
            self.assertNotIn(key, source)
            self.assertNotIn(key, inputs)
        self.assertEqual(batch["record_indices"].tolist(), [10, 20])
        self.assertEqual(batch["atom_counts"].tolist(), [3, 5])

    def test_prefixes_have_no_future_edits_and_empty_is_not_stop(self):
        batch = collate_records([record(), record(changed=False)])
        self.assertEqual(tuple(batch["prefix_inputs"].shape), (2, 3, 2, 3))
        self.assertFalse(batch["prefix_mask"][0, 0].any())
        self.assertEqual(batch["prefix_mask"][0, 1].tolist(), [True, False])
        self.assertEqual(batch["prefix_inputs"][0, 1, 1].tolist(), [0, 0, 0])
        self.assertTrue(torch.equal(batch["prefix_inputs"][0, 2], batch["events"][0]))
        self.assertEqual(batch["prefix_step_mask"][1].tolist(), [True, False, False])
        self.assertFalse(batch["stop_mask"].any())
        self.assertTrue(batch["generator_mask"].all())
        self.assertEqual(batch["center_targets"][0].tolist(), [1., 1., 0.])

    def test_zero_weight_ddp_filler_contributes_no_supervision(self):
        item = record(changed=False)
        item.update(_sample_weight=0., feasibility_label=1, feasibility_mask=True, is_stop_label=True)
        batch = collate_records([item])
        self.assertEqual(batch["sample_weight"].tolist(), [0.])
        for name in ("generator_mask", "feasibility_mask", "stop_mask", "prefix_step_mask"):
            self.assertFalse(batch[name].any())
        self.assertTrue(batch["inputs"]["atom_mask"].all())

    def test_explicit_failure_and_stop_do_not_teach_generation(self):
        failure = record()
        failure.update(feasibility_label=0, feasibility_mask=True)
        terminal = record(changed=False)
        terminal["is_stop_label"] = True
        batch = collate_records([failure, terminal])
        self.assertEqual(batch["generator_mask"].tolist(), [False, False])
        self.assertEqual(batch["feasibility_mask"].tolist(), [True, False])
        self.assertEqual(batch["stop_mask"].tolist(), [False, True])
        self.assertEqual(batch["stop_labels"].tolist(), [0., 1.])
        failure["is_stop_label"] = True
        with self.assertRaisesRegex(ValueError, "STOP"):
            collate_records([failure])

    def test_center_and_ranking_masks_exclude_padding_failure_and_filler(self):
        real = record(3)
        failed = record(5)
        failed.update(feasibility_label=0, feasibility_mask=True)
        filler = record(4)
        filler["_sample_weight"] = 0.
        batch = collate_records([real, failed, filler], pad_atoms_to=6)
        self.assertEqual(tuple(batch["center_mask"].shape), (3, 6))
        self.assertEqual(batch["center_mask"].tolist(),
                         [[True, True, True, False, False, False],
                          [False] * 6, [False] * 6])
        self.assertEqual(batch["ranking_mask"].tolist(), [True, False, False])
        self.assertTrue(torch.equal(batch["center_mask"],
                                    batch["inputs"]["atom_mask"] & batch["generator_mask"][:, None]))
    def test_missing_and_extra_conditions_use_explicit_masks(self):
        first, second = record(), record()
        first["condition"] = {"temperature_kelvin": 315., "temperature_mask": True}
        first["conditions"], first["condition_mask"] = [4., float("nan")], [True, False]
        batch = collate_records([first, second])
        inputs = batch["inputs"]
        self.assertEqual(inputs["temperature_kelvin"].tolist(), [315., 0.])
        self.assertEqual(inputs["temperature_mask"].tolist(), [True, False])
        self.assertEqual(inputs["conditions"].tolist(), [[4., 0.], [0., 0.]])
        self.assertEqual(inputs["condition_mask"].tolist(), [[True, False], [False, False]])
        first.pop("condition_mask")
        with self.assertRaisesRegex(ValueError, "condition_mask"):
            collate_records([first])

    def test_limits_and_stereo_are_errors_not_skips(self):
        item = record()
        with self.assertRaisesRegex(ValueError, "max_atoms"):
            collate_records([item], max_atoms=2)
        with self.assertRaisesRegex(ValueError, "max_event_edits"):
            collate_records([item], max_event_edits=1)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            collate_records([item], pad_tokens_to=1)
        item["status"] = "stereo_changed"
        with self.assertRaisesRegex(ValueError, "stereo_changed"):
            collate_records([item])


class BucketSamplerTests(unittest.TestCase):
    def test_distributed_real_coverage_exactly_once_with_zero_weight_fillers(self):
        counts = np.array([5, 6, 70, 100, 200, 300, 301])
        samplers = [BucketBatchSampler(range(len(counts)), counts, batch_size=2,
                    num_replicas=3, rank=rank, shuffle=False) for rank in range(3)]
        batches = [list(sampler) for sampler in samplers]
        self.assertTrue(all(isinstance(s, DistributedSampler) for s in samplers))
        self.assertEqual([len(x) for x in batches], [2, 2, 2])
        real = [i for rank_batches in batches for batch in rank_batches for i, weight in batch if weight > 0]
        dummy = [(i, weight) for rank_batches in batches for batch in rank_batches for i, weight in batch if weight == 0]
        self.assertEqual(sorted(real), list(range(len(counts))))
        self.assertEqual(len(set(real)), len(counts))
        self.assertTrue(dummy)
        self.assertTrue(all(len(sampler) == len(rank_batches) for sampler, rank_batches in zip(samplers, batches)))

    def test_budget_uses_padded_atom_count_and_keeps_large_singleton(self):
        counts = np.array([10, 60, 61, 129, 300])
        batches = list(BucketBatchSampler(range(5), counts, batch_size=10, token_budget=100, shuffle=False))
        self.assertEqual(sorted(i for b in batches for i, w in b if w > 0), list(range(5)))
        for batch in batches:
            cost = max(counts[i] for i, _ in batch) * len(batch)
            self.assertTrue(cost <= 100 or len(batch) == 1)
        self.assertTrue(any(batch == [(4, 1.0)] for batch in batches))

    def test_epoch_reproducible_and_empty_dataset_supported(self):
        counts = np.arange(1, 65)
        sampler = BucketBatchSampler(range(64), counts, batch_size=4, seed=20)
        initial = list(sampler)
        sampler.set_epoch(1)
        changed = list(sampler)
        sampler.set_epoch(1)
        self.assertEqual(changed, list(sampler))
        self.assertNotEqual(initial, changed)
        empty = BucketBatchSampler([], np.array([], dtype=np.int64), batch_size=4, num_replicas=2, rank=1)
        self.assertEqual(len(empty), 0)
        self.assertEqual(list(empty), [])


class HeaderIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "training.jsonl"

    def test_header_does_not_open_quantum_payload_or_target(self):
        source = self.root / "source.npz"
        np.savez_compressed(source, atomic_numbers=np.arange(1, 10), orbital=np.array([object()], dtype=object))
        self.manifest.write_text(json.dumps({"source": "source.npz", "target": "missing.npz"}) + "\n", encoding="utf-8")
        dataset = ReactionDataset(self.manifest)
        with mock.patch("synart_mech.data.load_state", side_effect=AssertionError("Unexpected feature read")):
            self.assertEqual(dataset.atom_counts().tolist(), [9])
        self.assertEqual(read_npz_atom_count(source), 9)

    def test_atomic_cache_is_reused_and_manifest_change_invalidates(self):
        for name, n in (("a", 3), ("b", 5)):
            np.savez_compressed(self.root / (name + ".npz"), atomic_numbers=np.ones(n, dtype=np.int64))
        self.manifest.write_text(json.dumps({"source": "a.npz"}) + "\n", encoding="utf-8")
        cache = self.root / "atom-index.npz"
        self.assertEqual(ReactionDataset(self.manifest).atom_counts(cache).tolist(), [3])
        with mock.patch("synart_mech.data.read_npz_atom_count", side_effect=AssertionError("Cache miss")):
            self.assertEqual(ReactionDataset(self.manifest).atom_counts(cache).tolist(), [3])
        self.manifest.write_text(json.dumps({"source": "b.npz"}) + "\n", encoding="utf-8")
        self.assertEqual(ReactionDataset(self.manifest).atom_counts(cache).tolist(), [5])
        self.assertFalse(list(self.root.glob(".atom-index-*.tmp")))

    def test_limit_never_visits_later_sources(self):
        np.savez_compressed(self.root / "a.npz", atomic_numbers=np.ones(3, dtype=np.int64))
        self.manifest.write_text(json.dumps({"source": "a.npz"}) + "\n" + json.dumps({"source": "missing.npz"}) + "\n", encoding="utf-8")
        self.assertEqual(ReactionDataset(self.manifest).atom_counts(limit=1).tolist(), [3])
        self.assertEqual(ReactionDataset(self.manifest).atom_counts(limit=0).tolist(), [])

    def test_index_cache_cannot_overwrite_manifest_or_molecule(self):
        source = self.root / "source.npz"
        np.savez_compressed(source, atomic_numbers=np.ones(3, dtype=np.int64))
        self.manifest.write_text(json.dumps({"source": "source.npz"}) + "\n", encoding="utf-8")
        dataset = ReactionDataset(self.manifest)
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "manifest"):
            dataset.atom_counts(self.manifest)
        with self.assertRaises(FileExistsError):
            dataset.atom_counts(source, limit=0)
        self.assertEqual(source.read_bytes(), original)
    def test_weighted_dataset_index_preserves_record_identity(self):
        item = record()
        np.savez_compressed(self.root / "source.npz", **item["source"])
        np.savez_compressed(self.root / "target.npz", be=item["target_be"],
                            atomic_numbers=item["source"]["atomic_numbers"], atom_maps=item["source"]["atom_maps"])
        self.manifest.write_text(json.dumps({"source": "source.npz", "target": "target.npz"}) + "\n", encoding="utf-8")
        dataset = ReactionDataset(self.manifest)
        loaded = dataset[(0, 0.)]
        self.assertEqual(loaded["_record_index"], 0)
        self.assertEqual(loaded["_sample_weight"], 0.)
        self.assertEqual(dataset[-1]["_record_index"], 0)
        self.assertEqual(dataset[0]["_sample_weight"], 1.)
        with self.assertRaises(ValueError):
            dataset[(0, -1)]
        with self.assertRaises(IndexError):
            dataset[1]


if __name__ == "__main__":
    unittest.main()



