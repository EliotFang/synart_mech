"""Tiny inference-only PyTorch regression tests; no training or xTB jobs."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed in this test environment")

from synart_mech.data import load_record
from synart_mech.inference import (
    LedgerExecutor, NeuralPolicy, NeuralScorer, StateFeatureProvider,
    _SourceEncodingCache, chemical_cycle_key, chemical_key, predict, state_from_record,
)
from synart_mech.model import MechanismModel, ModelConfig
from synart_mech.search import Event
from test_learning import fixture


class NeuralBeamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.record = load_record(fixture(self.directory))
        torch.set_num_threads(1)
        self.model = MechanismModel(ModelConfig(d_model=16, heads=2, token_layers=1,
                                               atom_layers=1, fusion_layers=1, decoder_layers=1,
                                               scorer_layers=1, ff_multiplier=2,
                                               max_event_edits=4, dropout=0.)).eval()
        self.state = state_from_record(self.record)

    def test_policy_ranker_share_encoding_without_changing_outputs(self):
        features = self.record["source"]
        kwargs = dict(max_edits=2, center_top_k=4, edit_beam=2, check_valence=False)
        ordinary_policy = NeuralPolicy(self.model, **kwargs)
        ordinary_scorer = NeuralScorer(self.model)
        expected = ordinary_policy.propose(self.state, features, 4)
        expected_scores = [ordinary_scorer.score(self.state, features, event) for event in expected]
        cache = _SourceEncodingCache(self.model)
        policy = NeuralPolicy(self.model, encoding_cache=cache, **kwargs)
        scorer = NeuralScorer(self.model, encoding_cache=cache)
        with mock.patch.object(self.model, "encode", wraps=self.model.encode) as encode:
            actual = policy.propose(self.state, features, 4)
            actual_scores = [scorer.score(self.state, features, event) for event in actual]
        self.assertEqual(encode.call_count, 1)
        self.assertEqual([event.edits for event in actual], [event.edits for event in expected])
        for first, second in zip(actual, expected):
            self.assertAlmostEqual(first.log_probability, second.log_probability, places=6)
        for first, second in zip(actual_scores, expected_scores):
            self.assertAlmostEqual(first, second, places=6)

    def test_encoding_cache_includes_feature_object_and_state_condition(self):
        cache = _SourceEncodingCache(self.model)
        features = self.record["source"]
        changed = copy.deepcopy(self.state)
        changed["condition"] = {"temperature_kelvin": 350., "temperature_mask": True}
        with torch.inference_mode(), mock.patch.object(self.model, "encode", wraps=self.model.encode) as encode:
            first = cache(self.state, features)
            self.assertIs(first, cache(self.state, features))
            cache(changed, features)
            cache(changed, copy.deepcopy(features))
        self.assertEqual(encode.call_count, 3)

    def test_cycle_key_ignores_geometry_but_feature_cache_does_not(self):
        changed = copy.deepcopy(self.state)
        changed.pop("geometry_id")
        self.assertEqual(chemical_cycle_key(self.state), chemical_cycle_key(changed))
        self.assertNotEqual(chemical_key(self.state), chemical_key(changed))
        changed["condition"] = {"temperature_kelvin": 350., "temperature_mask": True}
        self.assertNotEqual(chemical_cycle_key(self.state), chemical_cycle_key(changed))

    def test_predict_zero_budget_does_not_encode_and_ignores_target(self):
        record = dict(self.record, target=object())
        with mock.patch.object(self.model, "encode", side_effect=AssertionError("must not encode")):
            result = predict(self.model, record, max_expansions=0, include_smiles=False,
                             check_valence=False, cache_dir=self.directory / "cache")
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(result["candidates"], [])
        self.assertNotIn("structure", result["source"])
        self.assertEqual(result["search_settings"]["max_expansions"], 0)

    def test_executor_rejects_noninteger_edits_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "integers"):
            LedgerExecutor(False).apply(self.state, Event(((0, 0, .5),), -.1))

    def test_feature_timeout_is_positive_and_finite(self):
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, "timeout"):
                StateFeatureProvider(self.state, self.record["source"],
                                     cache_dir=self.directory / "cache", timeout=timeout)


if __name__ == "__main__":
    unittest.main()
