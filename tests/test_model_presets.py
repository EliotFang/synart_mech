"""User-run preset, sharing and checkpoint regressions; not run during editing.

Run from the project directory:
    python -m unittest discover -s tests -p test_model_presets.py -v
Parameter totals are tested on the meta device: no full-size model allocation
or GPU benchmark is needed. Small functional tests use CPU tensors.
"""
import copy
from dataclasses import replace
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest import mock

import torch

from synart_mech.model import (MechanismModel, ModelConfig, estimate_parameter_count,
                              load_model_presets, resolve_model_config)


def tiny_config(**overrides):
    fields = dict(d_model=16, heads=4, token_layers=2, atom_layers=2,
                  fusion_layers=2, decoder_layers=2, scorer_layers=1,
                  ff_multiplier=2, dropout=0.0, token_chunk_size=3,
                  max_event_edits=4)
    fields.update(overrides)
    return ModelConfig(**fields)


def tiny_batch():
    atom_mask = torch.ones(1, 3, dtype=torch.bool)
    source = {
        "atomic_numbers": torch.tensor([[6, 8, 1]]),
        "atom_stereo": torch.zeros(1, 3, dtype=torch.long),
        "atom_stereo_verified_mask": torch.zeros(1, 3, dtype=torch.bool),
        "component_id": torch.zeros(1, 3, dtype=torch.long),
        "coordinates": torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]),
        "frames": torch.eye(3).repeat(1, 3, 1, 1),
        "frame_quality": torch.full((1, 3), 2),
        "geometry_mask": atom_mask.clone(),
        "modality_mask": torch.ones(1, 3, 3, dtype=torch.bool),
    }
    for name, width in (("esp", 5), ("steric", 5), ("orbital", 8)):
        source[name] = torch.randn(1, 3, 2, width)
        source[name + "_mask"] = torch.ones(1, 3, 2, dtype=torch.bool)
    source["orbital"][..., 5] = 1
    source["orbital"][..., 6] = source["orbital"][..., 6].abs()
    source["orbital"][..., 7] = 1
    source["orbital_direction_mask"] = source["orbital_mask"].clone()
    return {"source": source, "atom_mask": atom_mask,
            "temperature_kelvin": torch.tensor([298.15]),
            "temperature_mask": torch.tensor([True])}


def event_inputs():
    prefix = torch.tensor([[[0, 1, -1]]])
    prefix_mask = torch.ones(1, 1, dtype=torch.bool)
    candidates = torch.tensor([[[0, 0, -2], [0, 1, -1], [1, 2, 1]]])
    candidate_mask = torch.ones(1, 3, dtype=torch.bool)
    return prefix, prefix_mask, candidates, candidate_mask


class ModelPresetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)

    def test_external_presets_have_requested_dimensions_and_parameter_budgets(self):
        expected = {
            "small": (96, 4, 2, 2, 2, 2, 2, 3174917),
            "scaled": (256, 8, 2, 4, 3, 3, 2, 14153733),
            "flower_scale": (256, 8, 3, 6, 4, 4, 2, 23106309),
        }
        presets = load_model_presets()
        for name, values in expected.items():
            with self.subTest(preset=name):
                config = ModelConfig.from_dict({}, preset=name)
                actual_dimensions = tuple(getattr(config, key) for key in (
                    "d_model", "heads", "token_layers", "atom_layers", "fusion_layers",
                    "decoder_layers", "scorer_layers"))
                self.assertEqual(actual_dimensions, values[:-1])
                self.assertEqual(config.ff_multiplier, 4)
                self.assertEqual(estimate_parameter_count(config), values[-1])
                self.assertEqual(presets[name]["analytical_parameters"], values[-1])
                with torch.device("meta"):
                    model = MechanismModel(config)
                unique_count = sum(parameter.numel() for parameter in model.parameters())
                self.assertEqual(unique_count, values[-1])
                bounds = presets[name]["target_parameter_range"]
                if bounds:
                    self.assertLessEqual(bounds[0], unique_count)
                    self.assertLessEqual(unique_count, bounds[1])

    def test_parameters_cli_prints_unique_count_and_resolved_configuration(self):
        from synart_mech import cli
        config = ModelConfig.from_dict({}, preset="small")
        # Real tensor shapes on meta permit an actual unique tensor-element
        # count without allocating a second full-size CPU model for this test.
        with torch.device("meta"):
            counted_model = MechanismModel(config)
        actual_count = sum(parameter.numel() for parameter in counted_model.parameters())
        trainable_count = sum(parameter.numel() for parameter in counted_model.parameters()
                              if parameter.requires_grad)
        output = io.StringIO()
        with mock.patch("synart_mech.model.MechanismModel", return_value=counted_model) as constructor:
            with redirect_stdout(output):
                cli.main(["parameters", "--preset", "small"])
            constructor.assert_called_once_with(config)
        report = json.loads(output.getvalue())
        self.assertEqual(report["parameter_count"], actual_count)
        self.assertEqual(report["trainable_parameter_count"], trainable_count)
        self.assertEqual(report["resolved_model"], config.to_dict())
        self.assertEqual(report["resolved_model"]["d_model"], 96)

    def test_preset_resolution_explicit_overrides_and_old_bare_config(self):
        self.assertEqual(ModelConfig.from_dict({}), ModelConfig())
        resolved = ModelConfig.from_dict({"preset": "scaled", "d_model": 128, "heads": 4})
        self.assertEqual(resolved.d_model, 128)
        self.assertEqual(resolved.atom_layers, 4)
        self.assertTrue(resolved.share_modal_atom_layers)
        with self.assertRaises(ValueError):
            ModelConfig.from_dict({"preset": "small"}, preset="scaled")
        with self.assertRaises(ValueError):
            resolve_model_config({}, preset="not_a_preset")
        with self.assertRaises(ValueError):
            ModelConfig(share_modal_atom_layers=1)
        config = tiny_config()
        legacy = config.to_dict()
        for key in ("share_modal_token_layers", "share_modal_atom_layers",
                    "share_fusion_destinations", "share_event_feed_forward", "activation_checkpointing"):
            del legacy[key]
        loaded_config = ModelConfig.from_dict(legacy)
        self.assertEqual(config, loaded_config)
        model, restored = MechanismModel(config), MechanismModel(loaded_config)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(set(model.state_dict()), set(restored.state_dict()))
        self.assertIsNot(model.encoders["esp"].local_layers, model.encoders["steric"].local_layers)
        self.assertIsNot(model.cross_modal_layers[0]["esp"], model.cross_modal_layers[0]["steric"])

    def test_parameter_sharing_is_explicit_and_does_not_tie_distinct_depths(self):
        config = tiny_config(share_modal_token_layers=True, share_modal_atom_layers=True,
                             share_fusion_destinations=True, share_event_feed_forward=True)
        model = MechanismModel(config)
        esp, steric, orbital = (model.encoders[name] for name in ("esp", "steric", "orbital"))
        self.assertIs(esp.local_layers, steric.local_layers)
        self.assertIs(esp.atom_layers, orbital.atom_layers)
        self.assertIsNot(esp.local_layers[0], esp.local_layers[1])
        self.assertIsNot(esp.atom_layers[0], esp.atom_layers[1])
        self.assertIsNot(esp.input_projection, steric.input_projection)
        self.assertIsNot(esp.pool_attention, orbital.pool_attention)
        self.assertIs(model.cross_modal_layers[0]["esp"], model.cross_modal_layers[0]["orbital"])
        self.assertIsNot(model.cross_modal_layers[0]["esp"], model.cross_modal_layers[1]["esp"])
        first, second = model.decoder
        self.assertIs(first.event_attention.feed_forward, first.source_attention.feed_forward)
        self.assertIsNot(first.event_attention.attention, first.source_attention.attention)
        self.assertIsNot(first.event_attention.feed_forward, second.event_attention.feed_forward)
        self.assertEqual(estimate_parameter_count(config), sum(p.numel() for p in model.parameters()))

    def test_estimator_handles_condition_and_geometry_projection_dimensions(self):
        config = tiny_config(condition_width=3, max_atomic_number=35, max_event_edits=7)
        model = MechanismModel(config)
        self.assertEqual(estimate_parameter_count(config), sum(p.numel() for p in model.parameters()))

    def test_nonreentrant_checkpoint_matches_outputs_and_parameter_gradients(self):
        config = tiny_config(share_modal_token_layers=True, share_modal_atom_layers=True,
                             share_fusion_destinations=True, share_event_feed_forward=True)
        baseline = MechanismModel(config).train()
        checked = MechanismModel(replace(config, activation_checkpointing=True)).train()
        checked.load_state_dict(baseline.state_dict(), strict=True)
        batch, arguments = tiny_batch(), event_inputs()
        prefix, prefix_mask, _, _ = arguments
        outputs = []
        for model in (baseline, checked):
            encoding = model.encode(batch)
            policy = model.decode(encoding, *arguments)
            scores = model.score_events(encoding, prefix, prefix_mask)
            loss = policy["action_logits"].sum() + scores["ranking_score"].sum()
            loss = loss + scores["feasibility_logit"].sum() + model.stop_logit(encoding).sum()
            loss.backward()
            outputs.append(policy["action_logits"].detach())
        torch.testing.assert_close(outputs[0], outputs[1], atol=3e-6, rtol=3e-5)
        for (name, original), (other_name, checkpointed) in zip(baseline.named_parameters(), checked.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertIsNotNone(original.grad, name)
            self.assertIsNotNone(checkpointed.grad, name)
            self.assertTrue(torch.isfinite(checkpointed.grad).all(), name)
            torch.testing.assert_close(original.grad, checkpointed.grad, atol=3e-5, rtol=3e-4)

    def test_forward_objective_uses_wrapped_entry_point_and_keeps_legacy_inference(self):
        model = MechanismModel(tiny_config()).eval()
        batch, arguments = tiny_batch(), event_inputs()
        expected = model.decode(model.encode(batch), *arguments)
        actual = model(batch, *arguments)
        torch.testing.assert_close(actual["action_logits"], expected["action_logits"])
        torch.testing.assert_close(model(batch)["atoms"], model.encode(batch)["atoms"])
        result = (torch.tensor(1.), {"loss": torch.tensor(1.)})
        seen = []
        handle = model.register_forward_hook(lambda module, inputs, output: seen.append(output))
        try:
            with mock.patch("synart_mech.learning.batch_objective_impl", create=True, return_value=result) as objective:
                self.assertIs(model(batch, objective_options={"center_weight": .25}), result)
                objective.assert_called_once_with(model, batch, center_weight=.25)
            self.assertEqual(len(seen), 1)
        finally:
            handle.remove()
        with self.assertRaises(ValueError):
            model(batch, *arguments, objective_options={})
        with self.assertRaises(ValueError):
            model(batch, prefix_edits=arguments[0])
        with self.assertRaises(TypeError):
            model(batch, objective_options=True)

    def test_compiled_encoder_callable_does_not_change_registered_parameter_keys(self):
        model = MechanismModel(tiny_config()).eval()
        batch = tiny_batch()
        keys = set(model.state_dict())
        compiled = mock.Mock(wraps=model.encode)
        object.__setattr__(model, "_compiled_encode", compiled)
        model(batch)
        compiled.assert_called_once_with(batch)
        self.assertEqual(set(model.state_dict()), keys)


if __name__ == "__main__":
    unittest.main()
