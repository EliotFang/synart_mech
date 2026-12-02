"""Small CPU checks for source-only event generation and physical invariants.

Run from the project root: python -m unittest discover -s tests -p test_model.py -v
No xTB, molecular optimization, graphics, checkpoint, or GPU is required.
"""
import copy
import unittest

import torch
from torch import nn

from synart_mech.model import MechanismModel, ModelConfig
from synart_mech.physics import (MODALITIES, descriptor_direction_masks, descriptor_masks, orbital_phase_invariants,
                                 pair_geometry, prepare_descriptor)


def small_config(**changes):
    values = dict(d_model=16, heads=4, token_layers=1, atom_layers=1, fusion_layers=2,
                  decoder_layers=2, scorer_layers=1, ff_multiplier=2, dropout=0.0,
                  token_chunk_size=3, max_event_edits=6)
    values.update(changes)
    return ModelConfig(**values)


def example_batch():
    torch.manual_seed(63)
    atom_mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    source = {"atomic_numbers": torch.tensor([[6, 8, 1, 1], [7, 1, 1, 0]]),
              "atom_stereo": torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]]),
              "atom_stereo_verified_mask": atom_mask.clone(),
              "atom_maps": torch.tensor([[5, 8, 9, 12], [2, 4, 7, 0]]),
              "component_id": torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0]]),
              "coordinates": torch.randn(2, 4, 3),
              "frames": torch.eye(3).repeat(2, 4, 1, 1),
              "frame_quality": torch.full((2, 4), 2), "geometry_mask": atom_mask.clone(),
              "modality_mask": atom_mask[..., None].expand(-1, -1, 3).clone(),
              "be": torch.randn(2, 4, 4)}
    for name, count, width in (("esp", 3, 5), ("steric", 4, 5), ("orbital", 3, 8)):
        source[name] = torch.randn(2, 4, count, width)
        source[name + "_mask"] = atom_mask[..., None].expand(-1, -1, count).clone()
        source[name + "_mask"][:, 0, -1] = False
    source["orbital"][..., 5] = 2.0
    source["orbital"][..., 6] = source["orbital"][..., 6].abs()
    source["orbital"][..., 7] = 1.0
    source["orbital_direction_mask"] = source["orbital_mask"].clone()
    return {"source": source, "atom_mask": atom_mask,
            "temperature_kelvin": torch.tensor([298.15, 0.0]),
            "temperature_mask": torch.tensor([True, False])}


def actions():
    prefix = torch.tensor([[[0, 1, -1], [1, 1, 1]], [[0, 2, 1], [0, 0, 0]]])
    prefix_mask = torch.tensor([[True, True], [True, False]])
    candidates = torch.tensor([[[0, 0, -2], [0, 1, -1], [1, 2, 1], [2, 3, 2]],
                               [[0, 0, -2], [0, 1, -1], [1, 2, 1], [-1, -1, 0]]])
    candidate_mask = torch.tensor([[True] * 4, [True, True, True, False]])
    return prefix, prefix_mask, candidates, candidate_mask


class PhysicsTests(unittest.TestCase):
    def test_outer_product_shape_sign_invariance_and_relative_phase(self):
        orbitals = torch.tensor([[1., 2., -3., 4., -.5, 2., .2, 1.]])
        opposite = orbitals.clone()
        opposite[..., :4] *= -1
        actual = orbital_phase_invariants(orbitals)
        self.assertEqual(tuple(actual.shape), (1, 14))
        torch.testing.assert_close(actual, orbital_phase_invariants(opposite), atol=0, rtol=0)
        # [s^2, s*px, s*py, s*pz, px^2, px*py, px*pz, py^2, py*pz, pz^2].
        torch.testing.assert_close(actual[0, :10], torch.tensor([1., 2., -3., 4., 4., -6., 8., 9., -12., 16.]))
        relative = orbitals.clone()
        relative[..., 1] *= -1
        self.assertFalse(torch.equal(actual, orbital_phase_invariants(relative)))

    def test_geometry_and_frame_quality_mask_directions_but_preserve_scalar_tokens(self):
        batch = example_batch()
        # Malformed external metadata can be floating point and contain NaN.
        batch["source"]["frame_quality"] = batch["source"]["frame_quality"].float()
        batch["source"]["geometry_mask"][0, 0] = False
        batch["source"]["frame_quality"][0, 1] = 0
        batch["source"]["frame_quality"][0, 2] = float("nan")
        masks = descriptor_masks(batch["source"], batch["atom_mask"])
        directions = descriptor_direction_masks(batch["source"], batch["atom_mask"], masks)
        for mask in masks.values():
            self.assertTrue(mask[0, :3].any())
            self.assertFalse(mask[1, 3].any())
        for name, mask in directions.items():
            self.assertFalse(mask[0, :3].any())
            self.assertFalse(mask[1, 3].any())
            prepared = prepare_descriptor(batch["source"], name, masks[name])
            if name != "orbital":
                self.assertEqual(prepared[0, :3, :, :3].abs().sum().item(), 0.0)
                self.assertGreater(prepared[0, :3, :, 3:].abs().sum().item(), 0.0)
            else:
                self.assertEqual(prepared[0, :3, :, 1:10].abs().sum().item(), 0.0)
                self.assertGreater(prepared[0, :3, :, -1].abs().sum().item(), 0.0)

    def test_unknown_orbital_direction_does_not_supply_angular_information(self):
        batch = example_batch()
        batch["source"]["orbital_direction_mask"].zero_()
        mask = descriptor_masks(batch["source"], batch["atom_mask"])["orbital"]
        first = prepare_descriptor(batch["source"], "orbital", mask)
        batch["source"]["orbital"][..., 1:4] *= -1
        second = prepare_descriptor(batch["source"], "orbital", mask)
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        self.assertEqual(first[..., -2].abs().sum().item(), 0.0)

    def test_quality_one_keeps_scalars_and_p_norm_but_masks_directions(self):
        batch = example_batch()
        batch["source"]["frame_quality"].fill_(1)
        masks = descriptor_masks(batch["source"], batch["atom_mask"])
        for name in ("esp", "steric"):
            prepared = prepare_descriptor(batch["source"], name, masks[name])
            self.assertEqual(prepared[..., :3].abs().sum().item(), 0.0)
            self.assertGreater(prepared[..., 3:].abs().sum().item(), 0.0)
        first = prepare_descriptor(batch["source"], "orbital", masks["orbital"])
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        batch["source"]["orbital"][..., 1:4] = batch["source"]["orbital"][..., 1:4] @ rotation.T
        second = prepare_descriptor(batch["source"], "orbital", masks["orbital"])
        torch.testing.assert_close(first, second)
        self.assertEqual(first[..., 1:10].abs().sum().item(), 0.0)
        self.assertGreater(first[..., -1].abs().sum().item(), 0.0)

    def test_pair_geometry_is_symmetric_and_cross_fragment_values_are_zero(self):
        batch = example_batch()
        geometry = pair_geometry(batch["source"], batch["atom_mask"])
        torch.testing.assert_close(geometry, geometry.transpose(1, 2))
        self.assertEqual(geometry[0, 0, 2].abs().sum().item(), 0.0)
        self.assertEqual(geometry[0, 0, 1, 2].item(), 1.0)
        self.assertEqual(geometry[0, 0, 1, 3].item(), 1.0)
        batch["source"]["frame_quality"][0, 0] = 1
        partial = pair_geometry(batch["source"], batch["atom_mask"])
        self.assertEqual(partial[0, 0, 1, 2].item(), 1.0)
        self.assertEqual(partial[0, 0, 1, 3:].abs().sum().item(), 0.0)

    def test_pair_geometry_rotation_translation_and_missing_masks(self):
        batch = example_batch()
        original = pair_geometry(batch["source"], batch["atom_mask"])
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        moved = copy.deepcopy(batch)
        moved["source"]["coordinates"] = moved["source"]["coordinates"] @ rotation.T + 3
        moved["source"]["frames"] = rotation @ moved["source"]["frames"]
        torch.testing.assert_close(original, pair_geometry(moved["source"], moved["atom_mask"]), atol=1e-6, rtol=1e-5)
        moved["source"]["geometry_mask"][0, 0] = False
        moved["source"]["coordinates"][0, 0] = float("nan")
        masked = pair_geometry(moved["source"], moved["atom_mask"])
        self.assertTrue(torch.isfinite(masked).all())
        self.assertEqual(masked[0, 0, 1, 0].item(), 0.0)
        self.assertEqual(masked[0, 0, 1, 2:].abs().sum().item(), 0.0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.batch = example_batch()
        torch.manual_seed(91)
        self.model = MechanismModel(small_config()).eval()
        self.prefix, self.prefix_mask, self.candidates, self.candidate_mask = actions()

    def close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)

    def decode(self, batch=None):
        return self.model(self.batch if batch is None else batch, self.prefix, self.prefix_mask,
                          self.candidates, self.candidate_mask)

    def test_config_roundtrip_and_validation(self):
        config = small_config()
        self.assertEqual(config, ModelConfig.from_dict(config.to_dict()))
        for change in ({"heads": 3}, {"token_layers": 0}, {"dropout": 1}, {"condition_width": -1}):
            with self.assertRaises(ValueError):
                small_config(**change)

    def test_policy_api_shapes_mask_and_commit_column(self):
        encoding = self.model.encode(self.batch)
        self.assertEqual(tuple(encoding["atoms"].shape), (2, 4, 16))
        self.assertEqual(set(encoding["modalities"]), set(MODALITIES))
        output = self.decode()
        self.assertEqual(tuple(output["edit_logits"].shape), (2, 4))
        self.assertEqual(tuple(output["commit_logit"].shape), (2,))
        self.assertEqual(tuple(output["action_logits"].shape), (2, 5))
        self.assertEqual(tuple(output["center_logits"].shape), (2, 4))
        self.assertEqual(output["edit_logits"][1, 3].item(), -1e4)
        self.assertEqual(output["center_logits"][1, 3].item(), -1e4)
        self.close(output["action_logits"][:, -1], output["commit_logit"])
        for value in output.values():
            self.assertTrue(torch.isfinite(value).all())

    def test_direct_source_and_nested_batch_encoding_interfaces_agree(self):
        nested = self.model.encode(self.batch)
        direct = self.model.encode(self.batch["source"], atom_mask=self.batch["atom_mask"],
                                    temperature=self.batch["temperature_kelvin"],
                                    temperature_mask=self.batch["temperature_mask"])
        self.close(nested["atoms"], direct["atoms"])
        self.close(nested["geometry_pair"], direct["geometry_pair"])

    def test_encoder_never_reads_be_target_or_atom_map_values(self):
        class Forbidden(dict):
            def __getitem__(self, key):
                if key in ("be", "atom_maps", "target"):
                    raise AssertionError(f"Forbidden learned input: {key}")
                return super().__getitem__(key)
            def get(self, key, default=None):
                if key in ("be", "atom_maps", "target"):
                    raise AssertionError(f"Forbidden learned input: {key}")
                return super().get(key, default)
        original = self.decode()
        altered = copy.deepcopy(self.batch)
        altered["source"]["be"].fill_(float("nan"))
        altered["source"]["atom_maps"] += 800
        altered["source"] = Forbidden(altered["source"])
        altered["target"] = Forbidden()
        altered = Forbidden(altered)
        changed = self.decode(altered)
        for name in original:
            self.close(changed[name], original[name])

    def test_unverified_stereo_does_not_affect_encoding_policy_or_scorer(self):
        baseline = copy.deepcopy(self.batch)
        baseline["source"]["atom_stereo"].zero_()
        baseline["source"]["atom_stereo_verified_mask"].zero_()
        reference_encoding = self.model.encode(baseline)
        reference_policy = self.decode(baseline)
        reference_scores = self.model.score_events(reference_encoding, self.prefix, self.prefix_mask)
        for omit_mask in (False, True):
            with self.subTest(verification_mask_missing=omit_mask):
                changed = copy.deepcopy(baseline)
                changed["source"]["atom_stereo"].fill_(3)
                if omit_mask:
                    del changed["source"]["atom_stereo_verified_mask"]
                encoding = self.model.encode(changed)
                self.close(encoding["atoms"], reference_encoding["atoms"])
                for name, value in self.decode(changed).items():
                    self.close(value, reference_policy[name])
                scores = self.model.score_events(encoding, self.prefix, self.prefix_mask)
                for name, value in scores.items():
                    self.close(value, reference_scores[name])
        # Explicitly verified labels remain an available, functional input.
        verified = copy.deepcopy(baseline)
        verified["source"]["atom_stereo"][0, 0] = 1
        verified["source"]["atom_stereo_verified_mask"][0, 0] = True
        self.assertFalse(torch.allclose(self.model.encode(verified)["atoms"], reference_encoding["atoms"]))

    def test_pair_geometry_reaches_edit_logits_without_between_fragment_pose(self):
        original = self.decode()
        translated = copy.deepcopy(self.batch)
        translated["source"]["coordinates"][0, 2:] += torch.tensor([12., -7., 3.])
        for name, value in self.decode(translated).items():
            self.close(value, original[name])
        # Change a genuine within-component distance while keeping descriptors
        # fixed: the dynamic edit-pair context must affect policy and scoring.
        changed = copy.deepcopy(self.batch)
        changed["source"]["coordinates"][0, 1] += torch.tensor([2., 0., 0.])
        altered = self.decode(changed)
        self.assertFalse(torch.allclose(original["edit_logits"][0, 1], altered["edit_logits"][0, 1]))
        rotated = copy.deepcopy(self.batch)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rotated["source"]["coordinates"] = rotated["source"]["coordinates"] @ rotation.T + 3
        rotated["source"]["frames"] = rotation @ rotated["source"]["frames"]
        for name, value in self.decode(rotated).items():
            self.close(value, original[name])

    def test_orbital_whole_mo_phase_flip_leaves_policy_and_scorer_unchanged(self):
        changed = copy.deepcopy(self.batch)
        signs = torch.tensor([1., -1., -1.])[None, None, :, None]
        changed["source"]["orbital"][..., :4] *= signs
        first, second = self.model.encode(self.batch), self.model.encode(changed)
        self.close(first["atoms"], second["atoms"])
        for name, value in self.decode().items():
            self.close(value, self.decode(changed)[name])
        score1 = self.model.score_events(first, self.prefix, self.prefix_mask)
        score2 = self.model.score_events(second, self.prefix, self.prefix_mask)
        for name in score1:
            self.close(score1[name], score2[name])

    def test_atom_permutation_with_remapped_edit_indices(self):
        permutation = torch.tensor([2, 0, 3, 1])
        inverse = permutation.argsort()
        changed = copy.deepcopy(self.batch)
        changed["atom_mask"] = changed["atom_mask"][:, permutation]
        for name, values in changed["source"].items():
            changed["source"][name] = values[:, permutation]
            if name == "be":
                changed["source"][name] = changed["source"][name][:, :, permutation]
        def remap(edits, mask):
            result = edits.clone()
            result[..., :2] = inverse[result[..., :2].clamp_min(0)].sort(-1).values
            result[~mask] = 0
            return result
        original = self.decode()
        moved = self.model(changed, remap(self.prefix, self.prefix_mask), self.prefix_mask,
                           remap(self.candidates, self.candidate_mask), self.candidate_mask)
        for name in ("edit_logits", "commit_logit", "action_logits"):
            self.close(original[name], moved[name])
        self.close(original["center_logits"][:, permutation], moved["center_logits"])

    def test_descriptor_token_order_is_exchangeable(self):
        changed = copy.deepcopy(self.batch)
        for name in MODALITIES:
            order = torch.arange(changed["source"][name].shape[2] - 1, -1, -1)
            changed["source"][name] = changed["source"][name][:, :, order]
            changed["source"][name + "_mask"] = changed["source"][name + "_mask"][:, :, order]
            if name == "orbital":
                changed["source"]["orbital_direction_mask"] = changed["source"]["orbital_direction_mask"][:, :, order]
        self.close(self.model.encode(self.batch)["atoms"], self.model.encode(changed)["atoms"])

    def test_missing_values_and_padded_atoms_have_zero_descriptor_gradient(self):
        changed = copy.deepcopy(self.batch)
        changed["temperature_kelvin"][1] = float("nan")
        changed["source"]["atomic_numbers"][1, 3] = 999
        changed["source"]["atom_stereo"][1, 3] = 999
        for name in MODALITIES:
            values = changed["source"][name]
            values[~changed["source"][name + "_mask"]] = float("nan")
            values.requires_grad_(True)
        expected, actual = self.decode(), self.decode(changed)
        self.close(actual["action_logits"], expected["action_logits"])
        actual["action_logits"].sum().backward()
        for name in MODALITIES:
            gradient = changed["source"][name].grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertEqual(gradient[~changed["source"][name + "_mask"]].abs().sum().item(), 0.0)
            self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_all_missing_modalities_and_all_masked_molecule_are_finite(self):
        changed = copy.deepcopy(self.batch)
        changed["atom_mask"][1] = False
        for name in MODALITIES:
            changed["source"][name].fill_(float("nan"))
            changed["source"][name].requires_grad_(True)
            changed["source"][name + "_mask"].zero_()
        encoding = self.model.encode(changed)
        self.assertTrue(torch.isfinite(encoding["atoms"]).all())
        self.assertEqual(encoding["atoms"][1].abs().sum().item(), 0.0)
        empty = torch.zeros(2, 0, 3, dtype=torch.long)
        empty_mask = torch.zeros(2, 0, dtype=torch.bool)
        output = self.model.decode(encoding, empty, empty_mask, empty, empty_mask)
        self.assertEqual(tuple(output["action_logits"].shape), (2, 1))
        self.assertTrue(torch.isfinite(output["action_logits"]).all())
        output["action_logits"].sum().backward()
        for name in MODALITIES:
            self.assertEqual(changed["source"][name].grad.abs().sum().item(), 0.0)

    def test_six_cross_modal_channels_have_gradients(self):
        captured_inputs, captured_outputs, handles = {}, {}, []
        for name, block in self.model.cross_modal_layers[0].items():
            def capture_inputs(module, args, destination=name):
                captured_inputs[destination] = (args[0], args[2])
            def capture_outputs(module, args, output, destination=name):
                captured_outputs[destination] = output
            handles.extend([block.register_forward_pre_hook(capture_inputs), block.register_forward_hook(capture_outputs)])
        try:
            self.model.encode(self.batch)
        finally:
            for handle in handles:
                handle.remove()
        for destination in MODALITIES:
            query, memory = captured_inputs[destination]
            query_grad, memory_grad = torch.autograd.grad(captured_outputs[destination].square().sum(),
                                                         (query, memory), retain_graph=True)
            self.assertGreater(query_grad.abs().sum().item(), 0)
            for source_grad in memory_grad.chunk(2, dim=1):
                self.assertGreater(source_grad.abs().sum().item(), 0)

    def test_fusion_updates_are_synchronous(self):
        changed = copy.deepcopy(self.model)
        for index, layer in enumerate(changed.cross_modal_layers):
            changed.cross_modal_layers[index] = nn.ModuleDict(reversed(list(layer.items())))
        self.close(self.model.encode(self.batch)["atoms"], changed.encode(self.batch)["atoms"])

    def test_causal_decoder_masks_future_edits(self):
        encoding = self.model.encode(self.batch)
        captured = []
        handle = self.model.decoder[-1].register_forward_hook(lambda module, arguments, output: captured.append(output))
        try:
            self.model.decode(encoding, self.prefix, self.prefix_mask, self.candidates, self.candidate_mask)
            changed = self.prefix.clone()
            changed[0, 1] = torch.tensor([0, 2, -2])
            self.model.decode(encoding, changed, self.prefix_mask, self.candidates, self.candidate_mask)
        finally:
            handle.remove()
        # BOS and the first edit cannot attend to the changed second edit.
        self.close(captured[0][:, :2], captured[1][:, :2])
        self.assertFalse(torch.allclose(captured[0][0, 2], captured[1][0, 2]))

    def test_complete_event_scoring_is_order_invariant_and_supports_multiple_events(self):
        encoding = self.model.encode(self.batch)
        events = self.prefix[:, None].expand(-1, 2, -1, -1).clone()
        masks = self.prefix_mask[:, None].expand(-1, 2, -1).clone()
        events[:, 1] = events[:, 1].flip(1)
        masks[:, 1] = masks[:, 1].flip(1)
        output = self.model.score_events(encoding, events, masks)
        for value in output.values():
            self.assertEqual(tuple(value.shape), (2, 2))
            self.close(value[:, 0], value[:, 1])
        empty = self.model.score_events(encoding, torch.zeros(2, 0, 3, dtype=torch.long),
                                        torch.zeros(2, 0, dtype=torch.bool))
        self.assertTrue(all(torch.isfinite(value).all() for value in empty.values()))

    def test_policy_and_scorer_loss_connect_all_parameters(self):
        encoding = self.model.encode(self.batch)
        output = self.model.decode(encoding, self.prefix, self.prefix_mask, self.candidates, self.candidate_mask)
        scores = self.model.score_events(encoding, self.prefix, self.prefix_mask)
        loss = torch.nn.functional.cross_entropy(output["action_logits"], torch.tensor([0, 4]))
        # Synthetic gradient plumbing only: this is not feasibility supervision.
        loss = loss + scores["ranking_score"].square().sum() + scores["feasibility_logit"].square().sum()
        loss = loss + self.model.stop_logit(encoding).square().sum()
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for name, block in self.model.cross_modal_layers[-1].items():
            self.assertGreater(block.attention.v_projection.weight.grad.abs().sum().item(), 0, name)

    def test_explicit_stop_head_is_separate_from_event_commit_and_scorer(self):
        encoding = self.model.encode(self.batch)
        stop = self.model.stop_logit(encoding)
        self.assertEqual(tuple(stop.shape), (2,))
        self.assertTrue(torch.isfinite(stop).all())
        labeled_loss = torch.nn.functional.binary_cross_entropy_with_logits(stop, torch.tensor([1., 0.]))
        labeled_loss.backward()
        for parameter in self.model.terminal_head.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertIsNone(self.model.commit_head.weight.grad)
        self.assertIsNone(self.model.ranking_head.weight.grad)
        self.assertIsNone(self.model.feasibility_head.weight.grad)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.decoder.parameters()))
        self.assertNotIn("stop_logit", self.decode())

    def test_extra_conditions_and_temperature_masks(self):
        model = MechanismModel(small_config(condition_width=2)).eval()
        batch = copy.deepcopy(self.batch)
        batch["conditions"] = torch.tensor([[1., float("nan")], [2., 3.]])
        batch["condition_mask"] = torch.tensor([[True, False], [True, True]])
        encoded = model.encode(batch)
        self.assertTrue(torch.isfinite(encoded["atoms"]).all())
        batch["conditions"][0, 1] = 100
        self.close(encoded["atoms"], model.encode(batch)["atoms"])
        batch["temperature_kelvin"][0] = -1
        with self.assertRaisesRegex(ValueError, "temperature"):
            model.encode(batch)

    def test_illegal_indices_delta_and_padded_atoms_rejected(self):
        encoding = self.model.encode(self.batch)
        for invalid in ([0, 1, 0], [1, 0, 1], [0, 4, 1]):
            candidates = self.candidates.clone()
            candidates[0, 0] = torch.tensor(invalid)
            with self.assertRaises(ValueError):
                self.model.decode(encoding, self.prefix, self.prefix_mask, candidates, self.candidate_mask)
        candidates = self.candidates.clone()
        candidates[1, 0] = torch.tensor([0, 3, 1])
        with self.assertRaisesRegex(ValueError, "padded"):
            self.model.decode(encoding, self.prefix, self.prefix_mask, candidates, self.candidate_mask)


if __name__ == "__main__":
    unittest.main(verbosity=2)
