"""CPU batch regressions for the user to run; no CUDA or external chemistry jobs."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (REPOSITORY, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_learning import fixture
from synart_mech.batching import collate_records
from synart_mech.data import load_record
from synart_mech.ledger import extract_edits
from synart_mech.learning import (batch_objective, canonical_candidates, evaluate, load_model, train, save_checkpoint, manifest_hash)
from synart_mech.model import MechanismModel, ModelConfig
from synart_mech.objectives import sampled_candidates
from synart_mech.trainer import _trim_resumed_logs


SMALL_MODEL = dict(d_model=16, heads=2, token_layers=1, atom_layers=1,
                   fusion_layers=1, decoder_layers=1, scorer_layers=1,
                   ff_multiplier=2, max_event_edits=12, dropout=0.0)


def make_records(directory):
    """N=4/event=4 and N=8/event=8 with synthetic descriptors, not QM data."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = fixture(directory)
    first = load_record(manifest, 0)
    first['_record_index'] = 0
    second = copy.deepcopy(first)
    n = len(first['source']['be'])
    for name, value in first['source'].items():
        if name == 'be':
            zeros = np.zeros_like(value)
            second['source'][name] = np.block([[value, zeros], [zeros, value]])
        else:
            second['source'][name] = np.concatenate((value, value), axis=0)
    second['source']['atom_maps'] = np.arange(1, 2 * n + 1, dtype=np.int64)
    second['source']['component_id'][n:] += int(first['source']['component_id'].max()) + 1
    second['source']['coordinates'][n:] += np.array([6., 0., 0.], dtype=np.float32)
    # Different valid token lengths exercise descriptor padding, not just atoms.
    for name in ('esp', 'steric', 'orbital'):
        values = second['source'][name]
        second['source'][name] = np.concatenate((values, values[:, :2]), axis=1)
        mask = second['source'][name + '_mask']
        second['source'][name + '_mask'] = np.concatenate((mask, mask[:, :2]), axis=1)
    directions = second['source']['orbital_direction_mask']
    second['source']['orbital_direction_mask'] = np.concatenate((directions, directions[:, :2]), axis=1)
    target = first['target_be']
    zeros = np.zeros_like(target)
    second['target_be'] = np.block([[target, zeros], [zeros, target]])
    for name in ('target_stereo', 'target_stereo_mask'):
        second[name] = np.concatenate((first[name], first[name]))
    second['atom_maps'] = second['source']['atom_maps'].copy()
    second['event'] = extract_edits(second['source']['be'], second['target_be'])
    second['status'] = second['event'].status
    second['sequence_id'] = 'synthetic_double_event'
    second['_record_index'] = 1
    return [first, second]


def make_manifest(directory, *, count=2):
    """Write only tiny synthetic test data; count=3 tests uneven DDP allocation."""
    directory = Path(directory)
    records = make_records(directory)
    entries = []
    for index, record in enumerate(records):
        source = f'batch_source_{index}.npz'
        target = f'batch_target_{index}.npz'
        np.savez_compressed(directory / source, **record['source'])
        np.savez_compressed(directory / target, be=record['target_be'],
                            atomic_numbers=record['source']['atomic_numbers'],
                            atom_maps=record['source']['atom_maps'],
                            atom_stereo=record['target_stereo'])
        entries.append(dict(source=source, target=target, sequence_id=f'batch_{index}'))
    rows = [dict(entries[index % 2], sequence_id=f'batch_{index}') for index in range(count)]
    manifest = directory / 'training.jsonl'
    manifest.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')
    return manifest


def training_config(manifest, output_dir, *, max_steps=2, epochs=2, batch_size=2):
    return dict(train_manifest=str(manifest), output_dir=str(output_dir),
                model=dict(SMALL_MODEL), device='cpu', precision='fp32', seed=17,
                epochs=epochs, max_steps=max_steps, batch_size=batch_size,
                accumulation_steps=1, num_workers=0, cpu_threads=1,
                max_atoms=16, bucket_boundaries=[16], batch_token_budget=0,
                candidate_mode='full', center_top_k=8, hard_negatives=2,
                random_negatives=2, max_candidates=64, save_every_steps=1,
                pin_memory=False, persistent_workers=False,
                compile_encoder=False, activation_checkpointing=False)


class BatchLearningTests(unittest.TestCase):
    def setUp(self):
        temp_root = REPOSITORY / '.tmp'
        temp_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='batch-tests-', dir=temp_root)
        self.root = Path(self.temporary.name)
        self.records = make_records(self.root)
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.model = MechanismModel(ModelConfig(**SMALL_MODEL)).eval()

    def tearDown(self):
        self.temporary.cleanup()

    def collate(self, records=None, **kwargs):
        return collate_records(self.records if records is None else records,
                               max_atoms=16, max_event_edits=12, **kwargs)

    @staticmethod
    def objective(model, batch):
        return batch_objective(model, batch, seed=71, max_atoms=16,
                               candidate_mode='full', center_top_k=8)

    def test_real_b2_matches_two_b1_losses_gradients_and_one_encoder_call(self):
        batch = self.collate()
        self.assertEqual(batch['inputs']['atom_mask'].shape[0], 2)
        self.assertEqual(batch['atom_counts'].tolist(), [4, 8])
        self.assertEqual(batch['event_mask'].sum(-1).tolist(), [4, 8])
        indices = batch.get('record_indices', batch.get('item_indices'))
        self.assertIsNotNone(indices)
        self.assertEqual(indices.tolist(), [0, 1])
        reference = copy.deepcopy(self.model)
        with patch.object(self.model, 'encode', wraps=self.model.encode) as encode:
            batch_loss, metrics = self.objective(self.model, batch)
            self.assertEqual(encode.call_count, 1, 'B=2 must use one B-sized encoder forward')
        singles = [self.objective(reference, self.collate([record]))[0] for record in self.records]
        reference_loss = torch.stack(singles).mean()
        torch.testing.assert_close(batch_loss, reference_loss, rtol=2e-5, atol=2e-6)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in metrics.values()))
        batch_loss.backward()
        reference_loss.backward()
        for (name, parameter), (other_name, other) in zip(self.model.named_parameters(), reference.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertEqual(parameter.grad is None, other.grad is None, name)
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, other.grad, rtol=3e-4, atol=3e-6, msg=name)

    def test_padding_capacity_and_masked_values_do_not_change_loss(self):
        base = self.collate()
        padded = self.collate(pad_atoms_to=12, pad_tokens_to=8)
        with torch.no_grad():
            expected, expected_metrics = self.objective(self.model, base)
            actual, actual_metrics = self.objective(self.model, padded)
        torch.testing.assert_close(expected, actual, rtol=2e-5, atol=2e-6)
        contaminated = copy.deepcopy(padded)
        source = contaminated['inputs']['source']
        for name in ('esp', 'steric', 'orbital'):
            source[name][~source[name + '_mask']] = 123.0
        invalid_atoms = ~contaminated['inputs']['atom_mask']
        source['coordinates'][invalid_atoms] = 123.0
        source['frames'][invalid_atoms] = 123.0
        with torch.no_grad():
            changed, changed_metrics = self.objective(self.model, contaminated)
        torch.testing.assert_close(expected, changed, rtol=2e-5, atol=2e-6)
        # Equal total loss alone could hide cancellation between objectives.
        for name in ('policy_loss', 'center_loss'):
            torch.testing.assert_close(expected_metrics[name], actual_metrics[name],
                                       rtol=2e-5, atol=2e-6, msg=name + ' extra padding')
            torch.testing.assert_close(expected_metrics[name], changed_metrics[name],
                                       rtol=2e-5, atol=2e-6, msg=name + ' masked values')

    def test_external_be_and_target_labels_never_enter_encoder(self):
        changed = copy.deepcopy(self.records)
        for record in changed:
            original_be = record['source']['be'].copy()
            record['source']['be'] = record['target_be'].copy()
            record['target_be'] = original_be
            record['target_esp'] = np.full_like(record['source']['esp'], 999.)
        first, second = self.collate(), self.collate(changed)
        self.assertIn('be', first)
        self.assertNotIn('be', first['inputs'])
        self.assertNotIn('be', first['inputs']['source'])
        self.assertFalse(any(key.startswith('target') for key in first['inputs']))
        with torch.no_grad():
            before = self.model.encode(first['inputs'])['atoms']
            after = self.model.encode(second['inputs'])['atoms']
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_source_physical_features_reach_encoder(self):
        first = self.collate()
        second = copy.deepcopy(first)
        second['inputs']['source']['esp'].zero_()
        with torch.no_grad():
            before = self.model.encode(first['inputs'])['atoms']
            after = self.model.encode(second['inputs'])['atoms']
        self.assertFalse(torch.allclose(before, after, rtol=1e-5, atol=1e-6))

    def test_zero_weight_ddp_carrier_does_not_contribute_to_loss_or_counts(self):
        weighted = copy.deepcopy(self.records)
        weighted[1]['_sample_weight'] = 0.0
        with torch.no_grad():
            expected, _ = self.objective(self.model, self.collate([self.records[0]]))
            actual, metrics = self.objective(self.model, self.collate(weighted))
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(float(metrics['weight']), 1.0)
        self.assertEqual(float(metrics['tokens']), 5.0)
        weighted[0]['_sample_weight'] = 0.0
        loss, metrics = self.objective(self.model, self.collate(weighted))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(metrics['weight']), 0.0)
        loss.backward()
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                self.assertEqual(float(parameter.grad.abs().sum()), 0.0)

    def test_single_batch_train_and_resume_match_uninterrupted_updates(self):
        manifest = make_manifest(self.root)
        full = training_config(manifest, self.root / 'full', max_steps=2)
        first = training_config(manifest, self.root / 'split', max_steps=1)
        resumed = training_config(manifest, self.root / 'split', max_steps=2)
        train(full)
        partial = train(first)
        self.assertEqual(partial['optimizer_step'], 1)
        self.assertEqual(partial['samples_seen'], 2)
        train(resumed, resume=self.root / 'split' / 'last.pt')
        full_model, full_checkpoint = load_model(self.root / 'full' / 'last.pt')
        resumed_model, resumed_checkpoint = load_model(self.root / 'split' / 'last.pt')
        self.assertIn('batch_v2', resumed_checkpoint['schema'])
        self.assertEqual(resumed_checkpoint['progress']['samples_seen'], 4)
        self.assertEqual(resumed_checkpoint['progress']['optimizer_step'], 2)
        self.assertEqual(full_checkpoint['progress'], resumed_checkpoint['progress'])
        for name, value in full_model.state_dict().items():
            torch.testing.assert_close(value, resumed_model.state_dict()[name], rtol=0, atol=0, msg=name)

    def test_checkpoint_disabled_bounded_run_writes_no_pt(self):
        manifest = make_manifest(self.root)
        output = self.root / 'without_checkpoint'
        config = training_config(manifest, output, max_steps=1, epochs=1)
        config['write_checkpoint'] = False
        result = train(config)
        self.assertEqual(result['samples_seen'], 2)
        self.assertGreater(result['parameter_count'], 0)
        self.assertIn('peak_cuda_memory_bytes', result)
        self.assertFalse(list(output.glob('*.pt')))
        self.assertTrue((output / 'result.json').exists())

    def test_sampled_candidates_follow_full_grammar_force_gold_and_respect_cap(self):
        for record in self.records:
            edits = [(edit.i, edit.j, edit.delta) for edit in record['event'].edits]
            n = len(record['source']['be'])
            # Deliberately rank the last atom highest; early gold centers are absent.
            scores = np.arange(n, dtype=np.float32)
            for depth in range(len(edits) + 1):
                prefix = edits[:depth]
                gold = edits[depth] if depth < len(edits) else None
                options = dict(center_top_k=1, hard_negatives=2, random_negatives=2,
                               max_candidates=12, seed=73 + depth)
                candidates = sampled_candidates(record['source']['be'], prefix, scores, gold, **options)
                full = canonical_candidates(record['source']['be'], prefix)
                self.assertTrue(set(candidates).issubset(set(full)))
                self.assertEqual(len(candidates), len(set(candidates)))
                self.assertLessEqual(len(candidates), 12)
                self.assertEqual(candidates, sorted(candidates))
                if gold is not None:
                    self.assertIn(gold, candidates, 'Training gold must survive a missed center proposal')
                repeated = sampled_candidates(record['source']['be'], prefix, scores, gold, **options)
                self.assertEqual(candidates, repeated)
        with self.assertRaisesRegex(ValueError, 'Gold action'):
            sampled_candidates(self.records[0]['source']['be'], [], np.arange(4),
                               gold=(0, 0, 99), center_top_k=1, hard_negatives=2,
                               random_negatives=2, max_candidates=12)

    def save_fixture_checkpoint(self, path, manifest, *, world_size=1):
        config = training_config(manifest, self.root / 'unused_fixture_run')
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4)
        progress = dict(epoch=0, batch_cursor=0, optimizer_step=0, samples_seen=0,
                        effective_records=2, feasibility_labels_seen={'0': 0, '1': 0},
                        stop_labels_seen={'0': 0, '1': 0})
        save_checkpoint(path, self.model, optimizer, config=config, progress=progress,
                        fingerprint=manifest_hash(manifest), world_size=world_size,
                        parameter_count=sum(parameter.numel() for parameter in self.model.parameters()))

    def test_evaluation_uses_full_candidates_and_labels_diagnostic_scope(self):
        manifest = make_manifest(self.root)
        checkpoint = self.root / 'untrained_eval_fixture.pt'
        self.save_fixture_checkpoint(checkpoint, manifest)
        with patch('synart_mech.learning.batch_objective', wraps=batch_objective) as objective:
            report = evaluate(checkpoint, manifest, limit=2, batch_size=2, max_atoms=16)
        self.assertEqual(objective.call_count, 1)
        self.assertTrue(all(call.kwargs.get('candidate_mode') == 'full' for call in objective.call_args_list))
        self.assertEqual(report['candidate_mode'], 'full')
        self.assertEqual(report['records'], 2)
        self.assertIn('teacher-forced', report['scope'])
        self.assertIn('not free-generation', report['scope'])

    def test_old_checkpoint_schema_is_explicitly_rejected(self):
        path = self.root / 'old_v03.pt'
        torch.save({'schema': 'synart_mech_tri_physics_v1'}, path)
        with self.assertRaisesRegex(ValueError, 'schema|batch_v2|incompatible'):
            load_model(path)

    def test_world_size_mismatch_is_rejected_even_for_weights_only(self):
        manifest = make_manifest(self.root)
        checkpoint = self.root / 'world_size_mismatch_fixture.pt'
        # Deliberately incompatible metadata; no distributed process is launched.
        self.save_fixture_checkpoint(checkpoint, manifest, world_size=2)
        for weights_only in (False, True):
            config = training_config(manifest, self.root / f'reject_world_{weights_only}')
            with self.assertRaisesRegex(ValueError, 'world_size'):
                train(config, resume=checkpoint, weights_only=weights_only)
    def test_equal_size_b2_without_padding_matches_two_b1_losses(self):
        records = [copy.deepcopy(self.records[0]), copy.deepcopy(self.records[0])]
        records[1]['_record_index'] = 1
        records[1]['source']['esp'] += 0.25
        records[1]['source']['steric'] *= 0.8
        batch = self.collate(records)
        self.assertTrue(bool(batch['inputs']['atom_mask'].all()))
        self.assertTrue(bool(batch['event_mask'].all()))
        for name in ('esp', 'steric', 'orbital'):
            self.assertTrue(bool(batch['inputs']['source'][name + '_mask'].all()))
        with torch.no_grad():
            batched, batch_metrics = self.objective(self.model, batch)
            individual = [self.objective(self.model, self.collate([record])) for record in records]
        torch.testing.assert_close(batched, torch.stack([value[0] for value in individual]).mean(),
                                   rtol=2e-5, atol=2e-6)
        for name in ('policy_loss', 'center_loss', 'ranking_loss'):
            expected = torch.stack([value[1][name] for value in individual]).mean()
            torch.testing.assert_close(batch_metrics[name], expected, rtol=2e-5, atol=2e-6, msg=name)

    def test_compile_failure_falls_back_once_and_plain_forward_still_works(self):
        batch = self.collate([self.records[0]])
        with torch.no_grad():
            expected_loss, _ = self.objective(self.model, batch)
            expected_encoding = self.model.encode(batch['inputs'])['atoms']
        rng_before = torch.get_rng_state().clone()
        def fail_compiled_encoder(inputs):
            # A failed compiled attempt may have consumed RNG before it raises.
            torch.rand(4)
            raise RuntimeError('synthetic compiled encoder failure')
        compiled = Mock(side_effect=fail_compiled_encoder)
        object.__setattr__(self.model, '_compiled_encode', compiled)
        with self.assertWarnsRegex(RuntimeWarning, 'falling back to eager'):
            with torch.no_grad():
                actual_loss, _ = self.objective(self.model, batch)
        self.assertEqual(compiled.call_count, 1)
        self.assertIsNone(self.model._compiled_encode)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        with torch.no_grad():
            repeated_loss, _ = self.objective(self.model, batch)
            # This must not try to call the now-None compiled encoder attribute.
            plain_encoding = self.model(batch['inputs'])['atoms']
        self.assertEqual(compiled.call_count, 1)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(repeated_loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(plain_encoding, expected_encoding, rtol=0, atol=0)

    def test_resume_log_tail_is_archived_and_checkpoint_step_is_kept(self):
        directory = self.root / 'trim_logs'
        directory.mkdir()
        originals = {}
        for name, steps in (('metrics', (1, 2, 3, 4)), ('validation', (0, 2, 5))):
            path = directory / (name + '.jsonl')
            text = ''.join(json.dumps({'optimizer_step': step, 'loss': 1.0}) + '\n' for step in steps)
            if name == 'metrics':
                text += '{"optimizer_step":'  # Simulate an interrupted final write.
            path.write_text(text, encoding='utf-8')
            originals[name] = path.read_bytes()
        _trim_resumed_logs(directory, optimizer_step=2)
        for name, expected in (('metrics', [1, 2]), ('validation', [0, 2])):
            path = directory / (name + '.jsonl')
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([row['optimizer_step'] for row in rows], expected)
            archives = list(directory.glob(name + '.pre_resume_*.jsonl'))
            self.assertEqual(len(archives), 1)
            # The archive preserves the entire pre-resume file, including its tail.
            self.assertEqual(archives[0].read_bytes(), originals[name])
        self.assertFalse(list(directory.glob('*.resume.tmp')))
        _trim_resumed_logs(directory, optimizer_step=2)
        self.assertEqual(len(list(directory.glob('*.pre_resume_*.jsonl'))), 2,
                         'Repeated trimming of already-consistent logs must not duplicate archives')

    @unittest.skipUnless(torch.cuda.is_available(), "Single-GPU one-step smoke requires CUDA")
    def test_single_cuda_device_one_optimizer_step(self):
        manifest = make_manifest(self.root)
        config = training_config(manifest, self.root / 'cuda_one_step', max_steps=1, epochs=1)
        config.update(device='cuda', precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32')
        result = train(config)
        self.assertEqual(result['world_size'], 1)
        self.assertEqual(result['optimizer_step'], 1)
        self.assertEqual(result['samples_seen'], 2)
        self.assertGreater(result['peak_cuda_memory_bytes'], 0)

if __name__ == '__main__':
    unittest.main()


