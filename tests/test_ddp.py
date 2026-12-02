"""Opt-in, bounded two-process CPU/Gloo training and resume smoke test."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'tests'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_batch_learning import make_manifest
from synart_mech.learning import load_model


def stop_child_tree(process):
    """Terminate only the process group created by this test on timeout."""
    if process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=False, timeout=15)
    else:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=15)


@unittest.skipUnless(os.environ.get('SYNART_RUN_DDP_TESTS') == '1',
                     'Set SYNART_RUN_DDP_TESTS=1 to explicitly run the bounded two-process CPU test')
@unittest.skipUnless(torch.distributed.is_available() and
                     getattr(torch.distributed, 'is_gloo_available', lambda: False)(),
                     'This PyTorch build does not provide distributed/Gloo; no substitute backend is used')
class DistributedBatchTests(unittest.TestCase):
    def launch(self, directory, phase):
        env = os.environ.copy()
        # Remove accidental outer torchrun allocation; this test owns its rendezvous.
        for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                     'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   '--nnodes=1', '--nproc-per-node=2', '--max-restarts=0',
                   str(ROOT / 'tests' / 'ddp_worker.py'), '--workspace', str(directory),
                   '--phase', phase]
        options = dict(cwd=ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if os.name == 'nt':
            options['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options['start_new_session'] = True
        process = subprocess.Popen(command, **options)
        try:
            output, _ = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            stop_child_tree(process)
            output, _ = process.communicate(timeout=5)
            self.fail(f'Two-process CPU smoke exceeded 180 seconds; child processes terminated.\n{output}')
        self.assertEqual(process.returncode, 0, output)
        return output

    def test_two_process_gloo_uneven_real_samples_and_resume(self):
        temp_root = ROOT / '.tmp'
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='ddp-tests-', dir=temp_root) as folder:
            directory = Path(folder)
            make_manifest(directory, count=3)
            rows = [json.loads(line) for line in (directory / 'training.jsonl').read_text(encoding='utf-8').splitlines()]
            for index, row in enumerate(rows):
                row['sequence_id'] = 'validation_' + str(index)
            (directory / 'validation.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')
            self.launch(directory, 'first')
            first = json.loads((directory / 'rank_0_first.json').read_text(encoding='utf-8'))
            self.assertEqual(first['world_size'], 2)
            self.assertEqual(first['samples_seen'], 3, 'DDP carrier padding must not duplicate real samples')
            self.assertTrue((directory / 'rank_1_first.json').exists())
            checkpoint_path = directory / 'ddp_run' / 'last.pt'
            self.assertTrue(checkpoint_path.exists())
            self.assertTrue((directory / 'ddp_run' / 'best.pt').exists())
            self.assertTrue((directory / 'ddp_run' / 'best.json').exists())
            _, before = load_model(checkpoint_path)
            self.assertEqual(before['world_size'], 2)
            self.launch(directory, 'resume')
            result = json.loads((directory / 'rank_0_resume.json').read_text(encoding='utf-8'))
            self.assertEqual(result['samples_seen'], 6)
            validation_rows = [json.loads(line) for line in (directory / 'ddp_run' / 'validation.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([row['epoch'] for row in validation_rows], [1, 2])
            self.assertTrue(all(row['full_dataset'] and row['records'] == 3 for row in validation_rows))
            self.assertTrue(result['completed_requested_epochs'])
            self.assertTrue((directory / 'rank_1_resume.json').exists())
            model, after = load_model(checkpoint_path)
            self.assertGreater(after['progress']['optimizer_step'], before['progress']['optimizer_step'])
            self.assertTrue(all(torch.isfinite(value).all().item() for value in model.state_dict().values()))


if __name__ == '__main__':
    unittest.main()
