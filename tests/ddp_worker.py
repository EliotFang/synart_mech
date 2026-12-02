"""Tiny CPU/Gloo worker. Invoked only by the explicitly enabled DDP test."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# A smoke test must never allocate on a user's GPU.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'tests'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--phase', choices=('first', 'resume'), required=True)
    args = parser.parse_args()
    import torch
    from synart_mech.learning import train
    from test_batch_learning import training_config

    if int(os.environ.get('WORLD_SIZE', '1')) != 2:
        raise RuntimeError('DDP smoke requires exactly two torchrun workers')
    torch.set_num_threads(1)
    output = args.workspace / 'ddp_run'
    config = training_config(args.workspace / 'training.jsonl', output,
                             max_steps=0, epochs=1 if args.phase == 'first' else 2,
                             batch_size=1)
    config['ddp_backend'] = 'gloo'
    config['validation_manifest'] = str(args.workspace / 'validation.jsonl')
    config['validation_limit'] = None
    config['evaluation_batch_size'] = 1
    config['require_best_on_resume'] = args.phase == 'resume'
    config['accumulation_steps'] = 2
    resume = output / 'last.pt' if args.phase == 'resume' else None
    result = train(config, resume=resume)
    rank = int(os.environ['RANK'])
    (args.workspace / f'rank_{rank}_{args.phase}.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
