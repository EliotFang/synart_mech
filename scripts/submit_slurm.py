#!/usr/bin/env python3
"""Build an explicit, single-node Slurm submission; --dry-run never submits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


SCRIPTS = {
    'scratch': 'train_multi_gpu.sbatch',
    'resume': 'resume_multi_gpu.sbatch',
    'validate': 'validate_multi_gpu.sbatch',
    'test': 'test_multi_gpu.sbatch',
}


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--mode', choices=SCRIPTS, required=True)
    result.add_argument('--config', type=Path, required=True)
    result.add_argument('--gpus', type=positive, required=True)
    result.add_argument('--cpus', type=positive, required=True, help='Total CPUs per node, across all GPU processes')
    result.add_argument('--partition', required=True)
    result.add_argument('--time', required=True, help='Slurm wall-time format')
    result.add_argument('--memory', help='Slurm --mem value, e.g. a size supplied by your allocation')
    result.add_argument('--account')
    result.add_argument('--qos')
    result.add_argument('--constraint')
    result.add_argument('--checkpoint', type=Path)
    result.add_argument('--manifest', type=Path, help='Test manifest (required for test) or validation override')
    result.add_argument('--report', type=Path, help='Evaluation JSON output')
    result.add_argument('--select-best', action='store_true', help='Only allowed for full validation')
    result.add_argument('--python-bin', help='Compute-node Python; defaults to PYTHON_BIN, then this interpreter')
    result.add_argument('--cuda-module', help='Site CUDA module; inherits CUDA_MODULE when omitted, empty string disables it')
    result.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument('--dry-run', action='store_true')
    return result


def build_submission(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """Return sbatch argv and explicit environment overrides without submitting."""
    project = args.project_dir.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file() or not (project / 'run.py').is_file():
        raise ValueError('An existing config and project directory are required')
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    if config.get('device') != 'cuda':
        raise ValueError('GPU jobs require device="cuda" in config')
    if args.cpus < args.gpus or int(config['cpu_threads']) * args.gpus > args.cpus:
        raise ValueError('--cpus must cover --gpus * config cpu_threads')
    if not args.partition.strip() or not args.time.strip():
        raise ValueError('Provide nonempty --partition and --time')
    if args.mode == 'scratch' and args.checkpoint is not None:
        raise ValueError('Scratch does not accept a checkpoint; choose --mode resume')
    if args.mode != 'scratch' and args.checkpoint is None:
        raise ValueError('--checkpoint is required for resume/validate/test')
    if args.select_best and args.mode != 'validate':
        raise ValueError('--select-best is only allowed for validate')
    if args.mode in ('scratch', 'resume') and (args.manifest is not None or args.report is not None):
        raise ValueError('--manifest and --report are evaluation-only options')

    def configured_path(key: str) -> Path:
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Set {key} in the selected config')
        return (config_path.parent / Path(value).expanduser()).resolve()

    output = configured_path('output_dir')
    if args.mode == 'scratch' and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Scratch output_dir must be new or empty')
    if args.mode in ('scratch', 'resume'):
        if not configured_path('train_manifest').is_file():
            raise ValueError('train_manifest does not exist; update the selected config')
        if int(config.get('epochs', 0)) < 1:
            raise ValueError('Set a positive total epochs in the selected config')
    env = {
        'SYNART_PROJECT_DIR': str(project), 'CONFIG_PATH': str(config_path),
        'NPROC_PER_NODE': str(args.gpus), 'SELECT_BEST': '1' if args.select_best else '0',
        # Clear inherited overrides that could redirect a job to another dataset/run.
        'CHECKPOINT': '', 'VALIDATION_MANIFEST': '', 'TEST_MANIFEST': '', 'REPORT': '',
        'EVAL_MAX_ATOMS': '', 'EVAL_BATCH_SIZE': '', 'EVAL_CENTER_TOP_K': '',
        'TIMEOUT_SECONDS': '',
        'CUDA_MODULE': args.cuda_module if args.cuda_module is not None else os.environ.get('CUDA_MODULE', ''),
        # Keep the successful run's interpreter even if PATH names another Python.
        'PYTHON_BIN': args.python_bin or os.environ.get('PYTHON_BIN') or sys.executable,
    }
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError('The supplied checkpoint does not exist')
        env['CHECKPOINT'] = str(checkpoint)
    if args.mode in ('validate', 'test'):
        if args.mode == 'test' and args.manifest is None:
            raise ValueError('--manifest is required for test; no test path is inferred')
        manifest = args.manifest.expanduser().resolve() if args.manifest else configured_path('validation_manifest')
        if not manifest.is_file():
            raise ValueError('Evaluation manifest does not exist')
        env['TEST_MANIFEST' if args.mode == 'test' else 'VALIDATION_MANIFEST'] = str(manifest)
        if args.report is not None:
            env['REPORT'] = str(args.report.expanduser().resolve())
    script = project / 'scripts' / 'slurm' / SCRIPTS[args.mode]
    if not script.is_file():
        raise ValueError(f'Slurm entry point is missing: {script.name}')
    command = [
        'sbatch', '--nodes=1', '--ntasks=1', f'--cpus-per-task={args.cpus}',
        f'--gres=gpu:{args.gpus}', f'--partition={args.partition}', f'--time={args.time}',
        f'--job-name=synart_{args.mode}', f'--chdir={project}',
        f'--output={project / ("synart_" + args.mode + ".%j.%N.out")}', '--export=ALL',
    ]
    for option, value in (('mem', args.memory), ('account', args.account), ('qos', args.qos), ('constraint', args.constraint)):
        if value:
            command.append(f'--{option}={value}')
    command.append(str(script))
    return command, env


def main(argv: list[str] | None = None) -> int:
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        command, overrides = build_submission(args)
    except (ValueError, OSError, KeyError) as exc:
        arguments.error(str(exc))
    if args.dry_run:
        print(json.dumps({'command': command, 'environment_overrides': overrides}, indent=2))
        print(shlex.join(command))
        return 0
    # Invoked explicitly by the user, never at import time and never for --dry-run.
    environment = os.environ.copy()
    environment.update(overrides)
    try:
        return subprocess.run(command, env=environment, check=False).returncode
    except FileNotFoundError:
        arguments.error('sbatch is unavailable; submit on a Slurm login node or use --dry-run')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
