"""Submission builder tests: no Slurm, torch, GPU or job execution required."""
import json
import sys
from pathlib import Path

import pytest

from scripts.submit_slurm import build_submission, main, parser


@pytest.fixture
def submission(tmp_path, monkeypatch):
    monkeypatch.delenv('PYTHON_BIN', raising=False)
    monkeypatch.delenv('CUDA_MODULE', raising=False)
    (tmp_path / 'run.py').write_text('', encoding='utf-8')
    scripts = tmp_path / 'scripts' / 'slurm'
    scripts.mkdir(parents=True)
    for name in ('train', 'resume', 'validate', 'test'):
        (scripts / f'{name}_multi_gpu.sbatch').write_text('', encoding='utf-8')
    (tmp_path / 'train.jsonl').write_text('{}\n', encoding='utf-8')
    (tmp_path / 'val.jsonl').write_text('{}\n', encoding='utf-8')
    (tmp_path / 'model.pt').write_bytes(b'fixture; never loaded')
    config = tmp_path / 'train.local.json'
    config.write_text(json.dumps({'device': 'cuda', 'cpu_threads': 1, 'epochs': 1,
                                 'train_manifest': 'train.jsonl', 'validation_manifest': 'val.jsonl',
                                 'output_dir': 'new-run'}), encoding='utf-8')
    return ['--mode', 'scratch', '--config', str(config), '--gpus', '2', '--cpus', '2',
            '--partition', 'example', '--time', '00:10:00', '--project-dir', str(tmp_path)]


def mode(arguments, value):
    result = list(arguments)
    result[result.index('--mode') + 1] = value
    return result


def test_explicit_resources_and_no_submission_on_build(submission):
    command, env = build_submission(parser().parse_args(submission))
    assert '--gres=gpu:2' in command
    assert '--cpus-per-task=2' in command
    assert env['NPROC_PER_NODE'] == '2'
    assert env['SELECT_BEST'] == '0'
    assert env['CUDA_MODULE'] == ''
    assert command[-1].endswith('train_multi_gpu.sbatch')


def test_resource_options_required():
    with pytest.raises(SystemExit):
        parser().parse_args(['--mode', 'scratch'])


def test_resume_requires_explicit_checkpoint(submission):
    with pytest.raises(ValueError, match='checkpoint'):
        build_submission(parser().parse_args(mode(submission, 'resume')))
    directory = Path(submission[submission.index('--project-dir') + 1])
    args = mode(submission, 'resume') + ['--checkpoint', str(directory / 'model.pt')]
    command, env = build_submission(parser().parse_args(args))
    assert command[-1].endswith('resume_multi_gpu.sbatch')
    assert env['CHECKPOINT'].endswith('model.pt')


def test_scratch_refuses_existing_output(submission):
    directory = Path(submission[submission.index('--project-dir') + 1]) / 'new-run'
    directory.mkdir()
    (directory / 'last.pt').write_bytes(b'existing')
    with pytest.raises(ValueError, match='new or empty'):
        build_submission(parser().parse_args(submission))


def test_test_requires_manifest_and_cannot_select_best(submission):
    directory = Path(submission[submission.index('--project-dir') + 1])
    args = mode(submission, 'test') + ['--checkpoint', str(directory / 'model.pt')]
    with pytest.raises(ValueError, match='manifest'):
        build_submission(parser().parse_args(args))
    args += ['--manifest', str(directory / 'val.jsonl')]
    command, env = build_submission(parser().parse_args(args))
    assert env['TEST_MANIFEST'].endswith('val.jsonl')
    assert env['VALIDATION_MANIFEST'] == ''
    with pytest.raises(ValueError, match='select-best'):
        build_submission(parser().parse_args(args + ['--select-best']))


def test_validation_uses_config_and_opt_in_selection(submission):
    directory = Path(submission[submission.index('--project-dir') + 1])
    args = mode(submission, 'validate') + ['--checkpoint', str(directory / 'model.pt'), '--select-best']
    _, env = build_submission(parser().parse_args(args))
    assert env['VALIDATION_MANIFEST'] == str(directory / 'val.jsonl')
    assert env['SELECT_BEST'] == '1'


def test_dry_run_does_not_call_sbatch(submission, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError('dry-run must not execute anything')
    monkeypatch.setattr('scripts.submit_slurm.subprocess.run', forbidden)
    assert main(submission + ['--dry-run']) == 0
    assert 'environment_overrides' in capsys.readouterr().out


def test_cpu_allocation_consistency(submission):
    args = list(submission)
    args[args.index('--cpus') + 1] = '1'
    with pytest.raises(ValueError, match='cpus'):
        build_submission(parser().parse_args(args))


def test_interpreter_defaults_to_invoking_python(submission):
    _, env = build_submission(parser().parse_args(submission))
    assert env['PYTHON_BIN'] == sys.executable


def test_inherit_environment_without_resetting_cuda(submission, monkeypatch):
    monkeypatch.setenv('PYTHON_BIN', 'existing-python')
    monkeypatch.setenv('CUDA_MODULE', 'existing-cuda')
    _, env = build_submission(parser().parse_args(submission))
    assert env['PYTHON_BIN'] == 'existing-python'
    assert env['CUDA_MODULE'] == 'existing-cuda'


def test_explicit_environment_options_win(submission, monkeypatch):
    monkeypatch.setenv('PYTHON_BIN', 'existing-python')
    monkeypatch.setenv('CUDA_MODULE', 'existing-cuda')
    _, env = build_submission(parser().parse_args(
        submission + ['--python-bin', 'chosen-python', '--cuda-module', '']))
    assert env['PYTHON_BIN'] == 'chosen-python'
    assert env['CUDA_MODULE'] == ''
