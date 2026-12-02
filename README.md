# synart_mech

**English** | [简体中文](README.zh-CN.md)

synart_mech is a research model for **generating elementary reaction events**. Given the molecular state at the start of a step, it proposes bond and electron edits and ranks the resulting candidates. An elementary event is one step in a mechanism, not necessarily an entire reaction reported in an experiment.

The model reads three precomputed molecular views: electrostatic potential (ESP), steric features, and compact orbital features. Multi-head attention and cross-attention combine these views. A bond/electron (BE) matrix tracks the chemical state, supplies edit labels, and constrains candidate actions. **BE is not an encoder input, and target-side physics features are not supplied to the encoder.**

This repository provides code, tests, and configuration templates. **Data and trained weights are not included.** The training entry point expects prepared feature files; it does not directly read PDFs, structure images, or raw SMILES.

## Where to start

| Task | Guide |
|---|---|
| Understand inputs, train, and predict | This page |
| Prepare files and an environment on a cluster | [HPC setup](README_HPC.md), in Chinese |
| Submit Slurm training, resume, validation, or test jobs | [Multi-GPU guide](README_HPC_MULTI_GPU.md), in Chinese |
| Inspect the model and batch implementation | [Architecture](ARCHITECTURE.md), [batch training](BATCH_TRAINING.md) |
| Run tests or a bounded benchmark | [Validation guide](VALIDATION.md) |

## How it works

![synart_mech architecture](docs/architecture.png)

1. Encode source ESP, steric, and orbital features associated with the same atoms. Each view retains its own feature states; some presets share attention-layer weights.
2. Exchange information through six directed cross-attention channels and propose reaction sites.
3. Generate a sequence of bond/electron edits. `COMMIT` finishes an event; the external BE executor then checks conservation and structure validity and applies the edits.
4. Rank candidate events. Single-step prediction returns candidate states; multi-step beam search retains several candidates for further expansion.

`COMMIT` ends the current event. `STOP` ends the path. Feasibility and STOP predictions require their own supervised labels; ordinary step-prediction training does not establish either capability.

The current scope is closed-shell chemistry within the supported main-group element set. General transition-metal catalysis, radical networks, photochemistry, pericyclic chemistry, and complete stereochemical generation have not been validated. Compact orbital features are not NBO interaction energies, and the model does not directly predict transition states, activation barriers, or yields.

## Installation

Run the commands from the repository root. Python 3.10 or later is required. Training, evaluation, and prediction also require PyTorch 2.7 or later, below 3.0. Install the appropriate CPU or CUDA build using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

After installing PyTorch, install the project and its chemistry dependency:

```bash
python -m pip install -e ".[chem]"
python run.py --help
```

This installs the declared NumPy and RDKit dependencies. Tests additionally require `pytest`. Training from existing NPZ files does not call xTB. An independent xTB executable is needed only when computing features for new states.

| Execution mode | Platform notes |
|---|---|
| CPU or single-GPU CUDA | Code paths are available on Linux and native Windows with platform-specific dependencies |
| DataLoader workers: `num_workers > 0` | Do not require Gloo; worker processes are separate from DDP |
| CPU distributed training (DDP) | Requires a PyTorch build with Gloo |
| Multi-GPU CUDA DDP | Linux / NCCL; native Windows CUDA DDP is not supported by this project |
| macOS | Use CPU; no MPS workflow is documented here |
| Slurm scripts | Linux cluster commands, not native PowerShell commands |

Recreate the environment on each operating system instead of copying a virtual environment or native libraries. These are implementation paths, not a claim that every platform and hardware combination has been tested.

## Input data

A JSONL manifest contains one JSON object per elementary step:

```json
{"source":"features/source.npz","target":"features/target.npz","sequence_id":"example_mechanism","temperature_kelvin":null}
```

For example:

```text
data/train/
  training.jsonl
  features/
    source.npz
    target.npz
```

- `source` identifies the starting state's feature file.
- `target` identifies the labels after this step. Only BE, elements, atom maps, and optional stereo labels are read; target physics features are not used as model inputs.
- `sequence_id` groups steps from the same mechanism for split checks.
- `temperature_kelvin` is a temperature in Kelvin, such as `298.15`. Use `null` or omit it when unknown; missing values are not replaced with room temperature.

Feature paths must be **relative paths inside the manifest's directory**. Absolute paths and `../` escapes are rejected. Source and target must have the same atom-map inventory; the loader aligns labels by atom map.

Required and optional source NPZ fields are listed below. `N` includes any explicitly represented hydrogen atoms. `L` is the number of feature points per atom and may differ between modalities.

| Field | Shape | Requirement |
|---|---|---|
| `be` | `N × N` | Required; bond/electron state |
| `coordinates` | `N × 3` | Required; atomic coordinates |
| `atomic_numbers`, `atom_maps`, `atom_stereo`, `component_id` | Each `N` | Required integer arrays |
| `steric`, `esp` | Each `N × L × 5` | Required; their token counts may differ |
| `orbital` | `N × L × 8` | Required compact orbital features |
| `steric_mask`, `esp_mask`, `orbital_mask` | Corresponding `N × L` | Required; mark valid feature points rather than padding |
| `frames`, `frame_quality`, `geometry_mask` | `N × 3 × 3`, `N`, `N` | Optional; missing geometry is treated as unknown |
| `atom_stereo_verified_mask` | `N` | Optional; unverified stereo is not treated as known input |
| `orbital_direction_mask`, `modality_mask` | Orbital `N × L`, `N × 3` | Optional; defaults are supplied by the loader |

Token counts are not fixed at 64, 32, and 16. Arrays must be numeric or boolean and finite; object arrays are not accepted. A target NPZ needs at least `be`, `atomic_numbers`, and `atom_maps`. Keep the full features if that target will be a source in a later step.

Check the first 100 records without recomputing features; omit `--limit 100` to audit the whole manifest:

```bash
python run.py audit --manifest data/train/training.jsonl --limit 100 --output runs/audit.json
```

Reading source stereo labels does not imply complete stereo generation: the current inference executor marks generated stereo as unknown after changing BE. Artificially corrupted candidates are also not experimental failures and cannot establish experimental feasibility.

## Configure and train from scratch

Create a local configuration from a template.

Linux / macOS:

```bash
cp configs/train.json configs/train.local.json
```

Windows PowerShell:

```powershell
Copy-Item configs/train.json configs/train.local.json
```

The CPU template uses `small`, one epoch, and batch size 1. For a new GPU experiment, copy `configs/train_full_multi_gpu.json` instead: its defaults are `scaled`, CUDA, FP32, and batch size 4 per GPU. Both are starter templates; set your own data and output paths.

| Setting | Fields and meaning |
|---|---|
| Data | `train_manifest`, `validation_manifest` |
| Outputs | `output_dir`; use a new directory for a new experiment. `size_index_path` selects the atom-count index; leaving it empty uses the run directory |
| Device | `device`: `cpu` or `cuda`; `precision`: `fp32` or `bf16`. GPUs without BF16 support must use FP32 |
| Model | `model_preset`; explicit entries in `model` override the preset |
| Batch size | `batch_size` is a per-process upper bound. `batch_token_budget` bounds batch size times the batch's maximum atom count; `0` disables that budget |
| Accumulation | `accumulation_steps` batches per optimizer update |
| CPU and loading | `cpu_threads` and `num_workers` are per training process; account for all GPU processes when allocating CPUs |
| Training length | `epochs` is the total target. Use `max_records: 0` and `max_steps: 0` for unrestricted full-data training |
| Input limits | `max_atoms`, `model.max_event_edits`; exceeding them raises an error instead of silently dropping records |
| Validation | `validation_limit: null` means full validation. `evaluation_batch_size` is separate from training batch size. `save_best: true` enables best-checkpoint selection |

Paths in a training JSON are relative to that JSON's directory. NPZ paths are relative to the manifest. Command-line paths are relative to the working directory. JSON paths do not expand `$HOME`, `${VAR}`, or `~`.

Recorded preset estimates are approximately 3.17M parameters for `small`, 14.15M for `scaled`, and 23.11M for `v03_large`. `flower_scale` has the same settings as `v03_large` and remains available for existing configurations. Inspect the actual count after applying overrides:

```bash
python run.py parameters --config configs/train.local.json
python run.py train --config configs/train.local.json
```

The second command starts training. For one GPU, set `device` to `cuda`; for Linux multi-GPU launches, use the [multi-GPU guide](README_HPC_MULTI_GPU.md). Single-process training does not initialize DDP.

Training may sample candidate edits while retaining all gold edits. This does not subsample training records. Evaluation uses the complete candidate set; if it runs out of GPU memory on large molecules, reduce `evaluation_batch_size` separately.

## Training outputs

| File | Purpose |
|---|---|
| `config.snapshot.json` | Resolved run configuration; the starting point for resume |
| `last.pt` | Latest saved model, optimizer, and progress for continuation |
| `metrics.jsonl` | Training statistics at parameter updates |
| `validation.jsonl` | Validation results after completed epochs |
| `best.pt`, `best.json` | Validation-selected weights and their metadata; keep both |
| `result.json` | End-of-process status; check `completed_requested_epochs` for completion |

After each complete epoch, training saves `last.pt`, then all ranks share the validation records. **The next training epoch waits for validation to finish.** If a job stops during validation, resuming does not automatically rerun that missed validation; evaluate the saved checkpoint separately first.

Best selection first maximizes `center_recall_at_k`, then breaks ties with `teacher_forced_token_accuracy`, then with lower `mean_loss`. It does not simply select the lowest loss.

## Standalone validation and test

These examples use `runs/example`. Include `--all` for a full evaluation: without it, the command defaults to the first 100 records. The default device is CPU; request CUDA explicitly when needed.

```bash
python run.py evaluate --checkpoint runs/example/last.pt --manifest data/val/training_clean.jsonl --all --split validation --device cuda --batch-size 1 --max-atoms 256 --center-top-k 32 --select-best-dir runs/example --output runs/example/validation_full.json
```

Match `--max-atoms` and `--center-top-k` to the experiment's validation settings. Best selection requires full validation, an epoch-boundary checkpoint, and matching dataset identity and evaluation settings. Omit `--select-best-dir` when inspecting a partial-epoch checkpoint. Check for `full_dataset: true`, equal `evaluated_records` and `dataset_records`, and `candidate_mode: "full"` in the report.

Once model selection is complete, evaluate the independent test set without selecting another checkpoint:

```bash
python run.py evaluate --checkpoint runs/example/best.pt --manifest data/test/training_clean.jsonl --all --split test --device cuda --batch-size 1 --max-atoms 256 --center-top-k 32 --output runs/example/test_full.json
```

The template's `test_manifest` field records a path only; training does not automatically run test. Supply `--manifest` explicitly.

These are **teacher-forced diagnostics**: the model predicts the next edit given the correct previous edits. Edit-token accuracy is not complete-product accuracy, and center recall is not mechanism accuracy. The repository does not yet implement product/pathway Top-k benchmarks matching the FlowER paper.

## Resume an existing run

Use the run's own `config.snapshot.json`, not a fresh public template. Preserve the working environment and original data. For example, raise the total target to four epochs:

```bash
python scripts/prepare_resume_config.py --source runs/example/config.snapshot.json --output runs/example/resume.local.json --epochs 4
```

Four is an example total, not four additional epochs, and must exceed the source configuration's previous total target. Keep the output beside the snapshot so relative paths retain their meaning. The helper refuses to overwrite an existing output.

The helper enables a requirement for an existing full-validation best checkpoint. If `best.pt` and `best.json` are absent, first run full validation with best selection on a checkpoint from a completed epoch that is no longer being written. Then run the resume preflight and continuation steps described in the [multi-GPU guide](README_HPC_MULTI_GPU.md).

For a checkpoint trained with one process:

```bash
python run.py train --config runs/example/resume.local.json --resume runs/example/last.pt
```

Multi-GPU checkpoints require the original process count. Changing GPU count on resume is not supported, including with `--weights-only`. Model structure, training manifest, batch, accumulation, precision, and other locked settings must match. Directory names such as v0.3 or v0.4 do not establish compatibility; the loader checks the checkpoint's internal format and model structure.

## Generate candidate reactions

With trained weights and a source NPZ, run a single-step prediction:

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 1 --beam-width 5 --output runs/example/candidates.json
```

`--beam-width` controls how many candidates are retained. `--max-edits` defaults to 12 and is capped by the checkpoint's `max_event_edits`; set it explicitly for longer events. Add `--temperature-k 298.15` when reaction temperature is known, or omit it when unknown.

Output includes candidate BE states, edit lists, model log probabilities, and ranking scores. A ranking score compares candidates; it is not an experimental success probability. Feasibility or STOP is enabled only when the checkpoint records training with both corresponding label classes. Feasibility scores remain uncalibrated.

Multi-step search needs physics features for each new state. It cannot reuse the preceding state's features or use a reference answer's features. Once xTB is configured, run from the repository root:

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 4 --feature-command-json configs/backend.json --physics-settings-json configs/physics.json --cache-dir .cache/physics --output runs/example/routes.json
```

This computes and caches features as needed. `configs/backend.json` specifies the backend command; its `python` must resolve to the intended environment, and its relative paths use the working directory. `configs/physics.json` controls threads, point counts, xTB timeouts, and related settings. Put xTB on `PATH` or set `XTB_EXECUTABLE`.

The supplied backend uses one conformer per disconnected fragment, no additional geometry optimization, and a GFN2-xTB single-point calculation. Independent fragment conformers do not represent a reactant encounter geometry. The bridge currently rejects reconstruction of states with nonzero stereo labels. Experimental temperature and xTB electronic smearing temperature are separate settings. See [backend provenance and limitations](physics_backend/PROVENANCE.md).

## Publishing and attribution

Keep actual paths, accounts, and run settings in `*.local.json`, ignored run directories, or outside the project. Before publishing:

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

These tools do not inspect Git history or the contents of private datasets. The current export allowlist omits `README.zh-CN.md` and `docs/`; review the export and include the Chinese guide and architecture image separately before publishing a complete package. Retain license and provenance files.

The BE representation and mechanism-generation problem framing are informed by [FlowER](https://github.com/FongMunHong/FlowER). This implementation uses discrete graph-edit generation, not FlowER's continuous electron-flow-matching objective. Related work:

> Joung et al. *Electron flow matching for generative reaction mechanism prediction*. Nature 645, 115–123 (2025). [DOI: 10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9).

Code is released under the [MIT License](LICENSE). Reused physics utilities and third-party attribution are documented in [PROVENANCE.md](physics_backend/PROVENANCE.md) and [NOTICE.md](physics_backend/upstream_notices/NOTICE.md). Data, NPZ features, and checkpoints are not distributed here; their permissions must be established separately.
