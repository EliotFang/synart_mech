# synart_mech

**English** | [简体中文](README.zh-CN.md)

A research prototype for elementary reaction-event generation from three
physics-derived molecular views: electrostatic potential (ESP), steric
environment, and compact orbital features. Each view has its own multi-head
self-attention stack; the three views are fused through six directed
cross-attention channels. The bond/electron (BE) matrix is an external ledger,
candidate boundary, and supervision target. It is **not** an encoder input, and
target-side physics features are not fed to the model.

The generative model is a **discrete graph-edit policy**, not a continuous
flow-matching model. It predicts a sparse sequence of bond/electron edits and a
COMMIT action; the BE ledger is updated only after a complete event is
committed. There is no velocity field, no continuous-time flow, and no FlowER
flow-matching training objective in this code.

This is a **code-only public release**. It does not include training data,
personal environments, trained checkpoints, or private run records. The
included default config is a small CPU starter template, not a recommended
production training scale.

> **Status:** code release only. No trained weights are published here.
> Current validation metrics are full-candidate **teacher-forced** diagnostics,
> not free-generation accuracy, product-yield prediction, or calibrated
> feasibility. Top-k step/pathway and conservation benchmarks are not yet
> implemented in this repository.

## Scope and known exclusions

This release is a **closed-shell main-group** research prototype. The current
data and model contract does **not** cover:

- **Transition-metal catalysis or organometallic cycles.** The V1 element scope
  is H, Li, Be, B, C, N, O, F, Na, Mg, Si, P, S, Cl, K, Ca, Br, I. Transition
  metals are outside the supported element set.
- **Pericyclic reactions and concerted cyclic transition states.** The current
  event interface is not validated for this reaction class.
- **Photochemical or excited-state reactions.** No photon, excited-state, or
  electronically nonadiabatic condition is represented.
- **Complete stereochemical edit generation.** Verified atom-stereo labels can
  be consumed, but arbitrary new stereochemistry is not generated.
- **General radical/open-shell reaction networks.** They are not a supported
  general case in this release.
- **Quantitative barriers, transition-state geometries, yields, or experimental
  feasibility without labels.** The repository does not predict these as
  calibrated quantities.

These are limitations of the current release, not a claim that the architecture
can never be extended.

## At a glance

| Area | What is implemented | Boundary |
|---|---|---|
| Input | JSONL manifest + NPZ features; atom-map alignment; reuse of precomputed physics | No automatic structure recognition from images or SDF |
| Elementary events | Site proposal, sparse edit sequence, COMMIT, BE conservation check | No complete stereochemical edit generation |
| Training | Real batches, padding/masks, atom-count bucketing, gradient accumulation, optional DDP | CUDA multi-GPU DDP is Linux-only |
| Candidates | Bounded candidates during training with forced gold retention; full candidates for diagnostics | Sampled training candidates cannot replace full validation |
| Validation and best | Full distributed validation, record-count checks, persistent `best.pt` / `best.json` | Best selection accepts full validation only |
| Search | Single-step and multi-step beam search | New states require fresh physics features |
| Conditions | Temperature with missing-value mask, verified atom stereo, extra-condition interface | No implicit room-temperature assumption |
| Scoring | Independent event ranking; feasibility/STOP heads when labels exist | Experimental feasibility must be supervised and calibrated |
| Not implemented | Full stereo edits, learned route critic, MCTS, transition-state/barrier prediction | Framework runs do not imply reliable chemistry |

Artificial perturbations are not experimental negatives. Teacher-forced
accuracy is not free-generation capability. A runnable framework does not by
itself establish reliable chemical prediction.

## Architecture

```text
source NPZ features
  ├─ ESP view ──────┐
  ├─ steric view ───┼─ directed cross-attention fusion ─ site proposal
  └─ orbital view ──┘                                  │
                                                       ├─ sparse edit decoder
                                                       ├─ event scorer
                                                       └─ optional feasibility/STOP heads

BE matrix: external state, edit target, conservation ledger
```

The target-side BE, element identities, atom maps, and verified stereo may be
used as labels. Target ESP/steric/orbital arrays are not encoder inputs. A
product from one step may become the source of a later step, so its full
physics features must be retained in a multi-step dataset.

## Installation

Python 3.10–3.12 is recommended. Install PyTorch for the target platform from
the [official selector](https://pytorch.org/get-started/locally/), then install
NumPy and RDKit.

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install numpy rdkit
# install the CPU or CUDA PyTorch build appropriate for the machine first
python -m pip install -e . --no-deps

python run.py --help
```

Do not copy virtual environments or native libraries across operating systems.
Existing NPZ training does not require xTB. Generating physics features for new
states requires an independent xTB executable; see
[`physics_backend/PROVENANCE.md`](physics_backend/PROVENANCE.md).

## Repository layout

```text
synart_mech/       model, ledger, data reader, training, evaluation, inference
physics_backend/   physics-feature bridge and provenance
configs/           public templates; private overrides use *.local.json
scripts/           benchmarks, resume tools, Slurm and release utilities
tests/             functional and isolation tests
data/              user-supplied data; not published
runs/              checkpoints, logs and run snapshots; not published
```

## Configuration

Start from a public template and create a private local config:

```bash
cp configs/train.json configs/train.local.json
# GPU example:
# cp configs/train_full_multi_gpu.json configs/train.local.json
```

`*.local.json` files are ignored by Git. Relative paths in a training JSON are
resolved relative to that JSON file. JSON values do not expand `$HOME` or
`${VAR}`; do not use `~` there.

The most important fields are:

| Field | Meaning |
|---|---|
| `train_manifest`, `validation_manifest` | JSONL manifests; NPZ paths are relative to the manifest |
| `output_dir` | Run directory; use a fresh directory for a new experiment |
| `size_index_path` | Precomputed atom-count index; leave empty for run-directory fallback |
| `device`, `precision` | `cpu` / `cuda`; `fp32` or `bf16` |
| `model_preset`, `model` | Preset name plus explicit overrides |
| `batch_size`, `accumulation_steps`, `batch_token_budget` | Per-rank microbatch, update accumulation, padded-atom budget |
| `epochs` | **Total target epochs**, not additional epochs during resume |
| `validation_limit` | `null` for full validation; zero is invalid |
| `save_best`, `require_best_on_resume` | Full-validation best policy and resume gate |
| `learning_rate`, `weight_decay`, `gradient_clip` | Optimization settings locked across resume |

## Data contract

A manifest is JSONL, one object per elementary step:

```json
{"source":"features/source.npz","target":"features/target.npz","sequence_id":"example_mechanism","temperature_kelvin":null}
```

`sequence_id` groups steps belonging to one mechanism. Keep the original mapped
atom identities; do not renumber atom maps merely to rename a model run.

Typical NPZ arrays:

| Array | Typical shape | Purpose |
|---|---|---|
| `be` | N × N | external state and edit labels |
| `atomic_numbers`, `atom_maps`, `atom_stereo` | N | elements, identity alignment, known stereo |
| `steric` | N × 64 × 5 | local direction, distance and occupation summary |
| `esp` | N × 32 × 5 | local point, potential and weight |
| `orbital` | N × 16 × 8 | local s/p, energy and occupation summary |
| `frames`, `frame_quality`, `geometry_mask` | N × 3 × 3 / N / N | local geometry and missingness |
| modality token masks | N × tokens | valid tokens; token count may vary |
| `atom_stereo_verified_mask` | N, optional | only verified stereo is trusted |

Missing temperature is `null`; do not silently replace it with room temperature.
Unreported, unattempted, or artificially perturbed reactions are not automatic
experimental negatives.

Audit a manifest without recomputing features:

```bash
python run.py audit --manifest data/train/training.jsonl --limit 100 --output runs/audit.json
```

The audit does not silently drop difficult records. Unsupported electronic
states, event lengths, or atom counts must be investigated and documented.

## Training

```bash
python run.py train --config configs/train.local.json
```

CUDA multi-GPU example; the GPU count is supplied by the operator:

```bash
export GPU_COUNT=2  # example only
python -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node "$GPU_COUNT" run.py train --config configs/train.local.json
```

Only rank 0 writes logs and checkpoints. Tail carrier batches use zero weight so
real samples are not double-counted. Slurm resource requests, process count and
CPU threads must agree; see [`README_HPC_MULTI_GPU.md`](README_HPC_MULTI_GPU.md).

Inspect the resolved model size:

```bash
python run.py parameters --config configs/train.local.json
```

Preset definitions live in `synart_mech/model_presets.json`. A `v03_large`
preset is available for larger experiments, but this public code release does
not include its trained weights.

## Resume and best checkpoints

Do **not** use a new public template to resume an existing run. Derive a resume
config from that run's `config.snapshot.json`:

```bash
export RUN_DIR='runs/example'
export TOTAL_EPOCHS=2  # example; must exceed the checkpoint's saved epoch

python scripts/prepare_resume_config.py \
  --source "$RUN_DIR/config.snapshot.json" \
  --output "$RUN_DIR/resume.local.json" \
  --epochs "$TOTAL_EPOCHS"

python run.py train \
  --config "$RUN_DIR/resume.local.json" \
  --resume "$RUN_DIR/last.pt"
```

The helper sets full validation, evaluation batch size, and the best-baseline
gate without changing the model, learning rate, batch, or data. Establish a
full-validation best baseline before enabling `require_best_on_resume`.

`last.pt` is the latest training state; `best.pt` is the evaluation-selected
checkpoint. Resume requires the same world size and locked model/data/optimizer
settings. `weights-only` also requires the same world size in the current
implementation.

A CPU-only read-only preflight can check schema, optimizer, progress, RNG,
manifest identity and best metadata before starting a job:

```bash
python scripts/preflight_resume.py \
  --checkpoint "$RUN_DIR/last.pt" \
  --config "$RUN_DIR/resume.local.json" \
  --world-size 4 \
  --expect-epoch 3 \
  --stage resume \
  --output "$RUN_DIR/preflight_resume.json"
```

Passing preflight does not prove NCCL, CUDA kernels, or every NPZ file is valid.

## Full validation, best selection, and test

```bash
python run.py evaluate --checkpoint runs/example/last.pt \
  --manifest data/val/training_clean.jsonl --all --split validation \
  --batch-size 1 --select-best-dir runs/example \
  --output runs/example/validation_full.json

python run.py evaluate --checkpoint runs/example/best.pt \
  --manifest data/test/training_clean.jsonl --all --split test \
  --batch-size 1 --output runs/example/test_full.json
```

Add `--device cuda` for GPU evaluation, or `--distributed` under torchrun for
multi-rank evaluation. Set `--max-atoms` to the actual data bound.

Best selection accepts **full validation only**. The lexicographic policy is:

```text
center recall@k (max)
→ teacher-forced token accuracy (max)
→ mean loss (min)
```

Validation manifest hash and evaluation signature must match. Test never selects
or tunes a model. Full canonical candidates can cost more memory than sampled
training; benchmark it on the target data.

The reported `center_recall_at_k`, `teacher_forced_token_accuracy`, and
`mean_loss` are teacher-forced diagnostics. They are not FlowER-style top-k step
accuracy, top-k pathway accuracy, or conservation under free generation.

## Prediction and physics backend

```bash
python run.py predict --checkpoint runs/example/best.pt \
  --source data/example/source.npz --beam-width 5 --steps 1 \
  --output runs/example/candidates.json
```

Single-step prediction receives only the source state. Without a trained
checkpoint, candidates are not evidence of predictive skill. Ranking is relative
to an empty event on the same source; cross-source scale and route-length
calibration are not claimed. Feasibility and STOP are enabled only when the
checkpoint was trained with the corresponding labels.

Multi-step generation needs fresh ESP/orbital features for new states and a
working xTB backend:

```bash
python run.py predict --checkpoint runs/example/best.pt \
  --source data/example/source.npz --steps 4 \
  --feature-command-json configs/backend.json \
  --physics-settings-json configs/physics.json \
  --cache-dir .cache/physics --output runs/example/routes.json
```

Set `XTB_EXECUTABLE` or put `xtb` on `PATH`. The physics bridge supports only
its documented closed-shell/stereo scope and checks BE round-trip consistency.
Independent fragment conformers are not a reactant collision pose. Change the
physics method, version, or conformer policy only with a new cache identity.
Experimental temperature is not xTB electronic smearing temperature.

## Platform scope

| Entry point | Linux | Native Windows |
|---|---|---|
| Python CPU / single-GPU CUDA training, evaluation, inference | supported code path | supported code path with local dependencies |
| CPU multiprocessing | requires PyTorch Gloo | requires PyTorch Gloo; verify locally |
| CUDA multi-GPU DDP | NCCL; verify on the actual cluster | explicitly unsupported; use Linux |
| Bash / Slurm submission | for configured Slurm clusters | not a native Windows entry point |

This table describes implementation scope, not a claim that every platform has
been validated. PyTorch documents Windows distributed support as experimental
and does not provide NCCL. Single-process runs do not initialize a distributed
backend.

## Privacy and release checklist

Never commit real paths, account names, quotas, run snapshots, logs,
checkpoints, data, or environments. The public templates only show configuration
shape.

Before publishing:

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

The export helper writes a checked public tree outside the source directory. It
does not copy `.git` history. A checker cannot protect against a browser
drag-and-drop upload of an entire private folder; inspect the upload set
manually. If credentials were ever committed, revoke and rotate them; deleting
the current file is not sufficient.

## Attribution and citation

The bond/electron representation convention and the general problem framing
are informed by FlowER (FongMunHong/FlowER, MIT). This repository is an
**independent discrete graph-edit implementation**, not the FlowER authors'
official release, not a FlowER checkpoint, and not a reimplementation of
FlowER's continuous flow-matching/velocity-field model. No FlowER code, weights,
or training objective is included here. The upstream license and attribution
are retained in:

```text
physics_backend/upstream_notices/FlowER-LICENSE
physics_backend/upstream_notices/NOTICE.md
physics_backend/PROVENANCE.md
```

The four files under `physics_backend/` are reused from the author's prior
Synart preprocessing project; they are not newly written quantum chemistry and
are not part of the neural architecture. Keep their provenance and upstream
notices when redistributing.

Related work:

```text
Joung, J. F.; Fong, M. H.; Casetti, N.; Liles, J. P.;
Dassanayake, N. S.; Coley, C. W.
Electron flow matching for generative reaction mechanism prediction.
Nature 645, 115–123 (2025).
https://doi.org/10.1038/s41586-025-09426-9
```

## License

Code in this repository is released under the MIT License; see
[`LICENSE`](LICENSE). The MIT grant does not cover training data, NPZ features,
or checkpoints, which are not redistributed here. Third-party notices and
provenance files must be retained.

## Contact

Open an issue on this repository for code questions. Do not post private HPC
paths, credentials, datasets, or checkpoints in issues.
