# synart_mech

Optional output checks and offline repair: [electronic-state validation](ELECTRONIC_VALIDATION.md). Existing weights remain usable; enable generation-time checks with `--electronic-config configs/electronic_repair.json`.

**English** | [简体中文](README.zh-CN.md)

synart_mech is a research model for **generating elementary reaction events**. Given the molecular state at the start of a step, it proposes bond and electron edits and ranks the resulting candidates. An elementary event is one step in a mechanism, not necessarily an entire reaction reported in an experiment.

The model reads three precomputed molecular views: electrostatic potential (ESP), steric features, and compact orbital features. Multi-head attention and cross-attention combine these views. A bond/electron (BE) matrix tracks the chemical state, supplies edit labels, and constrains candidate actions. **BE is not an encoder input, and target-side physics features are not supplied to the encoder.**

This repository provides code, tests, and configuration templates. GitHub is used for source code and documentation. Weights and processed results are managed separately; their hosting location will be specified later. See the [model card](MODEL_CARD.md) for training details and results, and the [source release guide](RELEASING.md) for the code upload list. The complete workflow is **reaction SMILES → CPU feature preparation → quality checks → neural training → single-step or beam prediction**. Training still reads the same prepared NPZ/JSONL files. PDF and structure-image extraction are outside this repository.

## Where to start

| Task | Guide |
|---|---|
| Use the prepared weight and interpret its results | [Model card](MODEL_CARD.md) |
| Prepare the GitHub source upload | [Release guide](RELEASING.md) |
| Compare free-generation Top-5 / check electronic states | [Common evaluation](SINGLE_STEP_EVALUATION.md), [electronic validation](ELECTRONIC_VALIDATION.md) |
| Understand inputs, train, and predict | This page |
| Prepare files and an environment on a cluster | [HPC setup](README_HPC.md), in Chinese |
| Submit Slurm training, resume, validation, or test jobs | [Multi-GPU guide](README_HPC_MULTI_GPU.md), in Chinese |
| Inspect the model and batch implementation | [Architecture](ARCHITECTURE.md), [batch training](BATCH_TRAINING.md) |
| Run tests or a bounded benchmark | [Validation guide](VALIDATION.md) |

## How it works

![synart_mech neural architecture](docs/architecture.png)

The image summarizes the neural core. The [current inference diagram](docs/ARCHITECTURE_ELECTRONIC.md) also shows the external electronic-state validator and bounded repair stage.

1. Encode source ESP, steric, and orbital features associated with the same atoms. Each view retains its own feature states; some presets share attention-layer weights.
2. Exchange information in six directed modality-to-modality directions and propose reaction sites. Each destination attends to the concatenated other two views; this does not imply six independent attention modules.
3. Generate a sequence of bond/electron edits. `COMMIT` finishes an event; the external BE executor checks conservation and structure validity. Optional electronic rules additionally check local charge, valence, H attachment and scoped bond patterns; bounded repair rescored by the model can propose corrected events.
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

### Prepare new data from reaction SMILES

Existing NPZ data can be used directly; this step is only for new molecules. Preparation requires RDKit, NumPy and an independently installed xTB executable. It does not require PyTorch or a GPU. Put xTB on `PATH`, use `--xtb /path/to/xtb`, or set `features.xtb_executable` in a private copy of [configs/preprocess.json](configs/preprocess.json). With that field null/omitted, `XTB_EXECUTABLE` is also accepted.

Each row describes one elementary event, not a complete multistep transformation. This proton-transfer example shows the required atom inventory:

```json
{"reaction_smiles":"[O+:1]([H:2])([H:3])[H:4].[N:5]([H:6])([H:7])[H:8]>>[O:1]([H:2])[H:3].[N+:5]([H:4])([H:6])([H:7])[H:8]","sequence_id":"example_proton_transfer","temperature_kelvin":null}
```

Here `.` separates molecules, `>>` separates source and target, and `[H:4]` is the transferred hydrogen. **Every atom, including hydrogen, must have its own explicit atom map, and both sides must conserve the same mapped atoms and electrons.** `[CH3:1]` does not individually map its three hydrogens. The program checks the supplied correspondence; it does not solve reaction atom mapping. The three-field `reactants>reagents>products` format is not accepted.

Text rows `mapped_source>>mapped_target|sequence_id` are also accepted. Bare reactions receive per-line IDs for convenience; these do not establish independent mechanisms. Curate mechanism IDs and split train/validation/test by group before preparing each split separately. JSONL preserves optional `conditions`, `condition_mask`, `feasibility_label`, `is_stop_label`, and `label_provenance`, subject to the existing loader's validation. Do not infer experimental failure labels from failed calculations.

```bash
python run.py prepare --input data/raw/train.jsonl --output-dir data/prepared/train --config configs/preprocess.json --limit 10
python run.py prepare --input data/raw/train.jsonl --output-dir data/prepared/train --config configs/preprocess.json
```

The first command computes up to ten records. The second continues the same dataset to completion, reusing committed molecular features. `--retry-failed` retries previously failed rows. The output directory must initially be empty; input files must be outside it. The program refuses to mix changed input, physical settings or software identities into an existing run. CPU allocation can change between invocations.

| Output | Purpose |
|---|---|
| `training.jsonl` | Successful observations, including repeated observations; NPZ paths remain relative |
| `shards/` | Cached source and target NPZs and adjacent computation metadata |
| `failures.jsonl` | Failed rows and reasons; never used as chemical negative labels |
| `preprocess_report.json` | Success/failure counts, elapsed time and partial/completion status |
| `preprocess.sqlite`, `preprocess_identity.json` | Resume journal and identity checks; retain with the output directory |

`complete: true` requires input exhaustion and no failed rows. A successful ten-row trial is not a completed dataset. The CLI exits with code 2 if the journal contains failed records; inspect the report. An interrupted run can resume from its journal, even if the final manifest was not exported before interruption. Do not run concurrent writers against one output directory. Use storage with reliable file locking; the wrapper is a single-node CPU job, not a multi-node dataset scheduler.

Set `resources.preprocess_workers` (concurrent molecules/records), `features.threads` (threads per xTB process), and `resources.cpu_budget` in a local config. Workers × threads must fit the CPU allocation. Defaults are one worker and one thread. This is separate from neural training's `num_workers` and `cpu_threads`. Preparation generates one ETKDG conformer per fragment, steric samples, GFN2-xTB ESP and compact MO coefficients, without geometry optimization or images. Successful raw quantum files are removed by default (`raw_policy: "failed"`); failed-job files remain for diagnosis.

### Read and check prepared data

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

For the stronger physics check, use `quality`. It checks source feature masks, BE/atom alignment and scope, per-fragment coverage, available computation logs and NPZ hashes. It reads target labels only. The presence of a file marked `complete` does not override failed or masked quantum calculations.

```bash
python run.py quality --manifest data/prepared/train/training.jsonl --limit 100 --output runs/quality_sample.json
python run.py quality --manifest data/prepared/train/training.jsonl --require-metadata --check-rdkit --output runs/quality_full.json
```

Omit `--limit` for full QC. Report paths must be new. Old datasets without adjacent metadata are reported as **provenance unverified**; `--require-metadata` makes that an error. Loader compatibility does not guarantee strict QC acceptance: very old files missing geometry masks/frames need separate review, not invented geometry flags or rewritten run data. Buried atoms may legitimately lack exposed ESP points. `--allow-missing-modalities` relaxes coverage checks but never excuses recorded physics failures or malformed arrays. QC limits default to 256 atoms and 32 event edits; match them to your model. Optional `--clean-manifest data/prepared/train/training_clean.jsonl` writes only checked valid records to a new manifest, without altering NPZs or the original manifest. Review rejected rows before choosing that file for a new experiment. Never replace a running experiment's manifest or use a filtered subset for an existing resume.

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

These are **teacher-forced diagnostics**: the model predicts the next edit given the correct previous edits. Edit-token accuracy is not complete-product accuracy, and center recall is not mechanism accuracy. For free-generation product Top-k, use the [common single-step evaluator](SINGLE_STEP_EVALUATION.md). It has an explicit shared protocol, not an exact reproduction of the FlowER paper or a complete-pathway benchmark.

The prepared asset has selected validation metrics in [MODEL_CARD.md](MODEL_CARD.md). Its stripped `best.pt` is suitable for inference and diagnostic evaluation without best selection; use the original training checkpoint for resume or `--select-best-dir`.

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

To prepare a source without running a model:

```bash
python run.py prepare-source --smiles "CCO" --output-dir .cache/source --config configs/preprocess.json
```

Unlike reaction preparation, a source-only SMILES may be unmapped: hydrogens and missing atom IDs are added within that state. Existing IDs are preserved. This does not infer a mapping to an unknown product. The command prints `source_npz` for inspection or later reuse.

With trained weights and a source NPZ, run a single-step prediction:

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 1 --beam-width 5 --output runs/example/candidates.json
```

Or compute the input directly from source SMILES, then load the model:

```bash
python run.py predict --checkpoint runs/example/best.pt --source-smiles "CCO" --preprocess-config configs/preprocess.json --source-cache-dir .cache/source --device cuda --steps 1 --output runs/example/candidates.json
```

The source preparation runs on CPU before allocating neural GPU memory. No target or reference product is required.

`--beam-width` controls retained routes in multi-step search. Single-step prediction preserves the existing behavior of returning all valid proposals, up to `--proposals-per-state` (default: four times beam width); it may therefore return more than five candidates when beam width is five. `--max-edits` defaults to 12 and is capped by the checkpoint's `max_event_edits`; set it explicitly for longer events. Add `--temperature-k 298.15` when reaction temperature is known, or omit it when unknown.

Output includes candidate BE states, edit lists, model log probabilities, and ranking scores. Optional `state.structure` contains mapped and unmapped connectivity SMILES for inspection; `--no-smiles` disables rendering. Stereo is explicitly unresolved after an edit, and conversion failures are reported rather than replaced by a guessed structure. A ranking score compares candidates; it is not an experimental success probability. Feasibility or STOP is enabled only when the checkpoint records training with both corresponding label classes. Feasibility scores remain uncalibrated.

Multi-step search needs physics features for each new state. It cannot reuse the preceding state's features or use a reference answer's features. Once xTB is configured, run from the repository root:

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 4 --builtin-physics --preprocess-config configs/preprocess.json --feature-refresh on_expand --max-expansions 100 --cache-dir .cache/physics --output runs/example/routes.json
```

The packaged backend uses the current Python interpreter and derives its paths at runtime. Its cache identity records settings, implementation hashes and software versions. The existing external interface remains available: replace the built-in options with `--feature-command-json configs/backend.json --physics-settings-json configs/physics.json`. For that interface, ensure the command's `python` and relative paths resolve in the intended environment. Never combine the two backend selections.

| Search option | Meaning |
|---|---|
| `--steps` | Maximum elementary-event depth; reaching it is not proof of a finished mechanism |
| `--beam-width` | Retained routes in multi-step search; single-step output is bounded by proposals per state |
| `--proposals-per-state` | Complete event proposals per expanded state; default is four times beam width |
| `--max-expansions` | Maximum complete event proposals inspected; not decoder calls or seconds |
| `--feature-refresh eager` | Default, retains prior behavior: compute new child features before pruning |
| `--feature-refresh on_expand` | Compute features only when a retained state becomes the next source; pruned and final-depth states need no calculation |
| `--feature-timeout` | Total timeout in seconds for one backend invocation; default 600; separate from per-fragment xTB timeout |
| `--ranking-weight`, `--length-penalty` | Weights for cumulative route scoring |

Every expanded state uses its own features. `on_expand` final candidates may have BE/SMILES but no newly computed physical arrays. Routes record their edits, structures and termination status. Only an explicitly supervised STOP is a completed path; budget/depth exhaustion remains incomplete. Route scores sum policy log-probabilities and weighted step rankings, minus a length cost. They are not a learned whole-route evaluator or calibrated feasibility probabilities. This independent beam implementation does not add MCTS or an autonomous synthesis planner.

The supplied backend uses one conformer per disconnected fragment, no additional geometry optimization, and a GFN2-xTB single-point calculation. Independent fragment conformers do not represent a reactant encounter geometry. The bridge currently rejects reconstruction of states with nonzero stereo labels. Experimental temperature and xTB electronic smearing temperature are separate settings. See [backend provenance and limitations](physics_backend/PROVENANCE.md).

## Optional electronic checks and offline repair

Add `--electronic-config configs/electronic_repair.json` to `predict` or `scripts/generate_synart_step_predictions.py` for generation-time repair. Without it the policy is `off`; available modes are `off`, `audit`, `enforce`, and `repair`. This changes search, not model weights, encoder inputs or the NPZ/JSONL schema. Use a local copy to change repair budgets.

For an existing result file, without a model or xTB calculation:

```bash
python scripts/repair_step_predictions.py --input outputs/original.jsonl --output outputs/repaired.jsonl --report outputs/repair_report.json
```

Offline repair replaces only uniquely repaired candidates, retains ambiguous alternatives as diagnostics, and preserves original slots/scores. Those scores are not probabilities of the repaired structures. Online repair must produce an admissible edit sequence and rescoring succeeds before it can enter search. Empty results with no stored molecular structure cannot be recovered from an error message alone.

The batch prediction exporter writes the ranked predictions, a compressed diagnostics sidecar and a run JSON; diagnostics are not extra Top-5 candidates. Compare raw and repaired runs separately using the [common evaluator](SINGLE_STEP_EVALUATION.md). Full rules and scope are in [ELECTRONIC_VALIDATION.md](ELECTRONIC_VALIDATION.md).

## Publishing and attribution

Keep actual paths, accounts, and run settings in `*.local.json`, ignored run directories, or outside the project. Before publishing:

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

These tools do not inspect Git history or the contents of private datasets. The export includes both language guides, the model card, release guide, electronic-state documentation and both allowlisted architecture images; runtime data, journals and weights stay outside the public package. Review the exported files and image content, and retain license and provenance files.

The BE representation and mechanism-generation problem framing are informed by [FlowER](https://github.com/FongMunHong/FlowER). This implementation uses discrete graph-edit generation, not FlowER's continuous electron-flow-matching objective. Related work:

> Joung et al. *Electron flow matching for generative reaction mechanism prediction*. Nature 645, 115–123 (2025). [DOI: 10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9).

Code is released under the [MIT License](LICENSE). Reused physics utilities and third-party attribution are documented in [PROVENANCE.md](physics_backend/PROVENANCE.md) and [NOTICE.md](physics_backend/upstream_notices/NOTICE.md). The reported model uses the original FlowER train/validation/test files, filtered and converted to physical features with the Synart preprocessing pipeline on a supercomputer. Processed data, weights and results are stored separately from the GitHub source repository.
