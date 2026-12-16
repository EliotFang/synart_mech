# synart_mech

**English** | [简体中文](README.zh-CN.md)

**synart_mech predicts one elementary reaction step.** Starting from a molecular state, it proposes bond and electron changes, then ranks the resulting candidate states. It is a step-level model: it does not predict a complete mechanism, reaction yield, transition state, or synthesis route.

The model uses three precomputed molecular views — electrostatic potential (ESP), steric features, and compact orbital features — with a bond/electron (BE) ledger. The BE ledger is not an encoder input. An optional electronic-state check can validate or repair generated candidates.

This repository accompanies the manuscript **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation** (ChemRxiv preprint in preparation).

## What you can do

- Run a **single-step prediction** from a molecular state.
- Use the ranked candidate states to inspect possible bond/electron edits.
- Optionally enable electronic-state checking and repair.
- Run a multi-step search (beam search) when you need several connected events.

The model is intended for closed-shell chemistry in the supported main-group element set. Transition-metal chemistry, broad radical chemistry, photochemistry, and full stereochemical generation are not covered.

## Get the code and weights

```bash
git clone https://github.com/EliotFang/synart_mech.git
cd synart_mech
```

Download the released inference checkpoint `best.pt` from the [GitHub release 0.5.0](https://github.com/EliotFang/synart_mech/releases/tag/0.5.0) and save it as:

```text
weights/best.pt
```

The checkpoint hash and evaluation results are in [MODEL_CARD.md](MODEL_CARD.md). The checkpoint is for inference; it is not a full training-restore checkpoint.

## Install

Python 3.10 or later is required. Install PyTorch (2.7 or later, below 3.0) using the [PyTorch instructions](https://pytorch.org/get-started/locally/), then install this repository:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell

python -m pip install -e ".[chem]"
python run.py --help
```

Installing from SMILES or computing features for a new molecular state also requires an independent **xTB** executable on `PATH`.

## Quick start

Run a single-step prediction directly from a SMILES string:

```bash
python run.py predict \
  --checkpoint weights/best.pt \
  --source-smiles "CCO" \
  --preprocess-config configs/preprocess.json \
  --source-cache-dir .cache/source \
  --device cuda \
  --steps 1 \
  --beam-width 5 \
  --max-edits 32 \
  --output outputs/prediction.json
```

Use `--device cpu` if no GPU is available. For an already prepared feature file:

```bash
python run.py predict \
  --checkpoint weights/best.pt \
  --source data/source.npz \
  --device cpu \
  --steps 1 \
  --beam-width 5 \
  --output outputs/prediction.json
```

The output contains candidate molecular states, suggested edits, model scores, and, when available, readable structure information. A raw single-step run may return more than five candidates; use the first five ranked slots when comparing with a Top-5 protocol. Scores are ranking values, not experimental success probabilities.

## Optional electronic-state check

To check the proposed states and allow bounded electronic-state repair during generation:

```bash
python run.py predict \
  --checkpoint weights/best.pt \
  --source-smiles "CCO" \
  --preprocess-config configs/preprocess.json \
  --device cuda \
  --steps 1 \
  --beam-width 5 \
  --electronic-config configs/electronic_repair.json \
  --output outputs/prediction_checked.json
```

This does not change the model weights. It adds an external validation/repair step. See [ELECTRONIC_VALIDATION.md](ELECTRONIC_VALIDATION.md) for the rules and limits.

## Using your own reaction data

For inference, the model only needs a **source** molecular state; no target product is required.

For evaluation or training, prepare mapped elementary-step rows. Every atom, including hydrogen, must have an explicit atom map. For example:

```json
{"reaction_smiles":"[O+:1]([H:2])([H:3])[H:4].[N:5]([H:6])([H:7])[H:8]>>[O:1]([H:2])[H:3].[N+:5]([H:4])([H:6])([H:7])[H:8]","sequence_id":"example_proton_transfer","temperature_kelvin":null}
```

Prepare features with:

```bash
python run.py prepare \
  --input data/raw/train.jsonl \
  --output-dir data/prepared/train \
  --config configs/preprocess.json
```

New SMILES data need xTB. Existing feature files (`.npz`) do not need xTB. The prepared output includes `training.jsonl`, `shards/`, `failures.jsonl`, and a preprocessing report. The first run can be limited with `--limit 10`; after checking it, rerun without the limit to process the full file.

For benchmark evaluation and training, see the guides below. If you only want to use the released weights, you do not need to prepare training data.

## Results and model details

- [MODEL_CARD.md](MODEL_CARD.md): training setup, validation metrics, single-step results, limitations, and checkpoint details.
- Evaluation result files accompany the ChemRxiv preprint **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation** as supplementary data.
- Training data and processed feature files (`.npz`) are not included in this repository.

## Documentation

| Topic | Guide |
|---|---|
| Model and released results | [Model card](MODEL_CARD.md) |
| Architecture | [Architecture](ARCHITECTURE.md), [current inference diagram](docs/ARCHITECTURE_ELECTRONIC.md) |
| Single-step evaluation | [Single-step evaluation](SINGLE_STEP_EVALUATION.md) |
| Electronic-state checks | [Electronic validation](ELECTRONIC_VALIDATION.md) |
| Training from scratch | [Training setup (Chinese)](README_HPC.md) |
| Multi-GPU training on Slurm | [Multi-GPU guide (Chinese)](README_HPC_MULTI_GPU.md) |

## License

Code is released under the [MIT License](LICENSE). Reused physics utilities and third-party notices are in [PROVENANCE.md](physics_backend/PROVENANCE.md) and [NOTICE.md](physics_backend/upstream_notices/NOTICE.md). Separate terms for weights and result files are described with the released assets.

The reaction-event formulation is related to [FlowER](https://github.com/FongMunHong/FlowER). The present implementation uses discrete graph edits rather than FlowER's continuous electron-flow matching. Related paper: Joung et al., *Electron flow matching for generative reaction mechanism prediction*, *Nature* **645**, 115–123 (2025), [doi:10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9).
