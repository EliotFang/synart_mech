# synart_mech model card

This card describes the prepared **epoch-11 inference checkpoint** and the accompanying single-step results. It is separate from the generic training templates. The source package is version **0.5.0**; the checkpoint schema remains `synart_mech_tri_physics_batch_v2`. Electronic-state validation is an optional external generation/repair stage, not a new neural architecture or a retrained checkpoint.

Associated manuscript: **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation** (ChemRxiv preprint in preparation).

## Files and intended use

The inference weights are distributed through [GitHub release 0.5.0](https://github.com/EliotFang/synart_mech/releases/tag/0.5.0). The processed result files are provided as supplementary data with the ChemRxiv preprint. Training data and processed NPZ files remain outside the source repository.

`best.pt` is **92,718,917 bytes (88.42 MiB)**. Its SHA-256 is:

```text
697480455598f31b732bccedefed6dcec1f3d900b802712ef4adc021444f7d6c
```

The original experimental checkpoint hash was `5044a991fb88c2b3d157c555372c037620979b2fb497256b17bdf2f604db38ae`. Removing configuration paths, optimizer state, progress and RNG state changes the file hash. The model tensors and `model_config` are preserved. Historical prediction metadata refers to the original checkpoint hash.

For a prepared source NPZ, place an available inference weight at `weights/best.pt` and run from the source repository:

```bash
python run.py predict --checkpoint weights/best.pt --source data/source.npz --device cuda --steps 1 --beam-width 5 --max-edits 32 --output outputs/prediction_raw.json
python run.py predict --checkpoint weights/best.pt --source data/source.npz --device cuda --steps 1 --beam-width 5 --max-edits 32 --electronic-config configs/electronic_repair.json --output outputs/prediction_checked.json
```

The two commands write separate raw and checked outputs. Use `--device cpu` for CPU inference. The architecture is loaded from the checkpoint: do not instantiate the default `small` preset to load these weights. Missing `--electronic-config` means checks are **off**. Source preparation, multi-step physics refresh and batch export are described in the [main guide](README.md) and [single-step guide](SINGLE_STEP_EVALUATION.md).

**Inference does not require four GPUs. Training resume does.** This asset lacks optimizer/progress state and cannot be used for exact resume or to rebuild a training best-selection baseline. The current training loader also requires the recorded `world_size=4`, even for `--weights-only`; the latter requires a matching model config and a new output directory. It does not support single-GPU fine-tuning from this asset through that flag. For genuine continuation, retain the original private `last.pt`, snapshot, data and environment. The loader checks schema, architecture and world size on training initialization.

## Model and training record

| Item | Recorded value |
|---|---|
| Parameters | 23,106,309 |
| Preset | `v03_large` (`flower_scale` is a configuration alias) |
| Width / attention heads | 256 / 8 |
| Token / atom / fusion / decoder / scorer layers | 3 / 6 / 4 / 4 / 2 |
| Feed-forward multiplier / dropout | 4 / 0.1 |
| Training / validation records | 1,619,318 / 18,141 |
| Completed epochs / optimizer updates | 11 / 70,034 |
| Recorded samples seen | 17,812,498 |
| Hardware / precision | 4 × Tesla V100-SXM2-16GB / FP32 |
| Historical PyTorch build | 2.5.1+cu121 |
| AdamW learning rate / weight decay / clipping | 0.0001 / 0.01 / 1.0 |
| Per-rank batch cap / gradient accumulation | 64 / 2 |
| Atom token budget / maximum atoms (including H) | 4096 / 654 |
| Maximum edits per event | 32 |
| Training candidates | Sampled, center K=24; gold edits retained |
| Validation | Full canonical candidates; center recall K=32 |

The batch cap is not a fixed effective batch size: atom bucketing and token budgets change the number of records per batch. The public templates are deliberately smaller and are not a reproduction of this run. New installations follow `pyproject.toml` (PyTorch 2.7–2.x); the historical 2.5.1 environment is recorded for provenance, not asserted to satisfy the current package dependency range. Preserve a working training environment for continuation and verify inference on the chosen new build.

The starting data are the original **train, validation and test files provided with the FlowER paper** through its code/data links. Synart's preprocessing pipeline was run on a supercomputer to filter for the supported main-group, closed-shell scope and compute the three physical feature views. The resulting NPZ/JSONL data are stored separately. The 1,619,318 training and 18,141 validation records above refer to the processed manifests used by this run; they are not the unfiltered upstream file sizes. See the [FlowER repository](https://github.com/FongMunHong/FlowER) and Joung et al., *Nature* **645**, 115–123 (2025), [DOI](https://doi.org/10.1038/s41586-025-09426-9).

## Validation selection

The selected checkpoint is epoch 11. Best selection first maximizes center recall, then teacher-forced token accuracy, then minimizes loss. On all 18,141 validation records:

| Metric | Value |
|---|---:|
| Center recall@32 | 0.9998799736 |
| Teacher-forced token accuracy | 0.9152791321 |
| Mean objective | 0.1958383184 |

These are diagnostics given gold edit prefixes, **not** product-generation accuracy, full-mechanism accuracy or experimental feasibility. The first three training epochs used a smaller validation subset; a full epoch-3 baseline and later full validations were recorded. Do not merge subset and full-validation numbers into one comparable curve.

## Single-step generation results

Counts below use a fixed denominator, all product components, stereo ignored, and the first five ranked candidate slots. Synart retains supplied order; FlowER uses descending sample frequency with stable ties. Invalid, missing or duplicate slots do not promote later candidates. FlowER used five samples per input. This common protocol is not an exact reproduction of the FlowER paper's evaluation.

| Set | Model/output | Top-1 | Top-5 |
|---|---|---:|---:|
| Test subset, 1,000 rows | FlowER | 860/1000 | 955/1000 |
| | Synart raw | 624/1000 | 755/1000 |
| | Synart electronic v1 | 635/1000 | 763/1000 |
| Fukuyama collection, 447 steps | FlowER original | 51/447 | 77/447 |
| | Synart raw | 46/447 | 64/447 |
| | Synart electronic v1 | 53/447 | 83/447 |

The 1,000-row set is an ordered convenience subset, described by the producer as the first 1,000 rows after main-group filtering; it is not a random test sample. It includes 214 unchanged-state references. Such records can represent legitimate termination; their presence alone does not establish annotation errors. Do not use this subset as a whole-test estimate.

The Fukuyama set has 447 step records across 49 sequence identifiers drawn from a 50-question collection. It evaluates one step at a time, not recovery of complete routes. Electronic v1 gained 19 Top-5 hits over raw Synart on these rows. The repair rules were developed using this collection, so the gain is a **development-set result for the repair procedure**, not an independent held-out estimate. Dataset overlap, duplicate steps and uncertainty still need separate reporting. The results do not establish general superiority over FlowER or a causal benefit of the three modalities; matched ablations remain needed.

In a separate, unblinded chemist review of the first five candidates, accepting the correct main product and reasonable alternative protonation, the supplied CSV contains **112/447 Synart** and **91/447 FlowER** positives. That review compared electronic v1 against a **legacy repaired FlowER output**, not the raw FlowER row above. Both models were accepted on 48 steps; FlowER only on 43; Synart only on 64; neither on 292. Manual and strict results answer different questions and must be reported separately.

The later **offline v3** Synart output is another post-processing run: 47/447 Top-1 and 65/447 Top-5. It must not be substituted for the 83/447 generation-time result. Legacy stored-order FlowER summaries report different Top-1 values; use the common frequency-ranked protocol for the main comparison.

## Scope and limitations

- The encoder uses source ESP, steric and compact orbital features. Neither BE nor target physics is an encoder input. BE and the electronic layer constrain symbolic edits outside the network.
- The release has no trained STOP or feasibility supervision (`train_stop=false`, `train_feasibility=false`). Rankings are not calibrated success probabilities; beam depth exhaustion is not a completed mechanism.
- Temperature and stereo fields exist, but temperature response and complete stereochemical generation have not been established. The checkpoint has `condition_width=0` for extra condition vectors.
- One conformer and separate fragment geometries do not describe a reaction encounter ensemble. Local orbital summaries lose cross-atom relative phase and are not NBO stabilization energies.
- Charge/valence rules do not establish ground-state energy, barriers, acid–base equilibrium or experimental feasibility. General radicals, transition metals and excited-state chemistry are unsupported. Isotope conservation is checked where isotope data are supplied; the generated BE-state interface is not a complete isotope propagation system.
- Repaired outputs are a new search result. Online repair rescores admissible edit sequences; offline repair preserves original candidate scores as provenance, not as probabilities of the repaired structures.

## Reproducibility and terms

Weights are hosted in GitHub Releases and prediction result files accompany the ChemRxiv supplementary data; processed training data and NPZ feature files are maintained separately. Reproduction uses the original FlowER data split, the Synart preprocessing settings, the model configuration and the recorded search/evaluation settings. The source repository provides the corresponding interfaces and examples.

Source code is MIT licensed. Separate terms for weights and result files apply; see their release and supplementary-data notices. [RELEASING.md](RELEASING.md) covers only the GitHub source upload.
