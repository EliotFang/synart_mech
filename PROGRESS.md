# synart_mech implementation status

This page describes the code in version 0.4.0. The [model card](MODEL_CARD.md) describes the separate epoch-11 weight and available evaluation results; these are not the public config defaults. [VALIDATION.md](VALIDATION.md) lists environment checks and clearly separates historical tests from current acceptance.

## Available workflow

| Stage | Entry points | Current behavior |
|---|---|---|
| Input preparation | `prepare`, `prepare-source` | Mapped reactions or source SMILES to existing NPZ/JSONL; CPU workers, per-state cache, resume journal and explicit failures |
| Quality checks | `audit`, `quality` | Shape, mapping, BE, feature masks and available computation provenance; no feature recalculation |
| Training | `train`, `trainer.py`, `batching.py` | True batches, padding/masks, atom buckets, token budget, accumulation, optional DDP; sampled candidates retain gold actions |
| Validation | `evaluate`, `selection.py` | Full canonical teacher-forced diagnostics, distributed nonduplicated shards, full-validation best selection |
| Generation | `predict`, `pipeline.py`, `inference.py` | Source-only prediction from NPZ or prepared SMILES; original checkpoints remain loadable |
| Search | `search.py` | Bounded event beam, route scores, chemical-cycle checks and per-expanded-state feature refresh |
| Electronic checks | `electronic_state.py`, `electronic_repair.py` | Optional external local-charge/valence/H/bond checks and bounded repair/rescoring; default off |
| Existing-output repair | `scripts/repair_step_predictions.py` | Offline candidates and audit; ambiguous alternatives do not become additional ranked slots |
| Common evaluation | `scripts/evaluate_step_common.py` and companion exporters | Stable sample identity, fixed denominator, explicit FlowER frequency ranking and free-generation Top-k |
| Public packaging | `check_public.py`, `export_public.py` | Allowlisted source/docs export; separate weight/results bundle, no Git history |

Only source ESP/steric/orbital enter the encoder. Target physics and BE do not. The three destinations exchange information with the other modalities; sharing of attention weights depends on preset. Electronic checks neither change the neural architecture nor retrain it. The checkpoint schema remains `synart_mech_tri_physics_batch_v2` and the NPZ/JSONL schema is unchanged.

The public starter config remains small / CPU / one epoch; the GPU template is scaled / FP32. Resource counts, paths and experiment length are user settings. Existing runs must use their own snapshot and data rather than a fresh template. The prepared inference weight has no optimizer/progress state; it cannot replace a resumable `last.pt`.

## Boundaries

- Source/target atom mapping must be supplied for reaction preparation; the program does not solve atom mapping or create independent mechanism splits.
- Preparation is a single-node, single-writer journal; no concurrent multi-node writing into one output directory.
- Decoder prefixes are batched by depth, not all flattened into one forward. Full candidates and atom attention still have quadratic costs; token budgets are not hard VRAM limits.
- Training resume, including weights-only initialization, enforces the original world size and matching architecture. Inference can use a single device.
- Beam has no search-progress checkpoint. An interrupted search restarts but may reuse valid physics cache entries; final `on_expand` candidates need not have computed features.
- The released model has no trained feasibility/STOP supervision. There is no learned route critic, MCTS, barrier or yield prediction.
- Complete stereo generation, general radicals, transition metals and excited-state mechanisms are not established. Independent fragment conformers and compact orbitals do not provide collision geometries or NBO energies.
- Electronic repair is bounded and rule-based; it does not solve protonation equilibrium or identify a quantum ground state. Repair gains on the development collection require independent confirmation.

## Release state

The local asset staging directory contains a sanitized inference weight, summaries, predictions and manual labels. The model card distinguishes common strict scoring, legacy ordering, offline repair and manual acceptance. Source export now includes the electronic architecture documentation as well as the neural diagram.

GitHub is reserved for necessary source, configuration templates, tests and documentation. Weights and results are hosted separately, with the platform to be chosen later. The data originate from the original FlowER train/validation/test files and were processed by Synart on a supercomputer. The processed dataset remains external to the repository. See the source-only upload list in [RELEASING.md](RELEASING.md).
