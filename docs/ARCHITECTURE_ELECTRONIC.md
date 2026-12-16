# Current Synart architecture (electronic validation release)

![architecture](architecture_electronic_current.png)

The diagram is a conceptual overview. Electronic checks are **optional and off by default**. STOP requires explicit supervision (absent in the released weight). Isotope checks apply where isotope data are supplied; online BE-state generation does not yet propagate all isotope information. Offline scores are retained for provenance, whereas online repairs are rescored.

## Main inference path

1. Source SMILES/NPZ and conditions are prepared.
2. The physics backend generates ESP, steric and orbital features with RDKit/xTB; features are cached by state and settings.
3. Three modality encoders exchange information through six directed cross-attention channels and produce reaction-center logits.
4. The event policy proposes centers and decodes bond/electron edits; COMMIT ends an event and STOP ends a route.
5. `apply_event` enforces integer/symmetric/nonnegative BE, total BE electron conservation, and source/candidate inventory.
6. `validate_state` checks atomic, neighborhood, fragment and whole-system consistency.
7. In `repair` mode, invalid complete events can produce bounded H/bond/charge variants. Online search can rescore several admissible alternatives under its budgets. The offline script replaces only unique repairs; its diagnostic alternatives never become extra Top-5 slots.
8. A repaired event is rescored by the original policy grammar (teacher forcing); it does not inherit the parent probability.
9. `step_search` and `beam_search` rank candidates/routes; expanded states receive fresh xTB features.
10. `predict` contains candidates/routes and diagnostics. The batch exporter separates ranked predictions from the compressed diagnostics sidecar and run JSON. See [output details](../ELECTRONIC_VALIDATION.md).

## New/changed files

- `synart_mech/electronic_state.py` — derived electronic-state ledger and `validate_state`.
- `synart_mech/electronic_repair.py` — bounded repair variants and alternatives.
- `synart_mech/inference.py` — validation at event execution, repair/rescore, diagnostics, snapshots, source-encoding cache, chemical cycle key.
- `synart_mech/search.py` — feature-unavailable routes retained as incomplete; budgets/partial routes.
- `synart_mech/cli.py` — `--electronic-config` and related options.
- `scripts/generate_synart_step_predictions.py` — electronic config and richer output.
- `scripts/repair_step_predictions.py` — offline JSONL repair/report/audit.
- `configs/electronic_repair.json` — `off|audit|enforce|repair`, budgets and templates.
- `ELECTRONIC_VALIDATION.md`, `VALIDATION.md`, README files — behavior and limits.
- New tests: electronic state, inference, export, offline repair, beam/search behavior.

## Scope

The model weights and checkpoint format are unchanged; the electronic checks are outside the encoder. The release targets closed-shell main-group symbolic bookkeeping. It does not add O2 triplet spin, transition-metal coordination, radical networks, barriers or experimental feasibility. Hypervalent states may be warnings rather than hard errors. Repair is bounded; exhausting a budget is not a chemical conclusion.


The neural core and training are described in [ARCHITECTURE.md](../ARCHITECTURE.md). Weight provenance and results are in [MODEL_CARD.md](../MODEL_CARD.md).
