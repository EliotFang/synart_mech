# Publishing the source code

GitHub contains the code needed to prepare features, train, generate and evaluate reactions, together with configuration examples, tests and usage documentation. **Weights, prediction results, datasets and private run files are outside the GitHub source upload scope.** Inference weights are distributed through [GitHub release 0.5.0](https://github.com/EliotFang/synart_mech/releases/tag/0.5.0); prediction results accompany the ChemRxiv preprint **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation** as supplementary data.

## Source upload contents

| Path | Purpose |
|---|---|
| `synart_mech/`, `run.py` | Model, data interfaces, training, generation, search and electronic-state checks |
| `physics_backend/` | CPU feature utilities, provenance and upstream notices |
| `configs/` | Generic configuration templates; exclude local configs |
| `scripts/` | Preparation, evaluation, Slurm and source-export tools |
| `tests/` | Interface and regression tests |
| `pyproject.toml`, `gpu_env.sh` | Packaging and environment entry points |
| README files, architecture/usage guides and model card | Installation, operation and documented model behavior |
| The two allowlisted architecture images in `docs/` | Neural core and electronic-state workflow |
| `LICENSE`, `.gitignore`, `.gitattributes` | License and repository settings |

Keep personal paths, cluster accounts and run settings in ignored local configs. The distributed templates provide examples; users set their own GPU/CPU counts, epochs, data paths and checkpoint paths. Scientific training settings in the model card describe the reported experiment rather than default submission settings.

## Check and export

From the repository root:

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
python scripts/export_public.py --output ../synart_mech-public.zip
```

The ZIP path must be new, outside the repository, with an existing parent directory. The exporter uses an explicit allowlist and excludes Git history, installed environments and private run directories. The local `release/`, `checkpoints/` and `analysis_1000/` directories remain outside the source export. Additional files placed in `docs/` are not automatically included.

Review the exported source before uploading. `check_public.py` scans public text and tracked filenames; it does not scan old Git history. Preserve the project license and the physics backend's attribution files.

## Short checks

```bash
python -m unittest discover -s tests -p test_public_release.py -v
python -m pytest tests/test_electronic_state.py tests/test_repair_step_predictions.py tests/test_electronic_export.py tests/test_electronic_inference.py -q
```

Use the existing scientific environment for the second command. Neural tests require PyTorch. Detailed platform and training checks are in [VALIDATION.md](VALIDATION.md). Source packaging itself does not require training or feature computation.

The source package version is 0.5.0. Record the source commit and chosen tag when publishing. The [model card](MODEL_CARD.md) documents the trained model and results; it does not add weights or result files to this upload list.
