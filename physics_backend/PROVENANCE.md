[PROVENANCE.md](https://github.com/user-attachments/files/35728066/PROVENANCE.md)
# Existing CPU physics backend snapshot

This directory contains four **unchanged files from the existing Synart
preprocessing project**, snapshotted on 2026-11-26. These are reused chemistry,
geometry and xTB preprocessing utilities. They are not newly written quantum
chemistry, and are not part of the independently rewritten neural architecture.
No old model, training loop, checkpoint or neural layer is copied or imported.
# Existing CPU physics backend snapshot

This directory contains four **unchanged files from the existing Synart
preprocessing project**, snapshotted on 2026-11-26. These are reused chemistry,
geometry and xTB preprocessing utilities. They are not newly written quantum
chemistry, and are not part of the independently rewritten neural architecture.
No old model, training loop, checkpoint or neural layer is copied or imported.

Source: the Synart preprocessing utilities, identified by the file hashes below.
Machine-specific source paths are intentionally omitted.

| File | SHA256 | Main interface |
|---|---|---|
| `features.py` | `F1A08ACD005A8B8334165219BAB4486E3699FB76D5839FA54FA4234DB26815AF` | `FeatureConfig`; `build_state(mapped_smiles, cache_dir, config) -> Path` |
| `chemistry.py` | `8B9B38E18EBF91AD1C63EE843E1C68B93D3332C2DB846C0ABBB70C87963FB6E6` | `parse_mapped_smiles`; `smiles_to_be` for explicit mapped H |
| `molden.py` | `04E0BB14204B2FCB4657D17379C351D2EC98FACCA81A8C45875A4158F253B97D` | `parse_molden`; `compact_orbitals` |
| `sterics.py` | `073700791418D3167E21A3345596563EF30354A442983710962F78CCDEBCB6A2` | `compute_steric_features` |

The empty `__init__.py` is newly supplied for portable packaging. The bridge
loads these modules under a private alias, avoiding clashes with the new
`synart_mech` package. `--backend-root` can select another existing snapshot;
the default resolves this directory relative to the installed project.

Runtime dependencies are Python 3.10+, NumPy, RDKit and the independent xTB
executable. This worker does not require PyTorch, a GPU, SIMG or Schrodinger.
Install the dependencies separately for the target operating system. Choose
xTB using `--xtb`, `XTB_EXECUTABLE`, a feature-config setting or `PATH`.

The calculation is one ETKDGv3 conformer per disconnected fragment, without
additional geometry optimization, followed by geometric sterics and a GFN2-xTB
single-point calculation with native ESP and Molden output. The resulting
compact orbital arrays are not NBO interaction energies, and independent
fragment coordinates are not a reactant collision pose. Experimental reaction
temperature is not substituted for xTB electronic smearing temperature.

The V1 bridge accepts the new ledger's closed-shell element scope and unknown
atom stereochemistry. It rejects nonzero atom-stereo labels until a verified
stereochemical reconstruction backend is provided. It also rejects a different
Kekule assignment after BE-to-SMILES round-trip, even when chemically equivalent.
It never overwrites BE or stereochemistry to make an inconsistent result match.

The FlowER MIT license is preserved verbatim under `upstream_notices/`.
`NOTICE.md` records the BE representation convention and general problem framing
informed by FlowER. The neural implementation is a discrete graph-edit policy;
no FlowER code, weights or training objective is included. `sterics.py` is
reused from the author's prior Synart preprocessing project; the other bridge
files are documented above. RDKit, NumPy and xTB remain external software with
their own licenses.

Source: the Synart preprocessing utilities, identified by the file hashes below.
Machine-specific source paths are intentionally omitted.

| File | SHA256 | Main interface |
|---|---|---|
| `features.py` | `F1A08ACD005A8B8334165219BAB4486E3699FB76D5839FA54FA4234DB26815AF` | `FeatureConfig`; `build_state(mapped_smiles, cache_dir, config) -> Path` |
| `chemistry.py` | `8B9B38E18EBF91AD1C63EE843E1C68B93D3332C2DB846C0ABBB70C87963FB6E6` | `parse_mapped_smiles`; `smiles_to_be` for explicit mapped H |
| `molden.py` | `04E0BB14204B2FCB4657D17379C351D2EC98FACCA81A8C45875A4158F253B97D` | `parse_molden`; `compact_orbitals` |
| `sterics.py` | `073700791418D3167E21A3345596563EF30354A442983710962F78CCDEBCB6A2` | `compute_steric_features` |

The empty `__init__.py` is newly supplied for portable packaging. The bridge
loads these modules under a private alias, avoiding clashes with the new
`synart_mech` package. `--backend-root` can select another existing snapshot;
the default resolves this directory relative to the installed project.

Runtime dependencies are Python 3.10+, NumPy, RDKit and the independent xTB
executable. This worker does not require PyTorch, a GPU, SIMG or Schrodinger.
Install the dependencies separately for the target operating system. Choose
xTB using `--xtb`, `XTB_EXECUTABLE`, a feature-config setting or `PATH`.

The calculation is one ETKDGv3 conformer per disconnected fragment, without
additional geometry optimization, followed by geometric sterics and a GFN2-xTB
single-point calculation with native ESP and Molden output. The resulting
compact orbital arrays are not NBO interaction energies, and independent
fragment coordinates are not a reactant collision pose. Experimental reaction
temperature is not substituted for xTB electronic smearing temperature.

The V1 bridge accepts the new ledger's closed-shell element scope and unknown
atom stereochemistry. It rejects nonzero atom-stereo labels until a verified
stereochemical reconstruction backend is provided. It also rejects a different
Kekule assignment after BE-to-SMILES round-trip, even when chemically equivalent.
It never overwrites BE or stereochemistry to make an inconsistent result match.

The previous preprocessing project's original attribution notice and MIT license
are preserved verbatim under `upstream_notices/`. That archived notice describes
the **previous project**, including references beyond these four utilities; it
does not describe the new neural architecture. Retaining these historical
notices does not mean the new model imports the prior project's neural code.
RDKit, NumPy and xTB remain external software with their own licenses.
