# Attribution

This project uses the bond-electron (BE) representation convention and the
general problem framing of elementary reaction-mechanism generation informed by
FongMunHong/FlowER (MIT, copyright 2025 FongMunHong). The upstream license is
preserved in `FlowER-LICENSE`.

This is an independent implementation. It predicts sparse bond/electron edits
and a COMMIT action, with BE as an external ledger. No FlowER code, weights, or
training objective is included here.

Reference: Joung et al., Electron flow matching for generative reaction mechanism
prediction, Nature 645, 115–123 (2025), https://doi.org/10.1038/s41586-025-09426-9.
Code: https://github.com/FongMunHong/FlowER

`chemistry.py`, `features.py`, `molden.py` and `sterics.py` are reused from
the author's existing Synart preprocessing project; see `PROVENANCE.md` for
the exact snapshot hashes. `resource_control.py` is not shipped in this package. xTB, RDKit, NumPy and PyTorch retain their
respective upstream licenses; no executable or model weights from those projects
are included in this package.
