# Attribution

synart_mech follows the BE convention and conditional electron-flow-matching
formulation in FongMunHong/FlowER (MIT, copyright 2025 FongMunHong).
The upstream license is preserved in FlowER-LICENSE. This is an independent
multimodal implementation, not the authors' official release or pretrained model.

Local reference files reviewed:

- utils/data_utils.py SHA256 8403505F2045D108B9FB123DE986D5CA0E8688503A940291DEEB19EDEB868B4F
- model/flow_matching.py SHA256 F237361E4F36EE5EB8295C9B85DA36631D9B61C2D8D09178F06AA5836951815B
- model/attn_encoder.py SHA256 3ECA064F3AD62135EB459B2926FC980DBFFE6EC7D683567E8B7E6AD90A7B58DD

Reference: Joung et al., Electron flow matching for generative reaction mechanism
prediction, Nature 645, 115–123 (2025), https://doi.org/10.1038/s41586-025-09426-9.
Code: https://github.com/FongMunHong/FlowER

sterics.py and resource_control.py are reused from the user's existing Synart
project. xTB, RDKit, NumPy and PyTorch retain their respective upstream licenses;
no executable or model weights from those projects are included in this package.
