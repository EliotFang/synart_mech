# synart_mech

[English](README.md) | **简体中文**

**synart_mech 用来预测一个基元反应步骤。** 给定某个分子状态，它会提出成键、断键和电子变化，再对生成的候选状态排序。它是一个“小步”模型：不预测完整机理、反应产率、过渡态结构，也不直接给出合成路线。

模型输入包括三种预先算好的分子特征：静电势（ESP）、位阻特征和紧凑轨道特征；另外用键/电子（BE）账本记录当前化学状态。BE 账本不直接输入神经网络。需要时，可以额外开启电子态检查和有限修复。

本仓库对应论文 **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation**（ChemRxiv 预印本准备中）。

## 它能做什么

- 从一个分子状态做**单步预测**。
- 查看排序后的候选状态和对应的键/电子编辑。
- 可选开启电子态检查与修复。
- 需要时用多步搜索（beam search）连续生成多个步骤。

当前主要面向支持元素范围内的**闭壳层主族化学**。过渡金属、广泛的自由基化学、光化学和完整立体化学生成还没有覆盖。

## 获取代码和权重

```bash
git clone https://github.com/EliotFang/synart_mech.git
cd synart_mech
```

从 [GitHub release 0.5.0](https://github.com/EliotFang/synart_mech/releases/tag/0.5.0) 下载推理权重 `best.pt`，保存为：

```text
weights/best.pt
```

权重的 SHA-256 和评测结果见 [MODEL_CARD.md](MODEL_CARD.md)。这个权重适合直接推理，不是用于恢复完整训练状态的 checkpoint。

## 安装

需要 Python 3.10 或更高版本。先按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 安装 PyTorch（2.7 及以上，低于 3.0），再安装本项目：

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell

python -m pip install -e ".[chem]"
python run.py --help
```

如果要从 SMILES 直接生成输入，或者为新分子状态计算特征，还需要单独安装 **xTB**，并让它可以在 `PATH` 中找到。

## 快速使用

直接从一个 SMILES 做单步预测：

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

没有 GPU 时把 `--device cuda` 改成 `--device cpu`。如果已经有准备好的特征文件，可以改成：

```bash
python run.py predict \
  --checkpoint weights/best.pt \
  --source data/source.npz \
  --device cpu \
  --steps 1 \
  --beam-width 5 \
  --output outputs/prediction.json
```

输出中包含候选分子状态、建议的编辑、模型分数；能转换时还会给出可读的结构信息。单步预测返回的候选可能多于五个；和 Top-5 口径比较时，取排序最靠前的五个。分数只用于候选排序，不是实验成功概率。

## 可选：电子态检查和修复

如果希望在生成时检查候选，并允许有限电子态修复：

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

这一步不会改变模型权重，只是增加外部检查和修复阶段。具体规则和限制见 [ELECTRONIC_VALIDATION.md](ELECTRONIC_VALIDATION.md)。

## 使用自己的数据

做推理时只需要**反应前的分子状态**，不需要目标产物。

如果要训练或做评测，需要准备带原子映射的基元步骤数据。每个原子（包括氢）都必须有自己的原子映射。比如：

```json
{"reaction_smiles":"[O+:1]([H:2])([H:3])[H:4].[N:5]([H:6])([H:7])[H:8]>>[O:1]([H:2])[H:3].[N+:5]([H:4])([H:6])([H:7])[H:8]","sequence_id":"example_proton_transfer","temperature_kelvin":null}
```

然后生成特征：

```bash
python run.py prepare \
  --input data/raw/train.jsonl \
  --output-dir data/prepared/train \
  --config configs/preprocess.json
```

新的 SMILES 数据需要 xTB；已有的特征文件（`.npz`）不需要。输出目录中会包含 `training.jsonl`、`shards/`、`failures.jsonl` 和预处理报告。第一次可以先加 `--limit 10` 试跑，确认后再去掉限制处理全量数据。

如果只是使用公开权重做推理，不需要准备训练数据。评测和训练入口见下表中的文档。

## 结果和模型信息

- [MODEL_CARD.md](MODEL_CARD.md)：训练设置、验证指标、单步评测结果、局限和权重信息。
- 评测结果文件随 ChemRxiv 预印本 **Physical Descriptors, Electronic-State Checks, and Data Quality in Elementary-Reaction Generation** 的补充材料提供。
- 训练数据和预处理后的特征文件（`.npz`）不在本仓库中。

## 文档

| 主题 | 文档 |
|---|---|
| 模型与已发布结果 | [模型卡](MODEL_CARD.md) |
| 模型结构 | [架构说明](ARCHITECTURE.md)、[当前推理流程图](docs/ARCHITECTURE_ELECTRONIC.md) |
| 单步生成评测 | [共同单步评估](SINGLE_STEP_EVALUATION.md) |
| 电子态检查 | [电子态检查和修复](ELECTRONIC_VALIDATION.md) |
| 从头训练 | [训练环境](README_HPC.md) |
| Slurm 多 GPU 训练 | [多 GPU 训练](README_HPC_MULTI_GPU.md) |

## 许可证

代码采用 [MIT License](LICENSE)。复用的物理计算工具和第三方声明见 [PROVENANCE.md](physics_backend/PROVENANCE.md) 与 [NOTICE.md](physics_backend/upstream_notices/NOTICE.md)。权重和结果文件可能有单独的发布条款，以其发布说明为准。

反应事件的表示和问题设定参考了 [FlowER](https://github.com/FongMunHong/FlowER)。本实现使用离散的图编辑，不是 FlowER 的连续电子流匹配目标。相关论文：Joung et al., *Electron flow matching for generative reaction mechanism prediction*, *Nature* **645**, 115–123 (2025)，[doi:10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9)。
