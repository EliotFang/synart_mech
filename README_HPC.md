# 在 Linux 服务器上运行（可选）

如果你只是想用公开权重做预测，读完主 [README.md](README.md) 就够了，不需要这一页。

这一页只介绍一件事：当代码、数据和计算都在 Linux 服务器或 Slurm 集群上时，怎么把数据准备好、如何提交训练。推理仍然是单设备即可，不需要多张 GPU。

## 1. 准备代码和环境

```bash
git clone https://github.com/EliotFang/synart_mech.git
cd synart_mech
```

需要 Python 3.10 或更高版本，以及 PyTorch 2.7（低于 3.0）。按服务器环境创建 Python 环境，先按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 安装适合该环境的 PyTorch，再安装本项目：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[chem]"
export PYTHON_BIN="$(command -v python)"
```

如果集群需要先加载 CUDA 或 Python module，按集群要求加载。模型权重从 [GitHub Releases](https://github.com/EliotFang/synart_mech/releases) 下载，放到 `weights/best.pt`。

## 2. 准备数据（可选）

预测只需要一个反应前的分子状态。训练或评测自己的数据时，需要一个包含基元步骤的 JSONL 文件，以及 xTB 可执行程序。

复制一份预处理配置，按实际路径填写数据位置和 xTB 路径：

```bash
cp configs/preprocess.json configs/preprocess.local.json
```

先在本机或 CPU 节点确认小样本能跑通：

```bash
"$PYTHON_BIN" run.py prepare \
  --input data/raw/train.jsonl \
  --output-dir data/prepared/train \
  --config configs/preprocess.local.json \
  --limit 10
```

确认能正常生成 `training.jsonl` 和 `shards/` 后，再提交完整数据：

```bash
mkdir -p logs
sbatch --partition=your_cpu_partition --cpus-per-task=8 --mem=16G --time=02:00:00 \
  --output=logs/preprocess.%j.out \
  scripts/slurm/preprocess_cpu.sbatch \
  configs/preprocess.local.json data/raw/train.jsonl data/prepared/train
```

上面的分区、CPU、内存和时长只是示例，改成自己的实际值。如果已经有准备好的特征文件（`.npz`），可以跳过这一步。

生成的 `training.jsonl` 可直接用于训练。输入格式见主 README 的 [使用自己的数据](README.zh-CN.md#使用自己的数据)；更完整的质检说明见 [VALIDATION.md](VALIDATION.md)。

## 3. 训练

训练配置、提交命令和多 GPU 启动方法见 [多 GPU 训练](README_HPC_MULTI_GPU.md)。

## 4. 常见问题

- **没有 GPU 能预测吗？** 可以，使用 `--device cpu`。
- **预测需要目标产物吗？** 不需要，只需要反应前状态。
- **已有特征文件（`.npz`）还需要 xTB 吗？** 不需要；只有从新 SMILES 计算特征时才需要。
- **模型能做完整机理吗？** 不能。它只预测一个基元步骤，多步搜索也只是逐步骤展开。

## 相关文档

- [主 README](README.md)：模型介绍、安装和预测
- [模型卡](MODEL_CARD.md)：模型细节、结果和限制
- [电子态验证](ELECTRONIC_VALIDATION.md)：可选检查和修复
- [单步评测](SINGLE_STEP_EVALUATION.md)：如何和 FlowER 比较
