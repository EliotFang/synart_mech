# 多 GPU 训练（可选）

这一页只讲在单台服务器上用多张 GPU 从头训练。只是使用公开权重做预测时，不需要看这一页；单步预测用 CPU 或一张 GPU 就可以。

先按 [Linux 服务器运行说明](README_HPC.md) 准备好代码、Python 环境和数据。

## 1. 准备配置

复制多 GPU 配置模板，然后按自己的数据和输出目录修改：

```bash
cp configs/train_full_multi_gpu.json configs/train.local.json
```

需要重点确认的字段：

```text
train_manifest       训练 JSONL 文件
validation_manifest  验证 JSONL 文件
output_dir           本次训练的输出目录（必须是新的）
device               cuda
model_preset         模型规模
batch_size           每张 GPU 的 batch
epochs               训练轮数
```

路径按配置文件的相对位置填写。完整字段说明见配置模板本身；环境准备见 [README_HPC.md](README_HPC.md)。

## 2. 检查配置

```bash
export PYTHON_BIN="$(command -v python)"
"$PYTHON_BIN" run.py parameters --config configs/train.local.json
```

## 3. 提交训练

先只打印提交计划，不真正提交：

```bash
"$PYTHON_BIN" scripts/submit_slurm.py \
  --mode scratch \
  --config configs/train.local.json \
  --gpus 2 \
  --cpus 16 \
  --memory 64G \
  --partition your_gpu_partition \
  --time 24:00:00 \
  --python-bin "$PYTHON_BIN" \
  --dry-run
```

确认输出的分区、GPU 数、CPU/内存、数据和输出路径都正确后，去掉最后的 `--dry-run` 再执行一次，就会提交训练作业。

其中的 GPU 数、CPU 数、内存、分区和时限都是示例，按实际资源修改。训练结束后，权重和日志会写在配置中的 `output_dir`。

## 4. 训练完之后

- 单步生成和电子态检查见主 [README.md](README.md)。
- 和 FlowER 做共同评测见 [单步评测](SINGLE_STEP_EVALUATION.md)。
- 模型细节、验证指标和已知限制见 [MODEL_CARD.md](MODEL_CARD.md)。

## 注意

- 训练任务需要能在计算节点上访问数据和 Python 环境。
- 训练数据里的特征文件（`.npz`）路径应保持为相对路径，并保留 JSONL 和 NPZ 的相对目录结构。
- 当前训练入口是单节点多 GPU，不负责跨节点训练。
