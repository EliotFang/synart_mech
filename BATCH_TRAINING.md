# Synart_mech batch 训练补充说明

> 公开模板仅为新实验示例；已有实验必须使用实际运行快照。Slurm 配置与恢复流程见 [README_HPC_MULTI_GPU.md](README_HPC_MULTI_GPU.md)。

本文件配合主 README 使用。公开仓库不包含私人验收结果；下面的命令用于在目标环境重新验证。测试用人工生成的微型数值特征，不能证明化学预测能力。这里不修改或重新计算已有 ESP、位阻和轨道文件。

## 1. Batch 的含义

`batch_size` 是每个进程一次神经网络前向中的真实批容量；不同原子数、不同物理 token 长度通过 padding 和 mask 对齐。`accumulation_steps` 是多次 batch 后才更新一次参数。DDP 的常规有效 batch 约等于 `batch_size × accumulation_steps × world_size`；token budget、最后不足一批和分布式补齐会使实际有效样本数变化，应以日志的真实样本计数为准。DDP 的补齐记录使用 `sample_weight=0`，不能重复计入统计。

单个反应的 policy loss 先按有效 prefix 求平均，center loss 先按有效原子求平均；各项按配置加权之后，再按每条记录的 `sample_weight` 求 batch 均值。这样长反应和大分子不会仅因 padding 或 token 多就获得额外权重。

模型编码器只接收 source 的物理特征、身份/几何 mask 和可用条件。BE 保留在账本/候选约束层；target 作为监督标签，不作为 encoder 输入。测试中的“隔离”仅要求输入编码不读取答案，不要求修改 target 后监督损失仍然不变。

## 2. 配置示例

在复制的训练 JSON 中调整以下字段；路径仍相对于该配置文件。预设定义在 `synart_mech/model_presets.json`：

| model_preset | 唯一参数量的解析估计 | 权重共享 |
| --- | ---: | --- |
| small | 3,174,917（约 3.175 M） | 各模态分支独立 |
| scaled | 14,153,733（约 14.154 M） | 同深度的模态 token/atom block、融合目标端、event 内 FFN 共享 |
| flower_scale | 23,106,309（约 23.106 M） | token 分支独立；同深度 atom block、融合目标端、event 内 FFN 共享 |

这些是代码结构解析得到的唯一参数估计，不是本次运行模型或 benchmark 的实测；修改显式字段会改变参数量。`flower_scale` 仅表示近似参数规模，不表示复制其网络架构。共享权重不会把三个模态的输入、池化结果或隐藏状态合并成一个模态；不同模态仍有自己的特征和状态。

可在目标环境运行以下只输出参数信息的命令：

```bash
python run.py parameters --preset scaled
python run.py parameters --preset flower_scale
```

配置解析先读取 `model_preset`，再应用显式 `model` 字段覆盖。因此想直接采用 scaled 时，不要保留旧配置里 `d_model=96` 等覆盖值；可以设置 `"model_preset": "scaled", "model": {}`，或仅写确实需要的覆盖项。checkpoint 保存解析后的结构，后续编辑 preset JSON 不会自动改变已保存模型。

```json
{
  "batch_size": 4,
  "accumulation_steps": 4,
  "max_atoms": 256,
  "batch_token_budget": 0,
  "bucket_boundaries": [64, 128, 256],
  "num_workers": 2,
  "multiprocessing_context": "spawn",
  "pin_memory": true,
  "prefetch_factor": 2,
  "persistent_workers": true,
  "candidate_mode": "sampled",
  "center_top_k": 32,
  "hard_negatives": 32,
  "random_negatives": 16,
  "max_candidates": 256,
  "compile_encoder": false,
  "activation_checkpointing": false
}
```

`batch_token_budget=0` 表示不用预算上限；启用时约束 padded atom tokens，即批内记录数乘批内最大原子数。它不含模态 token 长度或二次方 pair/attention 张量，不是显存 MB 限额；单个超预算分子仍完整组成一批，不会截断。超过 `max_atoms` 的记录应明确报错，不能静默丢掉。先使用小 batch，再根据自己测出的显存和吞吐调大。`num_workers=0` 时不使用 worker 预取/持久化；旧 `data_workers` 是兼容别名，建议只保留一个字段。默认 `multiprocessing_context="spawn"`；跨平台启动都应保留脚本的 `if __name__ == "__main__"` 保护。当前每个 epoch 重建 DataLoader，所以 `persistent_workers=true` 仅在当前 epoch 的 loader 生命周期内有效，不保证跨 epoch 省去 worker 启动。

`candidate_mode=full` 用于完整候选基准和等价性验证；训练默认的 `sampled` 限制候选数量，训练时会保留 gold action。采样候选集合上的 token accuracy 不能当作完整候选准确率，更不能当作自由生成准确率。hard/random negatives 是训练构造的候选，不能标为实验失败。

`compile_encoder` 和 `activation_checkpointing` 默认可先关闭。前者首次编译开销可能明显影响 10 条测量；后者在反向阶段重算注意力 block 的激活，以额外计算换显存，不会增加或复制可训练参数。权重共享与 activation checkpointing 是两个独立机制；当前实现采用 non-reentrant checkpoint 以支持共享 block。收益和额外耗时需要在同一数据/配置下自行测量。


训练默认在本次 `output_dir` 写入 `atom_counts.npz`，供按原子数分桶和恢复时复用；可用 `size_index_path` 指定单独的索引位置。初次构建只读取必要的 NPZ 头/形状元数据，不做 ESP、位阻或轨道计算；海量小文件或网络盘上，这部分启动 I/O 仍可能明显。DDP 由 rank 0 建立索引后供其他进程读取。

此索引不会为每个超大 NPZ 做完整内容 hash。复用缓存时必须把对应的源 NPZ 数据集视为不可变（immutable）：不要在同一路径悄悄替换文件后继续使用旧索引。更换/修改源 NPZ 后，为新数据版本使用新的索引位置，或移除旧 `atom_counts.npz` 让程序重建；这里只指原子数索引，不能误删分子特征 NPZ。
## 3. 运行新增测试

在项目根目录、已安装所需依赖的 Python 环境中执行：

```bash
python -m unittest discover -s tests -p test_batch_learning.py -v
python -m unittest discover -s tests -p test_ddp.py -v
```

第一条覆盖 B=2 与两条 B=1 的 loss/梯度等价、padding 不变、source/BE/target 隔离、一步训练与恢复，以及无 padding 的同形 B2、policy/center 分项 padding 不变、编译失败回退、日志尾归档、sampled 候选的 grammar/gold/cap、full 评估声明、旧 checkpoint 和 world-size 不匹配拒绝。编译回退测试使用小型 mock，不调用真正的编译器。默认第二条会明确跳过 DDP；DDP 需要显式打开下面的开关，测试只启动两进程 CPU Gloo，不使用 GPU。

Linux/macOS：

```bash
SYNART_RUN_DDP_TESTS=1 python -m unittest discover -s tests -p test_ddp.py -v
```

PowerShell：

```powershell
$env:SYNART_RUN_DDP_TESTS = '1'
python -m unittest discover -s tests -p test_ddp.py -v
Remove-Item Env:SYNART_RUN_DDP_TESTS
```

Gloo 或 distributed 不可用会给出明确 skip。测试设置超时并使用独立临时目录。发现数值等价/恢复失败时应保留输出排查，不要简单放宽容差。Windows、Linux、macOS 的命令都使用当前环境 `python`，代码没有写死 Python 安装路径。


需要完整候选的 teacher-forced 诊断时，使用独立验证集，例如：

```bash
python run.py evaluate --checkpoint runs/main/last.pt --manifest data/val/training_clean.jsonl --limit 100 --batch-size 2 --max-atoms 256 --device cpu --output reports/full_candidate_validation.json
```

该命令明确使用完整 canonical 候选；结果仍是 teacher-forced 诊断，不是自由生成准确率。测试脚本会检查这一 scope，不会把 sampled 集合分数冒充完整评测。
## 4. 仅测 10、100 或 1000 条

下面是操作者主动运行的有界测量；先将 `DATASET_RECORDS` 设置为自己的实际训练集记录数。脚本默认最多 10 条、一个 epoch，`--limit` 只接受 10/100/1000，不会默认跑全量。

```bash
python scripts/benchmark_batch.py --config configs/train.local.json --dataset-records "$DATASET_RECORDS" --limit 10 --output reports/batch_10.json
python scripts/benchmark_batch.py --config configs/train.local.json --dataset-records "$DATASET_RECORDS" --limit 100 --output reports/batch_100.json
python scripts/benchmark_batch.py --config configs/train.local.json --dataset-records "$DATASET_RECORDS" --limit 1000 --output reports/batch_1000.json
```

需要 CPU 有界试跑时可显式覆盖：

```bash
python scripts/benchmark_batch.py --config configs/train.local.json --dataset-records "$DATASET_RECORDS" --limit 10 --device cpu --batch-size 2 --num-workers 0 --cpu-threads 2 --output reports/batch_cpu10.json
```

每个命令独立初始化模型，不恢复旧训练。脚本强制一个 epoch、关闭验证和 checkpoint 写入，保留同名 `_run` 目录中的配置快照、metrics 和 result。已存在的报告/运行目录会被拒绝，避免覆盖。脚本只支持单进程估算；不要直接用 `torchrun` 启动它来猜测多 GPU 的扩展效率。

报告包含实际参数量、真实处理样本数、训练计时、端到端计时、吞吐、CUDA 峰值分配显存，以及按必填 `--dataset-records` 外推的时间。`--estimate-epochs` 可指定需要估算的正整数总 epoch 列表，默认仅估算 1 epoch。中断/未完成的试跑保存状态但不输出全量时间估算。

这些不是已测结果。10 条通常偏受启动/编译影响；1000 条也可能覆盖不到复杂天然产物和长机理。建议比较同配置 100/1000 条，再根据全量数据的原子数和事件长度分布判断是否具有代表性。此脚本不计算生成准确率、收率、可行性校准或任何完整科学评测指标。

## 5. DDP 与恢复

完成单进程验证后，可按主 README 的 DDP 配置运行。下面使用操作者显式设置的 GPU 数：

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node "$GPU_COUNT" run.py train --config configs/train.local.json
```

配置中的 device/后端必须与环境相符。GPU 训练通常每 GPU 一个进程；本说明不预先承诺跨机器、特定超算调度器或某个 GPU 数量已经验证。

batch 训练 checkpoint 使用新的 `batch_v2` 架构/进度语义。不要把旧 v0.3 的优化器/row cursor 直接当作新 batch checkpoint 恢复。能否迁移旧权重、哪些配置可以改后继续恢复，以 loader 的明确校验和主 README 为准；不得靠改 schema 字符串绕过检查。

当前 batch_v2 loader 要求 checkpoint 的 world_size 与新进程组一致，weights-only 也不例外；改变 world_size 时需要从头建立新实验，不能把现有 CLI 当作支持该迁移。断点续训使用同一数据和一致的有效批次/采样配置。改变 batch、采样候选、DDP world size 等会改变训练序列或优化轨迹，不能承诺逐位一致；有意做新实验时使用新输出目录，并按明确支持的方式只导入权重。保存 `last.pt`、有效配置和日志，原始相对路径数据需要保持可访问。



精确续训还锁定 `precision`、`gradient_clip` 和 `compile_encoder`，以及 batch/采样和损失相关配置；直接更改后普通 resume 会明确拒绝。有意修改训练方案应建立新实验，不能把它描述成逐位相同的续训。不同硬件/软件栈之间仍不承诺数值逐位一致。

硬中断时，日志可能比最近持久化的 checkpoint 多写了若干步。恢复会先把旧的完整 `metrics.jsonl` / `validation.jsonl` 归档到同目录的 `*.pre_resume_时间戳.jsonl`，再让活动日志仅保留 `optimizer_step <= checkpoint step` 的有效记录，残缺 JSON 行也留在归档中而不继续混写。等于 checkpoint step 的记录会保留；归档不是新的训练数据，不应与活动日志直接拼接计算吞吐。

## 6. 首次索引与运行边界

首次构建原子数索引仍需打开每个source NPZ的一个小头；没有解压/重算ESP等特征，但百万文件的文件系统延迟可能明显。DDP其他rank等待rank0时受ddp_timeout_seconds约束。正式多卡前可由你在单进程预建可复用的索引，再在配置中指定size_index_path；以下仅为可执行说明，本次未运行：

```bash
python -c "from synart_mech.data import ReactionDataset; ReactionDataset('data/train/training.jsonl').atom_counts(cache_path='data/train/atom_counts.npz')"
```

configs/train.local.json中可加入 `"size_index_path": "../data/train/atom_counts.npz"`。索引仅是旁文件，不改变JSONL/分子NPZ schema。已有源NPZ被原地替换时须删除索引重建。若不预建，需按存储系统速度提高DDP超时；不能以训练吞吐估算首次元数据扫描时间。

训练候选只扫描top-K中心行和K内pair，prefix用稀疏delta叠加；完整N²候选仅在full/evaluate路径生成。原子attention和外部BE张量仍有N²空间开销。

compile_encoder的自动回退覆盖encoder编译/前向异常，并恢复该次RNG；CUDA OOM仍明确报错。若编译后反向或DDP运行时发生异常，不尝试在已部分同步的梯度上静默重试，应从checkpoint以关闭compile的新实验（weights-only）处理；此路径没有跨平台实测。推荐先验证默认compile_encoder=false。

对任意数据规模，训练时间近似为记录数 × 总 epoch ÷ 持续吞吐，再加验证、I/O、存盘和停机开销。应通过有代表性的有界 benchmark 测量自己的配置；公开模板不构成硬件容量或工期承诺。

## 7. 主要实现位置

- 核心与preset：synart_mech/model.py、model_presets.json、learning.py、data.py、cli.py、__init__.py；新增batching.py、objectives.py、trainer.py。
- 配置与打包：configs/train.json、configs/train_full_multi_gpu.json、pyproject.toml；configs/train.local.json 由使用者自行创建。
- 新增测试：tests/test_model_presets.py、test_batch_data.py、test_batch_learning.py、test_ddp.py、ddp_worker.py。
- 新增限量脚本：scripts/benchmark_batch.py。
- 文档：README.md、ARCHITECTURE.md、PROGRESS.md、VALIDATION.md；新增BATCH_TRAINING.md。

test_batch_learning还包含CUDA可用时的单GPU一次optimizer更新测试；无CUDA时明确skip。本说明不附带通过数量或吞吐结论；应保留自己的测试输出。inference.py 保留单条 predict 调用与 beam 语义。


## 发布权重与批训练配置的区别

已整理的 epoch-11 权重使用 `v03_large`、23,106,309 个参数；它不是 `small` smoke 模型。完整记录见[模型卡](MODEL_CARD.md)。这里的模板继续用于新实验，不能用模板覆盖原训练 snapshot。

电子态校验及离线修复在推理/输出阶段执行；没有加入训练 loss，不改变 batch_v2 schema，也没有给现有权重补上 STOP 或可行性监督。训练指标与带规则生成的 Top-k 必须分别报告。

单设备推理可加载公开 `weights/best.pt`；该文件已删除 optimizer/progress/RNG，不能 exact resume。训练 `--weights-only` 当前也要求原 world size=4、相同模型配置和新输出目录。完整续训仍需私有 `last.pt` 与原数据。打包说明见[发布指南](RELEASING.md)。
