# Slurm 多 GPU：训练、验证、续训和测试

整理好的推理权重与历史训练结果见[模型卡](MODEL_CARD.md)，GitHub 代码上传见[发布指南](RELEASING.md)。公开 `weights/best.pt` 已移除优化器和进度，可单设备推理；本页的 resume、冻结 epoch 和建立训练 best 基线必须使用原始完整 checkpoint。`config.public.json` 只是脱敏记录，不能直接提交。

已有 JSONL 的离线修复、生成后的电荷/键级/H 校验及启用命令，见[电子态检查与修复](ELECTRONIC_VALIDATION.md)。已有权重可继续使用；生成时添加 `--electronic-config configs/electronic_repair.json` 启用，省略则保持原行为。

本页适用于**单节点、一张或多张 GPU**。环境和文件准备见 [README_HPC.md](README_HPC.md)。在 Linux 集群登录节点、项目根目录执行以下提交命令；实际计算由 Slurm 放到计算节点运行。

提交工具只申请一个 Slurm task，再由 torchrun 为每张 GPU 启动一个进程。因此不要另外用 `srun -n GPU数量` 包住这些命令，否则可能重复启动多份作业。

新 SMILES 数据先按 [CPU 预处理与质检流程](README_HPC.md#新数据先用-cpu-预处理和质检)生成清单和 NPZ，再启动 GPU 训练。已有四模态文件可以沿用，模型仍只将 source 的 ESP、位阻和轨道送入编码器，BE 留在外部。新增预处理、质检和搜索接口没有改变网络结构或 checkpoint schema；续训仍用原环境、原清单和原配置快照，并按下文预检。

## 1. 填写自己的资源和环境

先激活实际使用的 Python 环境，再设置下面的示例变量：

```bash
export PYTHON_BIN="$(command -v python)"
GPU_COUNT=2
CPU_COUNT=16
MEMORY=64G
PARTITION=your_gpu_partition
WALLTIME=24:00:00
source ./gpu_env.sh
```

其中 `2` 张 GPU、`16` 个 CPU、`64G` 内存和 24 小时只是命令示例，不是最低要求或个人训练配置。把分区名和数量改成实际申请值。`CPU_COUNT` 是节点总 CPU 数，配置中的 `cpu_threads` 和 `num_workers` 则按每个 GPU 进程计算。

当前工具使用 Slurm 的 `--gres=gpu:数量` 申请 GPU，并要求作业内可见的 GPU 数恰好等于申请值。如果集群使用不同的 GPU 资源申请或隔离方式，应先按管理员说明调整提交脚本。脚本不支持多节点。

如果集群要求账号、QoS 或特定节点类型，后面的命令可分别添加 `--account`、`--qos`、`--constraint`。CUDA module 可通过 `--cuda-module` 指定；已有环境的用法见[环境准备](README_HPC.md#2-选择-python-环境)。

## 2. 理解四种提交模式

| `--mode` | 用途 | 主要输入 |
|---|---|---|
| `scratch` | 从头训练 | 配置文件；输出目录必须新建或为空，不传 checkpoint |
| `resume` | 从已有进度继续训练 | 原运行派生的配置、`last.pt`、原 GPU 进程数 |
| `validate` | 独立全量验证 | checkpoint；验证清单默认取配置，可用 `--manifest` 指定 |
| `test` | 独立全量测试 | checkpoint 和显式 `--manifest`；不能选择 best |

`--dry-run` 只打印提交计划，**不提交**。它仍会检查配置、清单和 checkpoint 是否存在，所以应在文件上传后运行。核对输出后，重新运行同一条命令，去掉末尾的 `--dry-run`，才会调用 `sbatch`。

提交工具还会传递必要的环境变量，不能只复制 dry-run 输出的最后一行 `sbatch` 命令就认为完全等价。最简单的做法是继续使用 `submit_slurm.py`。

## 3. 从头训练

先复制 GPU 模板，填写自己的数据、输出目录、模型、batch 和总 epoch：

```bash
cp configs/train_full_multi_gpu.json configs/train.local.json
```

完整数据训练使用 `max_records: 0`、`max_steps: 0`。每轮全量验证需要设置验证清单，以及：

```json
{
  "validation_limit": null,
  "evaluation_batch_size": 1,
  "save_best": true,
  "require_best_on_resume": false
}
```

这只是需要核对的字段，不能替代完整训练配置。从头训练还没有 best，所以不要求恢复基线。

检查提交计划：

```bash
"$PYTHON_BIN" scripts/submit_slurm.py --mode scratch \
  --config configs/train.local.json \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" --memory "$MEMORY" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

确认分区、Python、GPU/CPU、数据和输出路径正确后，去掉 `--dry-run` 提交。记下返回的 Job ID。日志写在项目根目录，名称类似 `synart_scratch.<JobID>.<节点>.out`。

训练结束一个完整 epoch 后，程序按顺序执行：

```text
保存 last.pt → 所有 GPU 分担全量验证 → 汇总结果 → 必要时更新 best → 进入下一 epoch
```

这是多 GPU 并行验证，**不是训练和验证同时运行**。只有进程 0 写日志与权重。验证固定使用 FP32 和完整编辑候选，可能比训练更慢；可以单独调小 `evaluation_batch_size`，不必因此减小训练 batch。

## 4. 单独做全量 validation，并建立 best

通常新训练会自动产生 best。以下情况需要单独验证：旧版本尚未保存 best、某轮验证中断、需要对指定权重重新评估。

先确认没有作业继续写这个运行目录。`--select-best` 要求 checkpoint 位于完整 epoch 边界；如果只想查看途中 checkpoint 的指标，省略 `--select-best`。然后填写实际运行位置和评估配置：

```bash
RUN_DIR=runs/experiment
EVAL_CONFIG="$RUN_DIR/config.snapshot.json"
CHECKPOINT="$RUN_DIR/last.pt"
```

`EVAL_CONFIG` 中的 `output_dir` 是 best 的保存位置。确认它确实指向这个运行目录，并核对 `validation_manifest`、`max_atoms`、`evaluation_batch_size`、`evaluation_center_top_k`。若需调整验证 batch，复制成同目录的私人评估配置后修改，不要覆盖原快照或改变训练参数。

```bash
"$PYTHON_BIN" scripts/submit_slurm.py --mode validate \
  --config "$EVAL_CONFIG" --checkpoint "$CHECKPOINT" \
  --report "$RUN_DIR/validation_full.json" --select-best \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" --memory "$MEMORY" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

去掉 `--dry-run` 提交。`validate` 脚本会自动使用 `--all --distributed`，不读取训练配置中的验证条数上限。可以用 `--manifest` 覆盖验证清单，但建立的 best 必须与后续续训使用同一份验证集。

完成后检查：

| 报告项 | 应看到什么 |
|---|---|
| `full_dataset` | `true` |
| `evaluated_records`、`dataset_records` | 数值相同 |
| `candidate_mode` | `full` |
| epoch、optimizer step | 与被验证的 checkpoint 对应 |
| `best.pt`、`best.json` | 选优成功后两者同时存在；已有更好的 best 时不更新也是正常结果 |

选优先看中心召回率，再看 teacher-forced 编辑 token 准确率，最后看更低的 loss。不能把这个 token 准确率当成完整产物或完整机理生成正确率。test 不参与选优。

### 可选：固定保存一份已完成 epoch 的权重

如果准备升级代码或建立旧实验的验证基线，可以先复制出不再变化的 checkpoint：

```bash
COMPLETED_EPOCH=2
TRAIN_WORLD_SIZE=2
"$PYTHON_BIN" scripts/freeze_epoch.py \
  --checkpoint "$RUN_DIR/last.pt" --output "$RUN_DIR/frozen.pt" \
  --epoch "$COMPLETED_EPOCH" --world-size "$TRAIN_WORLD_SIZE"
```

两个数字都要填实际 checkpoint 的值。该工具不会停止训练；只有 checkpoint 位于完整 epoch 边界才会成功。它拒绝用不同内容覆盖已有 `frozen.pt`。验证这份固定权重时，将上文的 `CHECKPOINT` 设为 `"$RUN_DIR/frozen.pt"`。

普通途中续训不需要强行冻结成完整 epoch。也不要手工修改 checkpoint 的 epoch 或进程数字段。

## 5. 续训

### A. 选择正确的配置

如果只是因为时限中断、总目标不变，可以继续使用原来的实际训练配置，把下面的 `RUN_DIR` 设为原运行目录，并将 `RESUME_CONFIG` 指向那份配置，然后跳到 B。若要提高总目标轮数，从实际快照派生新配置，例如：

```bash
RUN_DIR=runs/experiment
TOTAL_EPOCHS=4
RESUME_CONFIG="$RUN_DIR/resume.local.json"
"$PYTHON_BIN" scripts/prepare_resume_config.py \
  --source "$RUN_DIR/config.snapshot.json" \
  --output "$RESUME_CONFIG" --epochs "$TOTAL_EPOCHS"
```

`TOTAL_EPOCHS=4` 表示总共训练 4 轮；它必须大于源配置中的总目标，不是只大于当前已完成轮数。输出放在快照同目录，已经存在时工具会拒绝覆盖。

生成工具保留模型、数据、学习率、batch 和累积等训练设置，仅修改：总 epoch、全量验证、验证 batch 为 1、`require_best_on_resume: true`。它不会强制把 `save_best` 改成 `true`；若希望后续自动更新 best，还要确认这一项已开启。

因此，使用这个工具派生配置后，必须先有匹配的 `best.pt` / `best.json`。若没有，先完成第 4 节。若已存在匹配的 best，不需要每次续训都重新冻结和建立基线。

### B. 只读预检

先设置原 checkpoint 的 GPU 进程数，再运行预检：

```bash
TRAIN_WORLD_SIZE=2
"$PYTHON_BIN" scripts/preflight_resume.py \
  --checkpoint "$RUN_DIR/last.pt" --config "$RESUME_CONFIG" \
  --world-size "$TRAIN_WORLD_SIZE" --stage resume \
  --output "$RUN_DIR/preflight_resume.local.json"
```

这里的 `2` 也必须替换为原进程数。预检会读取 CPU checkpoint 和清单，检查模型、优化器、训练进度、随机状态、数据身份及 best 元数据，不启动训练，也不重算特征。它仍需要足够的 CPU 内存；在登录节点执行前遵守集群规定。

- 报告已存在时换一个新文件名，或者省略 `--output` 只看终端；工具不会覆盖已有报告。
- 若要核对“已完成第几轮”，可追加 `--expect-epoch`。该选项同时要求完整 epoch 边界，途中 checkpoint 不要添加。
- 尚未建立 best 时，可先用 `--stage baseline` 检查恢复主体；建立 best 后还需再跑 `--stage resume`。
- `--probe-cuda` 额外检查设备可见性和精度支持，只在已分配 GPU 的计算节点使用。

退出码为 0 表示这些检查通过，不等于已经验证 NCCL 通信、所有 NPZ 或实际显存。非零时按报告处理，不要改 checkpoint 字段绕过。

### C. 提交续训

```bash
"$PYTHON_BIN" scripts/submit_slurm.py --mode resume \
  --config "$RESUME_CONFIG" --checkpoint "$RUN_DIR/last.pt" \
  --gpus "$TRAIN_WORLD_SIZE" --cpus "$CPU_COUNT" --memory "$MEMORY" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

核对后去掉 `--dry-run`。续训用最新 `last.pt`；`best.pt` 可能来自更早的 epoch，用它续训会回退进度。

当前代码要求 GPU 进程数与 checkpoint 相同。模型、训练清单、batch、累积、精度及其他锁定设置也要匹配；`--weights-only` 不支持绕过进程数检查。可以更换物理机器或 GPU 型号，但仍需满足这些条件和环境要求。

**如果上一次是在验证期间中断：** `last.pt` 可能已记录该轮训练完成，但还没有这一轮验证结果。恢复会从下一轮开始，不会自动补做验证。应先独立验证这份 `last.pt` 并完成 best 选择，再提交续训。

## 6. 训练结束后跑独立 test

先检查训练 `result.json` 中 `completed_requested_epochs` 为 `true`，再检查最后一次验证及 best 元数据。测试用选出的 `best.pt`：

```bash
TEST_MANIFEST=data/test/training_clean.jsonl
"$PYTHON_BIN" scripts/submit_slurm.py --mode test \
  --config "$RESUME_CONFIG" --checkpoint "$RUN_DIR/best.pt" \
  --manifest "$TEST_MANIFEST" --report "$RUN_DIR/test_full.json" \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" --memory "$MEMORY" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

`TEST_MANIFEST` 要指向独立测试集。若未经历续训，将 `--config` 换成实际训练快照。去掉 `--dry-run` 提交；test 始终全量执行，不接受 `--select-best`。它评估的仍是 teacher-forced 指标，并不是自由生成 benchmark。

独立验证或测试本身可以使用不同于训练时的评估进程数；**训练续接的进程数仍必须保持不变**。

## 7. 怎样判断完成

提交后用实际 Job ID 检查：

```bash
JOB_ID=123456
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
cat "$RUN_DIR/result.json"
tail -n 1 "$RUN_DIR/validation.jsonl"
cat "$RUN_DIR/best.json"
```

`123456` 只是占位示例。队列里找不到作业不等于成功；结合 `sacct` 的 State/ExitCode、作业日志和输出报告判断。`result.json` 属于训练过程，独立 validation/test 应查看自己的 JSON 报告，且确认文件确实由本次作业更新。

最后保留：`last.pt`、`best.pt`、`best.json`、实际配置、训练/验证日志、独立评估报告、源码和环境版本。续训还依赖原始清单及 NPZ；只有一个 `.pt` 文件不能还原完整实验。

## 8. 用 best.pt 做单步生成和 beam

这一步使用生成接口，不是前面 teacher-forced test 的延长。`predict` 是单进程，申请一张 GPU 即可；不要用多 GPU `torchrun` 包住它。预测加载权重不要求训练时的 GPU 数量，训练 resume 的限制仍然不变。以下命令在已分配的计算节点中运行：

```bash
"$PYTHON_BIN" run.py predict --checkpoint "$RUN_DIR/best.pt" \
  --source data/example/source.npz --device cuda --steps 1 --beam-width 5 \
  --output "$RUN_DIR/candidates.json"
```

没有 source NPZ 时，将 `--source` 换成 `--source-smiles "CCO" --preprocess-config configs/preprocess.local.json`；程序先用 CPU/xTB 准备源特征，再加载模型。多步 beam 的示例为：

```bash
"$PYTHON_BIN" run.py predict --checkpoint "$RUN_DIR/best.pt" \
  --source data/example/source.npz --device cuda --steps 4 --beam-width 5 \
  --builtin-physics --preprocess-config configs/preprocess.local.json \
  --feature-refresh on_expand --max-expansions 100 --feature-timeout 600 \
  --cache-dir .cache/physics --output "$RUN_DIR/routes.json"
```

计算节点需能运行 xTB。这个搜索按状态顺序展开，预处理配置中的 `preprocess_workers` 不会把 beam 并行成同样数量的量化作业；`features.threads` 仍控制每次 xTB 使用的 CPU。GPU 可能等待新状态的 CPU 计算，因此不要按训练吞吐估算搜索用时。`on_expand` 可减少对被剪枝和最后一层候选的计算；实际继续推理的状态必须取得自己的三模态。

输出保存候选结构、编辑和评分，多步还保存终止原因及路径。达到深度或预算只是搜索停止，只有受监督的 STOP 才表示模型认为路径完成。路线分数不是实验成功率。`routes.json` 与特征缓存可以保留复核，但当前**没有 beam 运行进度 checkpoint**；中断后重提会重新搜索，并复用仍有效的物理缓存。更多参数及化学边界见[中文主说明](README.zh-CN.md#生成候选反应)。

## 9. 常见问题

| 现象 | 先检查什么 |
|---|---|
| `Scratch output_dir must be new or empty` | 是否误用了已有运行目录；原子数索引、报告也会使目录非空。已有运行应 resume |
| GPU 数量不匹配 | Slurm 实际分配、可见设备数、`--gpus`；不要手工把其他 GPU 加入可见列表 |
| CPU 配额不足 | `--cpus` 至少覆盖 GPU 数乘 `cpu_threads`，同时考虑所有加载进程 |
| BF16 不支持 | 新训练改用 FP32；已有训练不能随意改精度续训 |
| 缺少 best 或验证设置不匹配 | 对停止写入的完整 epoch checkpoint 建立同一验证集、同一评估设置的 baseline |
| NPZ 路径不存在 | 清单目录与特征目录关系是否原样迁移；不要在 JSON 写未展开的环境变量 |
| 验证显存不足或很慢 | 完整候选开销通常更大；先减小评估 batch，再检查原子数。不要改成采样候选冒充全量指标 |
| 作业结束但轮数未完成 | `result.json`、时限、信号中断、`max_steps` 及日志；从实际已保存进度恢复 |
| 缺少 CUDA 动态库 | 确认 Python、module、CUDA 根目录与此前成功环境一致，见部署指南 |

所有路径、资源和报告都属于本地运行配置。公开仓库保留通用模板即可，不要上传私人账号、数据、checkpoint 或环境目录。


## 单步生成和电子态修复

本页 `validate` / `test` 提交的是 teacher-forced 诊断。自由生成 Top-5 按[共同单步评估](SINGLE_STEP_EVALUATION.md)另行运行，不能拿验证 token 准确率当作产物准确率。

在已经申请的单 GPU 计算节点，可运行：

```bash
python scripts/generate_synart_step_predictions.py --requests data/requests.with_npz.jsonl --checkpoint weights/best.pt --device cuda --beam-width 5 --max-edits 32 --max-atoms 654 --electronic-config configs/electronic_repair.json --source-error-policy record --output outputs/steps_checked.jsonl
```

32/654 是与发布权重训练上限对应的示例，不保证所有分子都能放入任意显存。请求包含真实源 NPZ 和稳定 ID；未开启源特征计算时不会调用 xTB。这个脚本是顺序单步推理，不接受 DDP，不要用训练的 `torchrun` 包装它。多份作业可按互不重叠的请求 ID 分工，保持原始 ID，输出到不同路径后核对合并。

移回结果时保留主 JSONL、`.diagnostics.jsonl.gz` 和 `.jsonl.run.json`；离线修复另保留报告。原始与 repaired 分开评分，电子配置只影响生成后的检查/修复，不改变训练或 teacher-forced validation。
