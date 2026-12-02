# synart_mech：Slurm 多 GPU 训练、验证与恢复

本指南使用通用路径和显式资源参数，不包含任何使用者的账号、集群、GPU 型号、训练进度或运行目录。所有命令由操作者在自己的环境执行；示例不是已验证的硬件配置。默认公开 JSON 仅用于开始新实验，已有训练必须使用其实际运行快照。

## 1. 上传什么

上传白名单导出的源代码、测试、配置模板、文档及必要归属文件；数据、checkpoint 和个人配置单独传到自己的存储位置。不要上传虚拟环境、缓存、私人报告或整份工作目录。跨系统重新建立环境，不直接搬运 Windows DLL 或现有 Linux 环境目录。

进入项目根目录，复制模板并编辑：

```bash
cp configs/train_full_multi_gpu.json configs/train.local.json
```

通用 GPU 模板是新实验示例，不包含个人运行状态。CPU 入门模板为 `configs/train.json`。`*.local.json` 属于私人配置，不应进入 Git。训练 JSON 的相对路径以配置文件所在目录为基准；JSON 不展开 `$HOME` 或 `${VAR}`；为避免入口差异，也不要使用 `~`。

| 需要填写 | 位置 |
|---|---|
| train / validation manifest、输出目录、原子数索引 | JSON：`train_manifest`、`validation_manifest`、`output_dir`、`size_index_path` |
| 设备、精度、模型、每 rank batch、累积 | JSON：`device`、`precision`、`model_preset`、`batch_size`、`accumulation_steps` |
| 总目标 epoch | JSON：`epochs`；resume 时也是总目标，不是新增数量 |
| worker / 线程 / 预取 | JSON：`num_workers`、`cpu_threads`、`prefetch_factor` |
| GPU 数、节点总 CPU、队列、时限、内存 | 提交工具：`--gpus`、`--cpus`、`--partition`、`--time`、`--memory` |
| 账号、QoS | 提交工具可选：`--account`、`--qos`；真实值留在私人命令中 |
| scratch / resume / validate / test | 提交工具：`--mode` |
| checkpoint | 非 scratch 模式的 `--checkpoint` |
| 测试集、验证覆盖路径 | 提交工具：`--manifest`；test 必填，validate 可覆盖配置中的验证路径 |
| 报告路径 | validate / test 的 `--report` |
| Python、CUDA module | `--python-bin`、`--cuda-module` 或环境设置 |

每 GPU 一个 rank，`num_workers`、`cpu_threads` 是每 rank 设置；`--cpus` 是节点总 CPU 配额，应为所有 rank 的加载和计算留余量。线程数不是内存上限；数据大小、padding 与完整候选也会影响显存和内存。

## 2. 选择已有 Python/CUDA 环境

`gpu_env.sh` 仅检查和选择已有环境，不安装或下载依赖。可在当前 Shell 设置自己的 `PYTHON_BIN`、`CUDA_MODULE`、`CUDA_HOME`；不使用 module 时不填写 CUDA module。也可将环境参数显式传给提交工具。

```bash
# 这些变量应由操作者设置为当前系统已有安装的位置/名称。
: "${PYTHON_BIN:?请设置已有 Python 可执行文件路径}"
source ./gpu_env.sh
"$PY" run.py --help
```

提交前确认所选 Python 已安装本项目和所需 PyTorch/NumPy/RDKit，且 CUDA 发行包与驱动兼容。已有 NPZ 训练不调用 xTB；没有必要为了训练重新计算物理特征。

恢复已有实验时沿用先前成功运行的 Python、PyTorch、CUDA module 和其他集群初始化步骤；不需要因为替换本项目源码而重建或升级该环境。`--python-bin` 优先，其次继承 `PYTHON_BIN`，两者都没有时使用执行提交脚本的 Python（`sys.executable`）；该路径必须在计算节点也存在。`--cuda-module` 优先，其次继承 `CUDA_MODULE`；显式 `--cuda-module ""` 关闭自动 module load。额外依赖的 module/激活步骤仍须由使用者保留。`--dry-run` 输出可用于核对实际传递的环境，报告只留私人目录。

移除私人默认值后，脚本不会猜测旧集群 CUDA 安装目录。如果原环境需要 CUDA/CUPTI 动态库，且没有 `nvcc` 可发现该目录，应由操作者将 `CUDA_HOME`（或 `CUDA_PATH`）设置为原来成功运行时使用的 CUDA 根目录，保留原 `LD_LIBRARY_PATH`，再 `source ./gpu_env.sh`。它会从该根目录补充 `extras/CUPTI/lib64` 和 `lib64`；不下载或安装任何库。只指定 Python 路径不等于完整恢复 CUDA 环境。

若 module 已在提交 Shell 加载，但批处理 Shell 没有 `module` 命令，可显式传 `--cuda-module ""`，沿用 `--export=ALL` 传递的已加载环境；否则需按集群文档初始化 module。不要猜测通用 module 初始化路径。

这些 Bash/Slurm 脚本是 Linux 集群入口。Windows 可使用本机 Python 的 CPU/单 GPU 路径，但不能运行本项目的原生 Windows CUDA 多 GPU DDP；也不能把 Windows 虚拟环境上传覆盖集群环境。

## 3. 提交入口与资源

`scripts/submit_slurm.py` 使用结构化参数生成 `sbatch` 命令；`--dry-run` 不提交作业，但仍检查配置、manifest 和 checkpoint 是否可访问，因此应在文件上传后的登录节点执行。移除 `--dry-run` 后才提交。没有个人资源默认值，必须显式提供 GPU、CPU、partition 和 time。单节点只申请一个 Slurm task，再由 torchrun 启动对应数量的 rank，避免重复启动多份训练。

先设置适合自己的变量；下列检查不会给它们赋予隐含值：

```bash
: "${GPU_COUNT:?设置本次 GPU 数量}"
: "${CPU_COUNT:?设置本节点总 CPU 数}"
: "${PARTITION:?设置实际分区}"
: "${WALLTIME:?设置 Slurm 时限，如 HH:MM:SS 或 D-HH:MM:SS}"
```

需要的内存、账号或 QoS 可添加 `--memory "$MEMORY"`、`--account "$ACCOUNT"`、`--qos "$QOS"`，只在变量确实设置且集群要求时添加。`SBATCH` 文件不会展开 Shell 变量；不要仅改变 torchrun 进程数而忘记申请对应 GPU 配额。

## 4. 从头训练

在 `configs/train.local.json` 中选择新输出目录并填写数据路径、模型和总 epoch。先检查提交命令：

```bash
python scripts/submit_slurm.py --mode scratch \
  --config configs/train.local.json \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

核对后移除 `--dry-run` 再执行。scratch 不传 checkpoint。训练数据不做记录降采样；若需要有界 smoke，应另建私人配置并明确设置 `max_records` / `max_steps`，不要把 smoke 指标当全量训练指标。

配置了 validation 时，每个完整 epoch 保存 `last.pt` 后由所有 rank 验证。完整验证使用 `validation_limit: null`、完整 canonical 候选；采样训练候选准确率不能替代它。

## 5. 恢复前：停止写入、冻结 checkpoint、建立完整 validation 基线

先确认旧作业已经结束或安全保存，不要对正在训练的代码/数据/checkpoint 原地覆盖。查看 Slurm 状态、ExitCode、`result.json` 和日志，而不是仅判断 `last.pt` 是否存在。

用自己的目录和已完成进度设置变量：

```bash
: "${RUN_DIR:?设置实际运行目录}"
: "${COMPLETED_EPOCH:?设置 checkpoint 已完成的 epoch}"
: "${TRAIN_WORLD_SIZE:?设置原 checkpoint 的 world size}"
python scripts/freeze_epoch.py \
  --checkpoint "$RUN_DIR/last.pt" \
  --output "$RUN_DIR/frozen.pt" \
  --epoch "$COMPLETED_EPOCH" --world-size "$TRAIN_WORLD_SIZE"
```

工具要求匹配的 schema、完整 epoch 边界和 world size。若目标文件已存在但内容不同会拒绝覆盖；不要改写 checkpoint 字段绕过检查。途中 checkpoint 仍可用于普通恢复，但不能伪装成已完成 epoch 的 best 基线。

先用该实验实际配置和同一个完整 validation 建立 best：

```bash
python scripts/submit_slurm.py --mode validate \
  --config "$RUN_DIR/config.snapshot.json" \
  --checkpoint "$RUN_DIR/frozen.pt" \
  --report "$RUN_DIR/baseline_full_validation.json" --select-best \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

若需覆盖 validation 路径，加 `--manifest`，但该路径必须与后续 resume 使用的验证集一致。检查命令后移除 `--dry-run` 提交，完成后核对报告：

- `full_dataset=true`、`evaluated_records=dataset_records`、`candidate_mode="full"`。
- 报告的 epoch / optimizer step 与冻结 checkpoint 一致。
- `best.pt` 与 `best.json` 同时存在，包含相同验证集哈希及评估口径。

分片使用不重复的样本索引，空分片 rank 也参与同步；只有 rank 0 写输出。完整评估固定使用 FP32，恢复模型模式与 RNG。best 按 **center recall → teacher-forced token accuracy → 较小 mean loss** 字典序选择；不能与旧子集或不同口径指标混比。

## 6. 从真实快照派生 resume 配置

**新公开模板不是已有 run 的恢复配置。** 从其 `config.snapshot.json` 派生，不凭记忆重新填写 batch、模型或精度：

```bash
: "${TOTAL_EPOCHS:?设置更高的总目标 epoch}"
python scripts/prepare_resume_config.py \
  --source "$RUN_DIR/config.snapshot.json" \
  --output configs/resume.local.json --epochs "$TOTAL_EPOCHS"
```

该工具仅修改总目标 epoch、全量 validation、评估 batch 和 `require_best_on_resume`；输出已存在会拒绝覆盖。快照若含相对路径，输出必须放在同一目录，例如 `"$RUN_DIR/resume.local.json"`，并在后续提交中使用该位置。不要在 JSON 中写字面 `$RUN_DIR`。

resume 的 GPU 数必须等于 checkpoint 的 world size；模型、数据、batch、累积、seed、候选策略、损失及精度等也必须符合恢复检查。更换 GPU 型号不等于支持改变卡数；weights-only 目前也要求 world size 一致。

### 只读续训预检（不启动训练）

使用已停止写入的 checkpoint 和刚派生的真实续训配置。`RESUME_CONFIG` 填上一步实际输出位置，`TRAIN_WORLD_SIZE` 填原 checkpoint 的卡数。原训练 manifest 应保持逐字节不变，包括换行；不要上传新的公开模板覆盖实际运行快照。

```bash
: "${RESUME_CONFIG:?设置实际派生的续训配置路径}"
: "${TRAIN_WORLD_SIZE:?设置原 checkpoint 的 world size}"
: "${COMPLETED_EPOCH:?设置 checkpoint 已完成的 epoch}"
source ./gpu_env.sh
"$PY" scripts/preflight_resume.py \
  --checkpoint "$RUN_DIR/last.pt" --config "$RESUME_CONFIG" \
  --world-size "$TRAIN_WORLD_SIZE" --expect-epoch "$COMPLETED_EPOCH" \
  --stage resume --output "$RUN_DIR/preflight_resume.local.json"
```

只读检查 schema、模型严格加载、AdamW 状态、进度、rank RNG、锁定训练设置、manifest 身份及 best 元数据；不建立 DDP、默认不查询 GPU、不分配 CUDA 张量、不前向/反向、不重算特征、不修改 checkpoint 或运行日志。它会读取 manifest 文本和 CPU checkpoint，因此需要相应 CPU 内存和文件读取时间；不逐个解压所有 NPZ。

若完整 validation 的 best 基线尚未建立，可先用 `--stage baseline` 检查恢复主体，再按第 5 节建立 best，最后以 `--stage resume` 重新检查。baseline 通过不等于已满足 resume 的 best 门槛。CPU 预检通常可在登录节点执行，但必须遵守本地队列对内存/计算的限制；需要探测 CUDA 时仅在获分配 GPU 的计算节点追加 `--probe-cuda`。该选项检查 CUDA 可见性、设备数量和所需精度支持，仍不执行模型计算。预检成功仍不证明 NCCL 通信、CUDA 算子、全部 NPZ 和显存已实测通过。

退出码为零表示所执行的检查通过；非零时保留报告逐项处理，不要通过改 checkpoint 字段绕过检查。报告包含私人路径和运行配置，应留在被忽略的运行目录。`--output` 要求新文件，重复预检请换一个报告文件名，或省略 `--output` 仅查看终端输出。以下提交命令中的配置路径也应改成 `"$RESUME_CONFIG"`。


```bash
python scripts/submit_slurm.py --mode resume \
  --config configs/resume.local.json --checkpoint "$RUN_DIR/last.pt" \
  --gpus "$TRAIN_WORLD_SIZE" --cpus "$CPU_COUNT" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

检查后去掉 `--dry-run`。从 `last.pt` 恢复最新训练进度，不从更早的 best 倒退。每个完整 epoch 的验证日志包含 epoch/optimizer_step；只有更优的完整 validation 才更新 best，先前 baseline 可以一直保留。若训练因时限中断，仍以持久化进度为准。

## 7. 最后再运行独立 test

先确认 `result.json` 达到了所配置的总目标 epoch，检查 best 元数据。不要仅凭 Slurm 作业退出就自动认为完成全部训练，也不要让 test 参与选模型。

```bash
python scripts/submit_slurm.py --mode test \
  --config configs/resume.local.json --checkpoint "$RUN_DIR/best.pt" \
  --manifest data/test/training_clean.jsonl --report "$RUN_DIR/test_full.json" \
  --gpus "$GPU_COUNT" --cpus "$CPU_COUNT" \
  --partition "$PARTITION" --time "$WALLTIME" \
  --python-bin "$PYTHON_BIN" --dry-run
```

这里的 test 路径仅为示例，应指向独立、已审计的测试集。test 不接受 best 选择。若单独重新验证最终 best，使用 `--mode validate` 并省略 `--select-best`。

## 8. 检查完成与保留文件

```bash
squeue -u "$USER"
sacct -j "$JOB_ID" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
cat "$RUN_DIR/result.json"
cat "$RUN_DIR/best.json"
cat "$RUN_DIR/test_full.json"
```

`JOB_ID` 由实际提交返回。结合调度器状态、退出码、日志、记录数和总 epoch 判断完成。

继续训练需要：`last.pt`、实际 config snapshot / resume 配置、原 manifest 与其引用 NPZ、原子数索引及日志。科研复现还应保存冻结 checkpoint、`best.pt` / `best.json`、完整 validation/test 报告、依赖版本和源码版本。它们可能含真实路径、数据身份和硬件信息，默认属于私人运行产物，不进入公开导出包。

## 9. 验证边界

提交模板和代码并不保证特定硬件吞吐、显存或线性加速。完整候选对大分子可能明显慢于训练，应独立测量 `evaluation_batch_size`，不要通过切换采样候选来伪装完整指标。通信故障或硬杀进程仍受 timeout 限制。

换模型/schema、改训练数据、换 world size、改变验证 split/签名或损坏 best 元数据时应保留报错并排查；不要删除字段绕过保护。测试命令见 [VALIDATION.md](VALIDATION.md)。