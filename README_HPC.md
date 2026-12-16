# 在超算上部署 synart_mech

整理好的推理权重与历史训练结果见[模型卡](MODEL_CARD.md)，GitHub 代码上传见[发布指南](RELEASING.md)。公开 `weights/best.pt` 已移除优化器和进度，可单设备推理；本页的 resume、冻结 epoch 和建立训练 best 基线必须使用原始完整 checkpoint。`config.public.json` 只是脱敏记录，不能直接提交。

已有 JSONL 的离线修复、生成后的电荷/键级/H 校验及启用命令，见[电子态检查与修复](ELECTRONIC_VALIDATION.md)。已有权重可继续使用；生成时添加 `--electronic-config configs/electronic_repair.json` 启用，省略则保持原行为。

这份指南讲上传哪些文件、怎样选择环境、在哪里改参数。准备完成后，按[多 GPU 操作指南](README_HPC_MULTI_GPU.md)提交作业。所有命令都从项目根目录执行。

训练用 Slurm 提交工具支持**单节点、一张或多张 GPU**。一张 GPU 使用一个进程，多张 GPU 每卡一个进程；不负责跨节点训练。新数据预处理另有单节点 CPU 脚本，见下文，不占 GPU。

## 1. 先准备所需文件

| 文件 | 是否需要 | 放置方法 |
|---|---|---|
| 项目代码 | 始终需要 | 上传或克隆源码，保留下面列出的目录和文件 |
| JSONL 清单和它引用的 NPZ | 训练时需要 | 数据可放共享存储；保持 JSONL 与 NPZ 的相对目录关系 |
| 映射好的原始反应 TXT/JSONL | 需要计算新特征时 | 已有 NPZ 不必再上传原始反应重算 |
| 推理权重 | 仅推理时需要 | 将另行取得的 `best.pt` 放在本机可访问的位置，核对模型卡中的哈希；无需上传整个训练目录 |
| 原运行目录 | 续训时需要 | 保留 `last.pt`、配置快照、已有 `best.pt` / `best.json` 和日志 |

代码目录至少应包含：

```text
run.py                   pyproject.toml
synart_mech/             physics_backend/
configs/                 scripts/
gpu_env.sh               LICENSE
README.md                README.zh-CN.md
README_HPC.md            README_HPC_MULTI_GPU.md
```

建议同时保留 `tests/`、`docs/`、`ARCHITECTURE.md`、`BATCH_TRAINING.md` 和 `VALIDATION.md`，便于检查和查阅。`physics_backend/` 下的来源及许可文件也要保留。

不要把本机虚拟环境上传后直接当作 Linux 环境使用。已有 NPZ 可以直接用于训练，无需在超算上重新计算 ESP、位阻或轨道。已有实验的 JSONL 应原样传输，不要顺手改换行、重新排序或重写路径；续训会检查清单的文件哈希。

`scripts/export_public.py` 导出源码包含中英文 README、模型卡、发布指南、电子态文档和指定架构图；数据、权重和私人配置不在公开包内，应另外上传。

## 2. 选择 Python 环境

已经成功训练过的实验，优先继续使用原来的 Python、PyTorch 和 CUDA 环境。替换本项目源码不要求升级这些依赖。

新环境需要 Python 3.10+、PyTorch 2.7–2.x、NumPy 和 RDKit。按集群说明安装合适的 PyTorch，再在项目根目录安装项目：

```bash
python -m pip install -e ".[chem]"
```

已有数据的训练不需要安装 xTB；新状态物理计算才需要它。详细依赖定义见 [pyproject.toml](pyproject.toml)。

激活环境、加载集群要求的 module 后，记录当前 Python：

```bash
export PYTHON_BIN="$(command -v python)"
source ./gpu_env.sh
"$PYTHON_BIN" run.py --help
"$PYTHON_BIN" -c "import sys, torch, numpy, rdkit; print(sys.executable); print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda)"
```

`gpu_env.sh` 只选择已有环境、补充可发现的动态库路径，不安装软件。`PYTHON_BIN` 必须在计算节点上也可访问。登录节点没有 GPU 并不表示 PyTorch 安装失败。

如果集群要求提交后再加载 CUDA module，可设置 `CUDA_MODULE` 为实际模块名，或提交时加 `--cuda-module`。如果已在当前 Shell 加载、且希望批处理继承环境，可以使用 `--cuda-module ""`，避免再次调用 module。其他必需的 module 或环境初始化仍按集群要求保留。

如果原环境需要额外的 CUDA/CUPTI 库，保留原 `LD_LIBRARY_PATH`，按实际安装设置 `CUDA_HOME` 或 `CUDA_PATH`。不要把其他机器的 CUDA 路径照抄过来。

## 新数据：先用 CPU 预处理和质检

**已经在超算生成过特征的数据，直接跳到质检或训练，不需要重新运行 prepare。** 原始反应格式见[中文主说明](README.zh-CN.md#从新的-smiles-反应式开始)。预处理环境只需 Python、NumPy、RDKit 和 xTB；GPU 训练阶段才需要 PyTorch。

复制 `configs/preprocess.json` 为 `configs/preprocess.local.json`。下面的 Slurm 示例申请 8 个 CPU，所以可设为 8 个 worker × 每个 xTB 1 线程，总预算 8：

```json
"resources": {"preprocess_workers": 8, "cpu_budget": 8}
```

同时确认 `features.threads: 1`，以及 `features.xtb_executable` 在计算节点可用。这是配置片段，保留模板其他字段。数量、内存、分区和时限按自己机器修改，不是硬性要求。激活已有环境、加载所需 module 后，从项目根目录提交：

```bash
export PYTHON_BIN="$(command -v python)"
mkdir -p logs
sbatch --partition=your_cpu_partition --cpus-per-task=8 --mem=16G --time=02:00:00 \
  --output=logs/preprocess.%j.out scripts/slurm/preprocess_cpu.sbatch \
  configs/preprocess.local.json data/raw/train.jsonl data/prepared/train --limit 10
```

该脚本使用一个 Slurm task，在任务内部启动 CPU worker；不需要 `torchrun`。不要改成每个 worker 一个 Slurm task，否则容易重复启动。先检查试跑日志和 `data/prepared/train/preprocess_report.json`，确认成功后，去掉 `--limit 10`、按实际需求延长时限，再提交同一命令。

- 时限到达或节点中断：保留整个输出目录，重提相同输入和配置即可恢复，已有分子缓存继续使用。
- 计算失败：查看 `failures.jsonl`，修好环境或运行限制后加 `--retry-failed`。它不是不可行反应数据。
- 修改输入、物理参数或软件版本：使用新的输出目录，不能混到旧缓存中。
- `complete: true`、`failed_records: 0` 才表示全份输入处理完成；`partial: true` 表示只处理了一部分。
- 一个输出目录只运行一个预处理作业。SQLite journal 和特征锁需要文件系统正确支持锁；不确定时使用集群推荐的作业存储。未提供跨节点共享 journal 写入模式。

对成功输出或原有 NPZ 执行只读质检，不计算新特征；较大的全量质检同样放在 CPU 计算节点，避免占满登录节点 I/O：

```bash
python run.py quality --manifest data/prepared/train/training.jsonl --limit 100 --output runs/quality_sample.json
python run.py quality --manifest data/prepared/train/training.jsonl --require-metadata --check-rdkit --output runs/quality_full.json
```

旧文件缺计算元数据时，可先不加 `--require-metadata`，报告会写明来源未核验；若还缺几何掩码或局部坐标，则需要单独审查，不能靠关闭来源检查通过。每次报告写到新文件。处理失败和质检拒绝都要审阅，不默认静默丢掉。新数据训练用 `training.jsonl`；只有主动生成并确认过的 clean manifest 才改用它。**已有 checkpoint 的训练清单保持原样**。

迁移到 GPU 节点时带上清单、全部被引用的 `shards/` NPZ 和相邻 JSON；若还要续跑预处理，再带上 `preprocess.sqlite`、`preprocess_identity.json` 及报告。无需保留成功任务的原始波函数，默认已清理；失败 raw 文件仅用于排错。先看小样本磁盘占用再外推，并预留缓存和报告空间，不预设每个数据集都需要数 TB。

## 3. 新训练复制模板；续训使用原快照

新训练：

```bash
cp configs/train_full_multi_gpu.json configs/train.local.json
```

然后编辑 `configs/train.local.json`。下面是需要核对的主要项目，**不是一份完整配置**：

| 字段 | 如何填写 |
|---|---|
| `train_manifest` | 训练 JSONL，例如 `../data/train/training.jsonl` |
| `validation_manifest` | 独立验证 JSONL，例如 `../data/val/training_clean.jsonl` |
| `output_dir` | 本次运行目录，例如 `../runs/experiment`；从头训练必须是新目录或空目录 |
| `size_index_path` | 原子数索引；建议指向本次运行目录，或留空由程序选择 |
| `device` | GPU 作业必须填 `cuda` |
| `precision` | `fp32` 或 `bf16`；不支持 BF16 的 GPU 使用 `fp32`，当前没有 FP16 选项 |
| `model_preset` | `small`、`scaled`、`v03_large`；`flower_scale` 与 `v03_large` 设置相同 |
| `batch_size` | 每张 GPU 每次前向的记录数上限 |
| `batch_token_budget` | 限制每个 batch 的“最大原子数 × 记录数”，不是显存字节数 |
| `accumulation_steps` | 累积几次前向/反向后更新一次参数 |
| `cpu_threads`、`num_workers` | 每个 GPU 进程的 CPU 线程数和加载进程数 |
| `epochs` | 总目标训练轮数 |
| `max_records`、`max_steps` | 完整训练均填 `0`，分别表示不限制记录数和更新步数 |
| `max_atoms`、`model.max_event_edits` | 按数据范围设置；超限会报错，不会自动跳过 |
| `validation_limit` | `null` 表示全量验证，不能写 `0` |
| `evaluation_batch_size` | 验证单独设置 batch；可先用 `1` |
| `evaluation_center_top_k` | 中心召回率使用的 k；与已有 best 比较时保持一致 |
| `save_best` | `true` 表示每次完整验证后比较并保存更好的权重 |

配置内相对路径以配置文件所在目录为准。数据清单中的 NPZ 必须位于清单目录内部，并用相对路径引用。JSON 不会展开 `$HOME`、`${VAR}` 或 `~`；这些写法只适用于 Shell 命令。

`test_manifest` 不会让训练结束后自动运行 test，测试需要另行提交。续训不要复制新模板，要从原运行的 `config.snapshot.json` 出发，操作见[续训流程](README_HPC_MULTI_GPU.md#5-续训)。

## 4. GPU、CPU、内存和磁盘分别在哪里设置

| 资源 | 设置位置 | 注意事项 |
|---|---|---|
| GPU 数 | 提交命令的 `--gpus` | 每张 GPU 对应一个训练进程；续训必须等于 checkpoint 的原进程数 |
| 节点总 CPU | `--cpus` | 至少覆盖 `GPU 数 × cpu_threads`，还需为所有数据加载进程留余量 |
| 节点内存 | `--memory`，例如 `64G` | 这是 Slurm RAM 配额，不是显存；省略时按集群默认值 |
| GPU 显存 | 没有直接的容量上限参数 | 由模型、batch、原子数、特征点数和候选数决定 |
| 作业时限 | `--time` | 必须覆盖训练、保存和验证的时间；验证期间也占用作业配额 |
| 数据与输出磁盘 | JSON 内的数据路径和 `output_dir` | 放在计算节点能访问、容量足够的存储中 |

CPU 和加载线程设置按进程生效。比如两张 GPU、每个进程 `cpu_threads=2`、`num_workers=2`，不能只给整个节点申请两颗 CPU。具体余量要结合数据读取和集群配额确定。

需要的磁盘空间以**已有 JSONL/NPZ 的实际大小**为准，再加环境、运行文件和余量。已有 NPZ 训练不会额外复制出一套三模态数据。`last.pt`、`best.pt` 和手工冻结的权重各占一份空间；原子数索引和日志也会增长。无需仅因使用这个模型就固定申请数 TB。

在 Linux 上可查看实际占用，路径替换为自己的位置：

```bash
du -sh data runs .venv
df -h .
```

尚不存在的目录会提示不存在，按实际目录检查即可。小规模速度/显存测量见 [VALIDATION.md](VALIDATION.md)；短测不能保证整套数据都能用同一 batch 大小。

## 5. 提交前检查

下面只检查命令、模型规模和前 100 条已有数据，不开始训练：

```bash
"$PYTHON_BIN" scripts/submit_slurm.py --help
"$PYTHON_BIN" run.py parameters --config configs/train.local.json
"$PYTHON_BIN" run.py audit --manifest data/train/training.jsonl --limit 100 --output runs/audit.local.json
```

审计的 `--manifest` 要换成真实训练清单。抽查通过不等于全量数据已通过检查；去掉 `--limit` 会读取整份清单。首次训练还会建立或加载原子数索引，启动阶段可能花在 I/O 上。

随后进入[多 GPU 操作指南](README_HPC_MULTI_GPU.md)。不要直接在登录节点执行 `run.py train`；先按集群规则申请计算资源。

## 6. 迁移和保存

为续训保留 `last.pt`、实际配置快照、原训练/验证清单及它们引用的 NPZ、已有 `best.pt` / `best.json`。同时保存日志、验证报告、源码版本和环境版本，便于追溯。

移动数据时可以在私人配置中调整实际根路径，但不能改变 JSONL 内容和它引用的特征。单纯换 GPU 型号不等于可以改变卡数或精度，仍需通过续训检查。Python 环境跨系统重建，checkpoint 是否兼容则由内部格式和配置检查决定。

不要把这些私人运行文件提交到公开仓库。`*.local.json`、数据、权重和运行目录已在 `.gitignore` 中排除；发布前仍需检查实际上传内容。
