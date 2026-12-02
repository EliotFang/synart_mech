# synart_mech

[English](README.md) | **简体中文**

synart_mech 用于研究**基元反应的生成预测**：给定一个反应步骤开始时的分子状态，预测这一小步会发生哪些成键、断键和电子变化，并对候选结果排序。这里的一步是机理中的一个基元事件，不一定等于实验记录中的一整条反应。

模型读取三种预先计算的分子特征：静电势（ESP）、位阻（steric）和轨道摘要（orbital）。它们通过多头注意力和交叉注意力交换信息。BE 矩阵记录键与电子的状态，用来生成合法候选、提供训练标签和检查编辑结果，**不作为编码器输入**。训练时也不会把目标产物的三种物理特征送入编码器。

本仓库发布代码、测试和配置模板，**不附带数据或训练好的权重**。使用前需要准备符合下面格式的特征文件；这里的训练入口不直接读取 PDF、结构图片或原始 SMILES。

## 从哪里开始

| 你的目的 | 阅读位置 |
|---|---|
| 了解输入、训练和预测命令 | 本页 |
| 上传到超算，准备环境和文件 | [超算部署指南](README_HPC.md) |
| 用 Slurm 提交多 GPU 训练、续训、验证和测试 | [多 GPU 操作指南](README_HPC_MULTI_GPU.md) |
| 查看模型细节 | [架构说明](ARCHITECTURE.md)、[批训练说明](BATCH_TRAINING.md) |
| 运行测试或小规模测速 | [验证说明](VALIDATION.md) |

## 模型怎样工作

![synart_mech 架构图](docs/architecture.png)

1. 读取当前状态的 ESP、位阻和轨道特征，并按原子对应关系组织输入。不同模态分别保留自己的特征；部分预设会共享注意力层的权重。
2. 用三种模态之间的六个方向的交叉注意力融合信息，预测可能发生反应的位置。
3. 逐项生成键或电子的修改。`COMMIT` 表示这一组修改已经完成，程序随后更新 BE 并检查守恒与结构是否合法。
4. 对多个候选事件打分。单步预测返回候选状态；多步 beam search 则保留若干候选继续展开。

`COMMIT` 是“结束当前事件”，`STOP` 是“结束整条路径”，两者不同。可行性和 STOP 的预测需要相应标签训练；它们不会因为训练了普通反应记录就自动获得可靠含义。

当前重点是闭壳层、已支持主族元素组成的体系。通用的过渡金属催化、自由基网络、光化学、周环反应及完整立体化学生成尚不在已验证范围内。轨道摘要不是 NBO 相互作用能；模型也不直接给出过渡态、活化势垒或产率。

## 安装

先进入项目根目录。项目要求 Python 3.10 或以上；训练、评估和预测还需要 PyTorch 2.7 或以上、低于 3.0 的版本。请根据机器安装相应的 CPU 或 CUDA 版 PyTorch，参见 [PyTorch 安装页面](https://pytorch.org/get-started/locally/)。

Linux 或 macOS：

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

安装好 PyTorch 后，安装项目及 RDKit：

```bash
python -m pip install -e ".[chem]"
python run.py --help
```

这个命令会安装项目声明的 NumPy 和 RDKit 依赖。测试另外需要 `pytest`。已有 NPZ 数据的训练不调用 xTB；只有为新状态计算物理特征时才需要单独安装 xTB。

| 使用方式 | 平台说明 |
|---|---|
| CPU、单 GPU CUDA | Linux 和原生 Windows 都有对应代码路径，需安装各自平台的依赖 |
| 数据加载多进程：`num_workers > 0` | 不需要 Gloo；它与 DDP 是两回事 |
| CPU 多进程分布式训练（DDP） | 需要当前 PyTorch 安装提供 Gloo |
| 多 GPU CUDA DDP | 本项目使用 Linux / NCCL；不支持原生 Windows CUDA DDP |
| macOS | 使用 CPU；本文不提供 MPS 运行方案 |
| Slurm 脚本 | 在 Linux 集群运行，不是 Windows PowerShell 命令 |

跨系统部署时重新安装环境，不要直接复制虚拟环境、DLL 或动态库。上表说明代码提供的入口，不代表所有平台和硬件组合都已实测。

## 准备输入数据

每个 JSONL 文件包含多条记录，一行是一条 JSON。例如：

```json
{"source":"features/source.npz","target":"features/target.npz","sequence_id":"example_mechanism","temperature_kelvin":null}
```

与它对应的目录可以是：

```text
data/train/
  training.jsonl
  features/
    source.npz
    target.npz
```

- `source`：当前状态的特征文件。
- `target`：这一基元步骤完成后的标签文件。读取器只取 BE、元素、原子映射和可选手性标签，不加载目标物理特征参与训练。
- `sequence_id`：同一机理的步骤使用同一标识，便于检查数据划分。
- `temperature_kelvin`：开尔文温度，例如 `298.15`；未知写 `null`，也可以省略。程序不会自动补成室温。

`source` 和 `target` 必须是 **JSONL 所在目录内部的相对路径**。不能写绝对路径，也不能用 `../` 指向目录外。源和目标必须保留相同的原子映射集合，程序按映射对齐原子。

源 NPZ 的主要字段如下，`N` 是文件中的原子数，包含文件已显式表示的氢；`L` 是每个原子的特征点数：

| 字段 | 形状 | 要求 |
|---|---|---|
| `be` | `N × N` | 必填；键与电子状态 |
| `coordinates` | `N × 3` | 必填；原子坐标 |
| `atomic_numbers`, `atom_maps`, `atom_stereo`, `component_id` | 各为 `N` | 必填；整数数组 |
| `steric`, `esp` | 各为 `N × L × 5` | 必填；两者的 `L` 可以不同 |
| `orbital` | `N × L × 8` | 必填；轨道摘要 |
| `steric_mask`, `esp_mask`, `orbital_mask` | 对应的 `N × L` | 必填；标记有效特征点，不能把补齐位置算成真实输入 |
| `frames`, `frame_quality`, `geometry_mask` | `N × 3 × 3`, `N`, `N` | 可选；缺失时按几何信息未知处理 |
| `atom_stereo_verified_mask` | `N` | 可选；未核验的手性信息不作为已知输入 |
| `orbital_direction_mask`, `modality_mask` | 轨道的 `N × L`, `N × 3` | 可选；读取器提供缺省掩码 |

特征点数并非固定为 64、32、16。数组须为数值或布尔类型，不能含 NaN、无穷大或 Python 对象。目标 NPZ 最少需要 `be`、`atomic_numbers`、`atom_maps`。如果某个目标会在下一步成为源状态，仍应保留它完整的物理特征文件。

先检查前 100 条；去掉 `--limit 100` 才会检查整份清单。这个检查读取已有文件，不重新计算特征：

```bash
python run.py audit --manifest data/train/training.jsonl --limit 100 --output runs/audit.json
```

源手性标签的可读取性不等于完整立体生成能力：当前推理在改变 BE 后会把生成状态的手性标成未知。人工改坏的候选也不是实验失败数据，不能直接用于宣称实验可行性。

## 配置和从头训练

先复制模板，不要直接把别人的运行配置当作自己的配置。

Linux / macOS：

```bash
cp configs/train.json configs/train.local.json
```

Windows PowerShell：

```powershell
Copy-Item configs/train.json configs/train.local.json
```

CPU 模板是 `small` 模型、1 epoch、batch size 1。GPU 新实验可改用 `configs/train_full_multi_gpu.json`：它默认 `scaled`、CUDA、FP32、每 GPU batch size 4。二者都是起步模板，数据和运行目录需自己填写。

| 要改什么 | 配置字段与含义 |
|---|---|
| 数据位置 | `train_manifest`、`validation_manifest` |
| 输出位置 | `output_dir`；新实验用新目录。`size_index_path` 指定原子数索引，留空则在输出目录生成 |
| 运行设备 | `device` 为 `cpu` 或 `cuda`；`precision` 为 `fp32` 或 `bf16`。不支持 BF16 的 GPU 使用 FP32 |
| 模型大小 | `model_preset`；`model` 内的字段覆盖预设 |
| 一次处理多少记录 | `batch_size` 为每个进程的上限；`batch_token_budget` 限制“本批最大原子数 × 本批记录数”，`0` 表示不设这一预算 |
| 梯度累积 | `accumulation_steps`；累积多个 batch 后更新参数 |
| CPU 与加载 | `cpu_threads`、`num_workers` 均按每个训练进程设置；GPU 越多，总 CPU 需求通常越高 |
| 训练长度 | `epochs` 为总目标轮数；完整训练使用 `max_records: 0`、`max_steps: 0` |
| 输入上限 | `max_atoms`、`model.max_event_edits`；超限会报错，不会默默丢弃样本 |
| 每轮验证 | `validation_limit: null` 表示全量，`evaluation_batch_size` 独立于训练 batch；`save_best: true` 保存最佳验证权重 |

路径有三条规则：配置 JSON 内的路径相对该 JSON 所在目录；JSONL 内的 NPZ 路径相对 JSONL 所在目录；命令行路径相对当前工作目录。JSON 不展开 `$HOME`、`${VAR}` 或 `~`，不要把这些当作实际路径填写。

可用预设及其记录的估算规模为：`small` 约 317 万参数，`scaled` 约 1,415 万，`v03_large` 约 2,311 万。`flower_scale` 与 `v03_large` 配置相同，保留这一名字是为了读取已有配置。修改模型字段后应重新查看实际参数量：

```bash
python run.py parameters --config configs/train.local.json
python run.py train --config configs/train.local.json
```

第二条命令开始训练。单 GPU 将配置设为 `device: "cuda"` 即可；Linux 多 GPU 的资源分配与启动方式见[多 GPU 指南](README_HPC_MULTI_GPU.md)。普通单进程训练不会初始化 DDP。

训练可以抽取部分候选编辑来降低开销，并保证正确编辑在候选内；这不等于抽掉训练记录。正式验证始终使用完整候选。若大分子导致验证显存不足，先单独减小 `evaluation_batch_size`。

## 看懂训练输出

| 输出文件 | 用途 |
|---|---|
| `config.snapshot.json` | 本次运行实际使用的配置，续训以它为起点 |
| `last.pt` | 最新保存的模型、优化器和训练进度，用于续训 |
| `metrics.jsonl` | 参数更新时的训练统计 |
| `validation.jsonl` | 每个完整 epoch 的验证结果 |
| `best.pt`、`best.json` | 验证选出的权重及其指标，二者配套保存 |
| `result.json` | 本次训练进程的结束状态；查看 `completed_requested_epochs` 判断是否完成目标轮数 |

配置验证集后，每个完整 epoch 先保存 `last.pt`，再由各 GPU 分担验证记录。**所有进程完成验证后才进入下一轮训练。** 如果作业在验证期间中断，恢复训练不会自动补做这次验证，应先单独验证已保存的权重。

`best` 的比较顺序是：先比较 `center_recall_at_k`，相同时再比较 `teacher_forced_token_accuracy`，还相同时选择更低的 `mean_loss`。它不是“loss 最小就一定是 best”。

## 单独验证与测试

下面以 `runs/example` 为运行目录。`--all` 必须显式写出，否则评估命令默认只读取前 100 条；`--device` 默认是 CPU，使用 GPU 时需写 `--device cuda`。

```bash
python run.py evaluate --checkpoint runs/example/last.pt --manifest data/val/training_clean.jsonl --all --split validation --device cuda --batch-size 1 --max-atoms 256 --center-top-k 32 --select-best-dir runs/example --output runs/example/validation_full.json
```

`--max-atoms` 与 `--center-top-k` 应与该实验的验证设置一致。只有全量 validation 可以选择 best，并且 checkpoint 必须位于完整 epoch 边界；数据清单和评估设置也必须与已有 best 相符。查看途中权重的指标时省略 `--select-best-dir`。报告应显示 `full_dataset: true`、`evaluated_records` 等于 `dataset_records`、`candidate_mode: "full"`。

模型选择完成后再评估独立 test，不用 test 挑选权重：

```bash
python run.py evaluate --checkpoint runs/example/best.pt --manifest data/test/training_clean.jsonl --all --split test --device cuda --batch-size 1 --max-atoms 256 --center-top-k 32 --output runs/example/test_full.json
```

模板中的 `test_manifest` 只是记录测试集位置，训练循环不会自动运行 test；上面的 `--manifest` 仍需填写。

这些命令报告的是 **teacher forcing 下的诊断指标**：模型在已知正确编辑前缀的条件下预测下一个编辑。编辑 token 准确率不是完整产物生成准确率，中心召回率也不是整条机理正确率。当前仓库没有实现与 FlowER 论文同口径的产物/路径 Top-k 基准。

## 接着已有权重续训

不要用新的模板恢复旧实验。从原运行的 `config.snapshot.json` 生成续训配置，并保留原环境与数据。例如把总目标延长到 4 epoch：

```bash
python scripts/prepare_resume_config.py --source runs/example/config.snapshot.json --output runs/example/resume.local.json --epochs 4
```

`4` 是示例总轮数，不是再跑 4 轮，且必须大于源配置原有的总目标。输出放在快照同目录，避免相对路径改变含义；输出已存在时工具会拒绝覆盖。

这个工具会启用“恢复前必须已有完整验证 best”的检查。若当前还没有 `best.pt` / `best.json`，先对停止写入的、已完成一轮训练的 checkpoint 做上面的全量验证并选择 best，再预检和续训。详细命令见[多 GPU 指南](README_HPC_MULTI_GPU.md)。

单进程 checkpoint 的续训命令为：

```bash
python run.py train --config runs/example/resume.local.json --resume runs/example/last.pt
```

多 GPU checkpoint 必须用原来的进程数启动。当前版本不支持随意改变 GPU 数续训，`--weights-only` 也不能绕过这一检查。模型、训练清单、batch、累积、精度等关键设置必须匹配；目录叫 v0.3 或 v0.4 并不能证明权重兼容，实际会检查 checkpoint 内的格式标识和模型结构。

## 生成候选反应

已有训练权重和源状态 NPZ 后，可以做单步预测：

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 1 --beam-width 5 --output runs/example/candidates.json
```

`--beam-width` 控制保留的候选数。`--max-edits` 默认是 12，并受 checkpoint 的 `max_event_edits` 限制；需要更长事件时显式设置。已知反应温度可加 `--temperature-k 298.15`，未知则省略。

输出包含候选 BE 状态、编辑列表、模型概率和排序分数。排序分数用于比较候选，不是实验成功概率。只有 checkpoint 记录了相应正、负两类标签训练，可行性或 STOP 输出才会启用；可行性分数目前仍未校准。

多步搜索中，新产生的状态需要自己的物理特征，不能沿用上一状态或真实答案的特征。配置 xTB 后，在项目根目录运行：

```bash
python run.py predict --checkpoint runs/example/best.pt --source data/example/source.npz --device cuda --steps 4 --feature-command-json configs/backend.json --physics-settings-json configs/physics.json --cache-dir .cache/physics --output runs/example/routes.json
```

这会按需计算并缓存新状态特征。`configs/backend.json` 指定后端命令；其中的 `python` 应指向当前环境，配置路径按当前工作目录解释。`configs/physics.json` 设置线程、特征点数、xTB 超时等。xTB 通过 `PATH` 或 `XTB_EXECUTABLE` 查找。

当前后端采用每个分离片段一个构象、无额外构象优化、GFN2-xTB 单点计算；分离片段的构象并不表示真实的碰撞姿态。桥接器暂不支持重建带非零手性标签的状态。实验温度与 xTB 的电子展宽温度是不同参数。来源及限制见[物理后端说明](physics_backend/PROVENANCE.md)。

## 公开代码与引用

实际数据位置、账号和运行设置放在 `*.local.json`、被忽略的 `runs/` 或项目外。发布前运行：

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

检查工具不扫描 Git 历史，也不会检查整个私人数据目录。目前导出白名单还没有包含 `README.zh-CN.md` 和 `docs/`，因此不能把导出结果直接视为完整发布包；需要另行核对并补齐中文说明和架构图。保留许可证及第三方来源文件。

BE 表示和机理生成的问题设置参考了 [FlowER](https://github.com/FongMunHong/FlowER)。本项目当前实现是图编辑生成模型，不使用 FlowER 的连续电子流匹配训练目标。相关工作：

> Joung et al. *Electron flow matching for generative reaction mechanism prediction*. Nature 645, 115–123 (2025). [DOI: 10.1038/s41586-025-09426-9](https://doi.org/10.1038/s41586-025-09426-9).

代码采用 [MIT License](LICENSE)。复用的物理计算工具及第三方归属见 [PROVENANCE.md](physics_backend/PROVENANCE.md) 和 [NOTICE.md](physics_backend/upstream_notices/NOTICE.md)。训练数据、NPZ 特征和权重未随代码发布，其使用权限需单独确认。
