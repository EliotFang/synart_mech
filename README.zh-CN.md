[English](README.md) | **简体中文**

# synart_mech

基于 ESP、steric、orbital 三种物理描述的基元反应事件生成研究原型。三种描述分别采用多头自注意力，再通过六条有向交叉注意力通道融合。BE 仅作为外部成键/电子账本、候选边界和监督标签，不进入编码器；目标产物的三模态特征也不进入编码器。

生成模型是**离散图编辑策略**，不是连续 flow matching 模型。它预测稀疏的键/电子编辑序列和 COMMIT 动作，完整事件提交后才更新 BE 账本；代码中没有 velocity field、连续时间 flow，也没有 FlowER 的 flow-matching 训练目标。

本仓库提供源代码、测试和通用配置模板，不附带训练数据、个人环境、训练 checkpoint 或私人运行记录。公开默认配置是 **small / CPU / 1 epoch / batch size 1** 的入门模板，不代表推荐的生产训练规模，也不能直接用于恢复其他实验。GPU 模板同样只是示例；资源需求应在自己的数据上测量。

- [架构与科学限制](ARCHITECTURE.md)
- [批训练、掩码、候选及恢复规则](BATCH_TRAINING.md)
- [Slurm 多 GPU 操作指南](README_HPC_MULTI_GPU.md)
- [验证命令与验收范围](VALIDATION.md)
- [相关工作及数据来源引用](PRIOR_ART.md)

## 适用范围与已知排除

当前版本是 **闭壳层主族元素** 的研究原型。当前数据与模型契约**不覆盖**：

- **过渡金属催化或有机金属循环。** V1 元素范围是 H、Li、Be、B、C、N、O、F、Na、Mg、Si、P、S、Cl、K、Ca、Br、I，过渡金属不在支持范围内。
- **周环反应和协同环状过渡态。** 当前事件接口没有针对该类反应做验证。
- **光化学或激发态反应。** 当前没有光子、激发态或非绝热电子态条件。
- **完整的立体化学编辑生成。** 可以读取经过核验的原子 stereo 标签，但不会生成任意的新立体化学。
- **一般自由基/开壳层反应网络。** 当前版本不将其作为通用支持范围。
- **定量势垒、过渡态几何、产率，或没有标签的实验可行性。** 这些都不是本仓库已校准的预测量。

这些是当前版本的限制，不表示架构永远无法扩展。

## 能力与边界

| 能力 | 实现与边界 |
|---|---|
| 输入 | JSONL + NPZ；按 atom map 对齐标签；复用已有物理特征 |
| 基元事件 | 位点提议、稀疏编辑序列、COMMIT；完整事件提交后检查 BE 守恒 |
| 训练 | 真正 batch、padding/mask、原子数分桶、梯度累积、可选 DDP |
| 候选 | 训练可用有界候选并强制保留 gold；正式诊断使用完整候选 |
| 验证与 best | 全量分布式验证、记录数核对、持久化 best.pt / best.json |
| 搜索 | 单步及多步 beam；新状态需重新取得物理特征 |
| 条件 | 温度及缺失 mask、经核验的原子 stereo、额外条件接口 |
| 评分 | 独立 ranking；实验可行性须有真实成功/失败监督及校准 |
| 尚未实现 | 完整立体编辑生成、learned route critic、MCTS、TS/势垒预测 |

人工扰动候选不是实验阴性；teacher-forced 准确率不是自由生成能力。框架能运行也不等于已经具备可靠化学预测能力。相关来源与许可必须保留，不能因重命名模型而删除数据归属。

## 安装与目录

建议使用 Python 3.10–3.12，并按目标系统安装 PyTorch、NumPy 和 RDKit。GPU 发行包应按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择。已有 NPZ 的训练不需要 xTB；新状态物理计算另需系统可用的 xTB。

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell：.venv\Scripts\Activate.ps1
python -m pip install numpy rdkit
# 根据目标系统先安装适合 CPU/CUDA 的 PyTorch，再安装项目
python -m pip install -e . --no-deps
python run.py --help
```

不要在不同操作系统之间直接复制虚拟环境或动态库。macOS 可先选择 CPU；没有发布 MPS 兼容性或跨系统性能保证。

```text
synart_mech/       模型、账本、数据读取、训练、评估及推理
physics_backend/  物理特征后端及其来源说明
configs/          通用配置模板；个人配置使用 *.local.json
scripts/          有界 benchmark、恢复工具、Slurm 与发布工具
tests/            功能和隔离测试
data/             自备数据，不公开
runs/             checkpoint、日志与运行快照，不公开
```

## Windows / Linux 运行范围

| 入口 | Linux | 原生 Windows |
|---|---|---|
| Python CPU、单 GPU CUDA 训练/评估/推理 | 提供对应代码路径 | 提供对应代码路径，须安装本机依赖 |
| CPU 多进程 | 需要 PyTorch Gloo | 需要 PyTorch Gloo，须在实际环境验证 |
| CUDA 多 GPU DDP | 默认 NCCL，须在实际集群验证 | 本项目明确拒绝；使用 Linux |
| Bash / Slurm 提交 | 适用于已配置 Slurm 的集群 | 不作为原生 Windows 入口 |

这张表说明实现范围，并不表示已在各平台完成运行验证。[PyTorch 分布式支持说明](https://docs.pytorch.org/docs/stable/distributed.html)将 Windows 分布式标为试验支持，且不提供 NCCL。单进程不需要初始化分布式后端。`.gitattributes` 固定代码和 Shell 文件的 LF 换行；已有训练 manifest 与 checkpoint 不属于代码换行转换范围，迁移时必须保持原始字节。

## 配置位置：先创建个人配置

```bash
cp configs/train.json configs/train.local.json
# GPU 新实验可改用 GPU 模板：
# cp configs/train_full_multi_gpu.json configs/train.local.json
```

Windows PowerShell 使用 `Copy-Item`。`*.local.json` 被忽略，不应加入 Git。下面的路径、数量和 epoch 都是公开示例，必须按自己的数据和资源修改。

| 内容 | 在哪里修改 | 写法与含义 |
|---|---|---|
| 训练数据 | JSON 的 `train_manifest` | 例如 `../data/train/training.jsonl` |
| 验证数据 | JSON 的 `validation_manifest` | 例如 `../data/val/training_clean.jsonl`；不用时为 `null` |
| 测试数据 | evaluate 的 `--manifest` / Slurm 提交的 `--manifest` | 独立测试集，不加入训练循环或 best 选择；模板 `test_manifest` 只是记录位置，提交 test 仍须显式传 `--manifest` |
| 输出目录 | JSON 的 `output_dir` | 例如 `../runs/example`；新实验使用新目录 |
| 原子数索引 | JSON 的 `size_index_path` | 留空采用运行目录中的索引；指定时随数据版本更新 |
| 设备与精度 | JSON 的 `device`、`precision` | CPU 用 `cpu` / `fp32`；CUDA 按硬件能力选择 |
| 模型规模 | JSON 的 `model_preset`、`model` | `small`、`scaled`、`v03_large`、`flower_scale`；显式 model 字段覆盖 preset |
| GPU 数 | torchrun 的 `--nproc-per-node`；Slurm 提交的 `--gpus` | 每张 GPU 一个进程；不写入设备型号或个人配额 |
| Slurm CPU 配额 | 提交工具的 `--cpus` | 节点总 CPU 数；不是每 rank 数量 |
| 数据加载和计算线程 | JSON 的 `num_workers`、`cpu_threads` | 每 rank 设置；多 GPU 总消耗随进程数增加 |
| 预取 | JSON 的 `pin_memory`、`prefetch_factor`、`persistent_workers` | `num_workers=0` 时不使用 worker 预取 |
| batch 与累积 | JSON 的 `batch_size`、`accumulation_steps`、`batch_token_budget` | 每 rank microbatch、更新累积、padding 原子预算；不等于显存硬限额 |
| epoch | JSON 的 `epochs` | **总目标 epoch**，resume 时不是额外增加的数量 |
| scratch / resume | train 是否带 `--resume`；Slurm 的 `--mode` | scratch 新建实验；resume 必须提供兼容 checkpoint |
| checkpoint 路径 | train 的 `--resume`；evaluate/predict 的 `--checkpoint` | CLI 路径相对于当前工作目录；普通续训用 `last.pt` |
| 全量验证 | JSON 的 `validation_limit: null`；evaluate 的 `--all` | 不写死数据条数；`0` 不是全量 |
| best 选择 | JSON 的 `save_best`、`require_best_on_resume` | 仅完整 validation；best.pt 与 best.json 成对保存 |
| 集群专属配置 | 提交工具的 `--partition`、`--account`、`--qos`、`--time`、`--memory` | 在本地命令或私人脚本中填写；不要提交自己的账号和队列信息 |

**路径规则：**训练 JSON 中的相对路径以该 JSON 所在目录为基准；manifest 内的 NPZ 路径以 manifest 所在目录为基准。JSON 不展开 `$HOME` 或 `${VAR}`；为避免入口差异，也不要使用 `~`，必须填真正的相对路径或自己环境中的绝对路径。Shell 命令中的环境变量则由 Shell 展开。

## 数据输入

```text
data/train/training.jsonl
data/train/features/source.npz
data/train/features/target.npz
```

manifest 一行的公开示例：

```json
{"source":"features/source.npz","target":"features/target.npz","sequence_id":"example_mechanism","temperature_kelvin":null}
```

保留原子映射和数据来源，不需要为了模型改名更改特征哈希。target 仅读取 BE、元素、atom map 和可选 stereo 标签；不解压其物理模态作为网络输入。某个产物在后续步骤成为 source 时仍需其完整特征，不能删除整套物理文件。

| 数组 | 典型形状 | 用途 |
|---|---|---|
| `be` | N × N | 外部状态及编辑标签 |
| `atomic_numbers` / `atom_maps` / `atom_stereo` | N | 元素、身份对齐、已知手性；map 编号不嵌入网络 |
| `steric` | N × 64 × 5 | 局部方向、距离、占据摘要 |
| `esp` | N × 32 × 5 | 局部点位、电势和权重 |
| `orbital` | N × 16 × 8 | 局部 s/p、能量、占据等摘要 |
| `frames` / `frame_quality` / `geometry_mask` | N × 3 × 3 / N / N | 局部几何及缺失状态 |
| 模态 token masks | N × token 数 | 有效 token；token 数允许变化 |
| `atom_stereo_verified_mask` | N，可选 | 可靠核验的 stereo 才进入模型 |

旧 CIP 可能受 atom map 编号影响；没有核验的标签按未知处理，不要把 mask 直接全设 true。温度缺失填 JSON `null`，不默认补成室温。真实实验失败必须带可追溯来源；未报道、未尝试和人工扰动均不能自动充当阴性。

```bash
python run.py audit --manifest data/train/training.jsonl --limit 100 --output runs/audit.json
```

审计不重算特征，也不静默删除困难记录；超出支持的电子态、事件长度或原子上限时应核实数据和配置。

## 从头训练

编辑 `configs/train.local.json` 后：

```bash
python run.py train --config configs/train.local.json
```

CUDA 多 GPU 示例使用自己设置的进程数：

```bash
export GPU_COUNT=2  # 仅示例；替换为实际申请的 GPU 数
python -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node "$GPU_COUNT" run.py train --config configs/train.local.json
```

单进程不包装 DDP。多个 rank 保持相同步数，尾部补齐的载体权重为零，不重复计算真实样本。只有 rank 0 写日志与 checkpoint。Slurm 的资源请求、进程数和 CPU 线程必须相互匹配，详见 [多 GPU 指南](README_HPC_MULTI_GPU.md)。

preset 定义在 `synart_mech/model_presets.json`。启动时打印并记录实际唯一参数量，也可单独查看：

```bash
python run.py parameters --config configs/train.local.json
```

## 恢复已有实验

**不要把新的公开模板直接用于恢复已有 run。** 从该 run 的 `config.snapshot.json` 派生配置，保留其实际模型、batch、精度、数据和优化器设置。

下面变量由操作者填写；没有隐藏的个人目录或目标 epoch：

```bash
export RUN_DIR='runs/example'
export TOTAL_EPOCHS=2  # 仅示例；应高于已有配置的总目标
python scripts/prepare_resume_config.py \
  --source "$RUN_DIR/config.snapshot.json" \
  --output configs/resume.local.json --epochs "$TOTAL_EPOCHS"
python run.py train --config configs/resume.local.json --resume "$RUN_DIR/last.pt"
```

该工具设置全量 validation、评估 batch 及必需的 best 基线门槛，不修改模型、学习率或 batch。**先建立同一完整 validation 的 best 基线，再执行此恢复流程**，完整命令见多 GPU 指南。若快照中使用相对路径，输出应放在同一目录，例如 `"$RUN_DIR/resume.local.json"`，以保留解析含义；工具会拒绝改变路径含义。已有目标文件不会被覆盖。

`last.pt` 保存最新训练状态；`best.pt` 用于模型评测。恢复要求 world size 一致，并校验模型、数据哈希、seed、batch、累积、候选、损失和数值设置等。`epochs` 是总目标；更换显卡型号但保持 world size 不保证逐位数值一致。当前 weights-only 模式同样要求 world size 匹配，不支持任意改变卡数后接续训练。

有意从同架构权重建立新实验时，使用新的输出目录，并按支持的方式重置优化器和进度：

```bash
python run.py train --config configs/new_experiment.local.json \
  --resume runs/example/last.pt --weights-only
```

架构不兼容或旧 schema 会明确报错，不要修改 checkpoint 字段绕过检查。正常终止会尝试在更新边界保存；硬杀进程可能回退到上次持久化 checkpoint。不要在任务运行时替换其代码、数据或 checkpoint。

续训前可用 `scripts/preflight_resume.py` 在原环境做 CPU 只读加载检查。它不启动训练或进程组，检查 schema、权重/优化器、进度、world size、锁定超参、数据身份及 best 基线。完整用法见 [多 GPU 操作指南](README_HPC_MULTI_GPU.md)。预检通过不能替代 NCCL、实际 CUDA 前向或全部 NPZ 内容检查。

## 全量验证、best 与测试

```bash
python run.py evaluate --checkpoint runs/example/last.pt \
  --manifest data/val/training_clean.jsonl --all --split validation \
  --batch-size 1 --select-best-dir runs/example \
  --output runs/example/validation_full.json
python run.py evaluate --checkpoint runs/example/best.pt \
  --manifest data/test/training_clean.jsonl --all --split test \
  --batch-size 1 --output runs/example/test_full.json
```

示例默认 CPU；CUDA 加 `--device cuda`，多 rank 加 `--distributed` 并用 torchrun 启动。根据实际数据设置 `--max-atoms`。best 只接受完整 validation，比较顺序为 center recall、teacher-forced token accuracy、较小 mean loss 的字典序；验证集哈希和评估口径必须一致。test 不参与选择。完整候选显存开销可能高于采样训练，应分别测量。

## 推理与物理后端

```bash
python run.py predict --checkpoint runs/example/best.pt \
  --source data/example/source.npz --beam-width 5 --steps 1 \
  --output runs/example/candidates.json
```

单条 predict 只接收源状态。没有训练好的 checkpoint 时，随机候选不代表预测能力。输出的 ranking 以同源空事件为参照，但跨源尺度与路线长度尚未校准。可行性及 STOP 仅在 checkpoint 记录实际训练过两类相应标签时启用。

新状态的 ESP/MO 必须更新；多步生成需 xTB 后端及其配置：

```bash
python run.py predict --checkpoint runs/example/best.pt \
  --source data/example/source.npz --steps 4 \
  --feature-command-json configs/backend.json \
  --physics-settings-json configs/physics.json \
  --cache-dir .cache/physics --output runs/example/routes.json
```

`xtb` 应在 PATH 中，或由操作者设置 `XTB_EXECUTABLE`。物理后端来源见 `physics_backend/PROVENANCE.md`；不导入旧神经网络。当前桥接仅支持其声明的闭壳层/立体范围，并核对 BE 往返一致；独立片段构象不等于真实接近姿态。修改物理方法、版本或构象策略后必须更新缓存身份。实验温度不是 xTB 电子展宽温度。

## 验证与发布前隐私检查

测试和 benchmark 命令见 [VALIDATION.md](VALIDATION.md)。仓库包含测试不表示这些测试已在当前机器或指定集群通过；没有发布硬件吞吐或工期保证。

真实路径、账号、配额、运行快照、日志、checkpoint、数据和环境应仅保存在被忽略的本地文件或项目外。通用模板只展示配置方式。发布时使用仓库提供的隐私检查及白名单导出工具，并检查其报告：

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

确认检查通过后，可执行 `python scripts/export_public.py --output ../synart-public`（新目录）或 `--output ../synart-public.zip`。输出必须在源目录外，父目录已存在，目标尚不存在；默认不带输出路径时仅 dry-run。导出不会复制 `.git` 历史；建议在检查后的新导出目录中重新 `git init`。检查器查看当前白名单文件及是否追踪了排除项，不审查旧 commit 或 staged index 的所有内容。

**`.gitignore` 不能保护网页拖拽上传、整目录 ZIP，也不能抹去已经提交的 Git 历史。** 不要直接把工作目录整体上传；导出只选择公开代码、测试、模板和文档。若曾提交敏感信息，需另行清理历史；若包含凭据还需撤销/轮换，不能只删除当前文件。第三方作者姓名、文献、版权和许可属于必要归属信息，应保留；本次脱敏不等于已经完成第三方许可的完整审核。


## 方法边界与归属

本仓库实现的是**离散图编辑策略**：模型输出稀疏的 `(i, j, delta)` 编辑和 COMMIT，BE 只作为外部账本、标签和守恒检查，不是连续 flow matching，也没有 velocity field 或 FlowER 的 flow-matching 训练目标。

BE 表示约定和基元机理生成的问题框架参考 FlowER（FongMunHong/FlowER，MIT）；这是独立实现，不是 FlowER 官方代码、官方 checkpoint，也不是 FlowER 连续 flow-matching 模型的复现。上游许可和归属保留在 `physics_backend/upstream_notices/` 和 `physics_backend/PROVENANCE.md`。

## License

本仓库代码使用 MIT License，见 [LICENSE](LICENSE)。`physics_backend/` 中来自既有预处理项目的文件及其上游许可、来源说明保留在 `physics_backend/PROVENANCE.md` 和 `physics_backend/upstream_notices/`；发布或再分发时不得删除这些归属信息。训练数据、NPZ 特征和 checkpoint 不在本仓库的 MIT 授权范围内。
