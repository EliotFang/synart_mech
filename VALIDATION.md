# synart_mech 验证指南

公开仓库提供测试和验收步骤。整理好的权重与实验结果见[模型卡](MODEL_CARD.md)，独立资产不等于目标环境的验收记录。以下命令需要操作者在目标环境运行；历史有界检查另列，不能据此声称当前所有测试和平台均通过。输出放在被忽略的 `reports/` 或私人运行目录。

## 1. 单元测试

在项目根目录和已准备依赖的 Python 环境中：

```bash
python -m pytest tests -q
```

项目基础测试也可通过标准库 unittest 发现：

```bash
python -B -m unittest discover -s tests -v
```

运行前查看具体测试所需依赖；有些可选测试会明确 skip。重点检查：

| 领域 | 要验收的行为 |
|---|---|
| batch 等价性 | 无 padding 下 batch 与单条 loss/梯度接近一致 |
| mask | padding 不泄漏，center/action loss 不随 padding 改变 |
| 输入隔离 | target 三模态与 BE 不进入 encoder |
| 候选 | canonical grammar 一致，训练保留 gold，完整指标不使用采样集合 |
| 模型规模 | 参数量打印与实际配置对应 |
| 训练恢复 | 单步更新、保存/resume、日志尾处理、旧 schema/world size 拒绝 |
| 分布式评估 | 不重复分片、空分片同步、完整记录数、全 rank 汇总和错误同步 |
| best | 仅完整 validation、字典序、验证身份检查、事务中断恢复 |
| CLI | validation/test 分离、参数校验、显式从头/恢复 |
| 数据与物理 | 原子对齐、电子守恒、条件缺失、MO 符号/几何规范、标签来源 |

可先运行新增评估与恢复测试：

```bash
python -m pytest tests/test_evaluation_cli.py tests/test_best_selection.py tests/test_resume_config.py tests/test_distributed_evaluation.py -q
```

## 2. 两进程 CPU Gloo

默认跳过需要启动进程组的 smoke。显式开启：

```bash
SYNART_RUN_DDP_TESTS=1 python -m pytest tests/test_ddp.py tests/test_distributed_evaluation.py -q
```

PowerShell：

```powershell
$env:SYNART_RUN_DDP_TESTS = '1'
python -m pytest tests/test_ddp.py tests/test_distributed_evaluation.py -q
Remove-Item Env:SYNART_RUN_DDP_TESTS
```

测试使用微型数值样本，不代表化学预测能力。Gloo 不可用时检查 skip 原因；不要把跳过当作通过。CPU smoke 也不能代替实际 CUDA/NCCL 验证。

## 3. 参数与有界 benchmark

先复制并填写自己的 `configs/train.local.json`，数据路径需可访问：

```bash
python run.py parameters --config configs/train.local.json
python run.py parameters --preset scaled
python run.py parameters --preset flower_scale
```

`DATASET_RECORDS` 应设为实际训练集记录数。以下 benchmark 主动运行后最多处理指定的 10/100/1000 条，不自动扩大到全量：

```bash
python scripts/benchmark_batch.py --config configs/train.local.json \
  --limit 1000 --dataset-records "$DATASET_RECORDS" \
  --output reports/batch_benchmark.json
```

可用 `--estimate-epochs` 明确需要估算的总 epoch 列表。报告包含 samples/s、计时及 CUDA 峰值分配显存；外推不包含所有可能的停机、验证或存储波动。脚本只用于单进程测量，不能据此声称多 GPU 线性加速。10 条易受启动开销影响，1000 条也可能未覆盖最大分子和最长事件。

## 4. 集群验收

按 [多 GPU 操作指南](README_HPC_MULTI_GPU.md) 检查以下过程，使用私人配置和独立输出目录：

1. 先用 `scripts/submit_slurm.py --dry-run` 检查路径和资源；该命令仍要求本地文件已上传并可访问。
2. 显式提交有界 scratch，核对每 rank GPU、CPU 线程和真实样本计数。
3. 保存并恢复同 world size 的 checkpoint，检查 optimizer step、epoch 和日志一致性。
4. 对不整除 rank 数的验证集检查 `evaluated_records=dataset_records`，不得重复补齐真实样本。
5. 建立完整 validation best 基线，恢复训练后确认 best 能继续保留或更新。
6. 最后单独 test；不能用 test 选 best，也不能把 teacher-forced 指标当作自由生成表现。

checkpoint 与 best 元数据校验失败时，保留文件和报错排查；不要手工修改 schema、world size 或哈希以绕过保护。

## 5. 原环境的只读恢复预检

`scripts/preflight_resume.py` 在 CPU 加载 checkpoint 并核对真实配置；不启动训练、DDP 或 GPU 张量计算。参数与 baseline/resume 阶段的区别见 [多 GPU 指南](README_HPC_MULTI_GPU.md)。测试覆盖预检失败路径、环境变量继承及后端错误提示，可由使用者执行：

```bash
python -m pytest tests/test_resume_preflight.py tests/test_submit_slurm.py tests/test_platform_guards.py tests/test_evaluation_cli.py tests/test_public_release.py -q
```

源码静态检查不等于上述测试已经通过；实际集群 checkpoint 仍须在其原环境运行预检。`--probe-cuda` 只探测 CUDA 环境，不验证完整神经网络前向、反向或多卡通信。

## 6. 公开发布检查

```bash
python scripts/check_public.py
python scripts/export_public.py --dry-run
```

发布检查仅面向可公开文件及 Git 状态，不替代人工审阅数据内容、科研归属和第三方许可。完整源码测试通过也不表示适合上传私人配置、训练数据、原始 checkpoint 或运行日志。GitHub 仅上传必要源码及文档，清单见 [RELEASING.md](RELEASING.md)；权重和结果不列入其中。

## 7. 输入、质检与搜索集成

以下是有界的接口测试，不计算真实 xTB 特征，不训练模型。安装了 RDKit 的环境可执行：

```bash
python -m pytest tests/test_preprocessing.py tests/test_quality.py tests/test_pipeline.py tests/test_preparation_cli.py tests/test_physics_backend.py tests/test_search.py tests/test_beam_integration.py tests/test_public_release.py -q
```

覆盖反应显式氢/原子映射、条件及标签保留、两进程 spawn、断点恢复、重复观察不丢弃、计算失败隔离、source-only 接口、质检输出和缓存身份。量化使用替身；真实 RDKit 构象仅用于小型测试 fixture。预处理输出到严格质检的连接、只有 target 标签而没有 target 三模态的读取路径也在测试中。

有 PyTorch 的环境另执行：

```bash
python -m pytest tests/test_beam_neural.py -q
```

该模块核验源编码缓存、数值一致性及推理隔离；没有 PyTorch 时显式 skip。最终上线仍需由操作者在实际环境用少量已知分子检查 xTB、源特征及真实 checkpoint 推理，再测试有界多步搜索。具体命令见主 README；不要把接口替身测试写成机理预测准确率或实际量化成功率。

历史记录：输入集成的 Windows 有界检查（2026-12-04，不是当前全套测试结果）：上述新增接口测试连同原 `test_data_ledger.py` 共 127 passed、2 skipped、56 subtests passed。跳过项为缺少 PyTorch 的神经推理模块和无权限创建 symlink 的发布测试。未运行真实 xTB、训练、GPU/DDP 或 Slurm；Linux/macOS 仍需目标环境验收。该记录仅描述此代码检查，不是训练结果或性能基准。

新命令 `quality` 不调用 xTB。报告的 `complete_audit` 只表示读完输入，仍需检查 `records_invalid`、`records_with_warnings` 和 `physics_status_counts`。物理日志核验不等于独立复算，也不证明实验可行。新 clean manifest 不得替换已有 checkpoint 的训练清单。

## 不能由上述检查推出的结论

- 记忆单样本或测试账本通过，不代表泛化机理准确率。
- 电子守恒不代表动力学/热力学可行；ranking 分数不是实验成功概率。
- 没有实际成功/失败监督和独立校准，不应输出已校准可行性结论。
- 旧 CIP 标签及局部轨道摘要的信息局限不能被 attention 自动修复。
- 不对具体 GPU、内存、epoch 工期或跨系统行为作未经测量的保证。


## Electronic-state output validation (2026-12-13)

Added optional external electronic-state validation and bounded repair; see [usage and limits](ELECTRONIC_VALIDATION.md). Model parameters, training, prepared-data loading and generic search implementation were unchanged. The targeted local suite passed 110 tests (49 subtests), with 3 skips; neural inference tests were skipped because PyTorch was unavailable. No training, GPU benchmark or feature recomputation was run. Independent offline output checks covered atom/isotope inventory, total charge, heavy adjacency, H degree and unchanged original candidate scores. The outdated search test now asserts the existing incomplete-route behavior on missing generated-state features.


## 发布资产复核（2026-12-16）

本轮文档核对只读取已有权重/结果、检查导出边界和有限测试，不训练、不重新生成预测、不重算特征。

已完成的有界检查：

- 发布测试 `test_public_release.py`：14 项通过、1 项因 Windows 符号链接权限跳过。
- 公共文件扫描与源码导出 dry-run 成功；本次清单含 112 个文件。
- 文档本地文件链接检查通过，相关 12 个 CLI 的 `--help` 成功解析。
- 资产校验和核对通过；发布权重 573 个张量存储条目与原 checkpoint 对应条目的字节一致（ZIP 读取，不运行模型）。
- 人工 CSV 含 894 个唯一“步骤 × 模型”标签，统计为 Synart 112/447、FlowER 91/447；未修改标签或预测。

检查范围是文档和导出工具；本次没有运行真实权重前向或完整模型测试。公开权重 SHA-256、资产清单、网络配置及人工标签统计以[模型卡](MODEL_CARD.md)和资产 README 为准。旧诊断嵌入式 JSONL 与当前旁文件布局均应明确标注。

真实 checkpoint 加载、CUDA 推理和完整 DDP 仍应在有相应依赖的目标环境检查。仅静态读取 checkpoint 的 ZIP 元数据与校验和不能证明模型前向兼容；文档更新没有改变权重或修复算法。
