# synart_mech 验证指南

公开仓库提供测试和验收步骤，不附带私人机器、训练数据或运行报告。以下命令需要操作者在目标环境运行；**本文不声称已经通过这些检查**，也不把测试代码数量当作通过结果。输出放在被忽略的 `reports/` 或私人运行目录。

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

发布检查仅面向可公开文件及 Git 状态，不替代人工审阅数据内容、科研归属和第三方许可。完整源码测试通过也不表示适合上传私人配置、训练数据、checkpoint 或运行日志。导出新目录或 ZIP 的用法见主 README。

## 不能由上述检查推出的结论

- 记忆单样本或测试账本通过，不代表泛化机理准确率。
- 电子守恒不代表动力学/热力学可行；ranking 分数不是实验成功概率。
- 没有实际成功/失败监督和独立校准，不应输出已校准可行性结论。
- 旧 CIP 标签及局部轨道摘要的信息局限不能被 attention 自动修复。
- 不对具体 GPU、内存、epoch 工期或跨系统行为作未经测量的保证。