# synart_mech 实现状态

本文描述公开源代码的能力与边界，不包含个人训练历史、硬件配置、数据规模或私有运行报告。测试源码存在不等于已在任意环境通过；目标环境的验收流程见 [VALIDATION.md](VALIDATION.md)。

## 已实现的接口

- source-only ESP / steric / orbital 编码，六向交叉注意力；BE 作为外部账本，不作为 encoder 输入。
- 真正 batch 的 padding/mask、原子数分桶、token budget、梯度累积、可选 DDP，以及保留 gold 的有界训练候选。
- 完整候选 teacher-forced 验证；分布式不重复分片、有效记录核对、全 rank 汇总。
- 完整 validation 的持久化 best.pt / best.json，评估口径与哈希检查，中断恢复保护；test 使用独立入口。
- batch_v2 checkpoint、进度和每 rank RNG 恢复；不相容架构/world size 明确报错。
- 单条 predict、稀疏事件执行和 beam；新状态物理特征通过独立后端取得。
- 温度缺失、核验 stereo、实验可行性和 STOP 的显式监督接口。
- 通用配置、私人 *.local.json、显式资源 Slurm 提交、公开文件检查与白名单导出。

NPZ/JSONL schema 不因这些接口改变；target 物理模态不进入编码器。公开默认配置采用 small / CPU / 1 epoch，仅作为新实验入门模板；实际训练资源和目标由操作者设置。已有 run 应从其真实 snapshot 派生恢复配置，不能换用公开模板。

## 迁移与续训保护

保留现有 checkpoint schema、模型架构和优化器恢复约定；提供只读 CPU 续训预检及基线/正式恢复阶段检查。提交工具继承实际 Python/CUDA 环境，Windows CUDA 多 GPU 路径明确报错，源文件使用 LF 换行。公开模板仍不能代替实际运行快照；跨平台代码路径和远端恢复需由使用者实测。

## 待独立验证的内容

在目标环境执行单元测试、CPU Gloo、多 GPU 验证/恢复及有代表性的有界 benchmark，核实数值等价、有效样本计数、内存和吞吐。公开包不提供私人测试报告、成功率或工期承诺。

研究能力还需独立的数据划分、自由生成评测、模态消融和分布外实验。真实失败数据、竞争通道与可靠机理监督决定了可行性评分的含义；人工候选扰动不替代实验阴性。

## 当前限制

- 按前缀深度批量解码，未实现所有前缀一次展开。
- 不支持改变 checkpoint world size 后直接 resume；weights-only 同样受其校验限制。
- 完整候选与原子注意力仍有二次方成本；动态 batch/token budget 不是显存硬限额。
- 未实现完整立体编辑、学习的路线 value、MCTS、TS/势垒预测或广义金属/自由基支持。
- 单构象与片段独立几何不代表真实反应接近姿态；局部轨道摘要不是完整波函数或 NBO 分析。
- 新增工具不执行 GitHub 发布，也不自动清理已存在的 Git 历史。第三方来源和许可仍需在实际发布前核对。