# synart_mech：三物理模态驱动的基元事件生成

![synart_mech 神经核心](docs/architecture.png)

代码版本 0.4.0；checkpoint schema 仍为 `synart_mech_tri_physics_batch_v2`。当前版本的[电子态推理流程图](docs/ARCHITECTURE_ELECTRONIC.md)、[电子态规则](ELECTRONIC_VALIDATION.md)和[权重模型卡](MODEL_CARD.md)应配套阅读。新增校验在网络外，不改变训练好的参数。

## 一句话说明

给定一个反应物状态，模型输出一个基元步骤的稀疏图编辑：改哪些键、每个键改多少、什么时候提交。BE（bond/electron）矩阵只作为外部账本、监督标签和守恒检查，不进入神经网络编码器。

---

## 1. 整体流程

```text
源状态 NPZ + 条件（温度等，可缺失）
  ├─ ESP 局部点集        → 多头自注意力 ┐
  ├─ steric 局部方向      → 多头自注意力 ├─ 六个有向交叉注意力 → 原子表示
  └─ orbital 局部 AO 摘要 → 相位处理 + MHA ┘
                              │
                              ▼
                    反应中心 proposal
                              │
                              ▼
              稀疏编辑包：[(i, j, delta), ...] + COMMIT
                              │
                              ▼
              BE 账本执行：对称、非负、电子守恒、可选化学检查
                              │
                              ▼
              可选电子态校验 → 有界修复 → 原 policy/StepScorer 重评分
                              │
                              ▼
              StepScorer 排序 → beam/候选 → 下一状态
                              │
                              ▼
              新状态重新计算或读取物理特征
```

一个 step 的生成单位是“完整事件”，不是单个 `(i,j,delta)`。编辑序列中途的前缀只是解码过程，不会被当成真实中间体；只有完整事件提交后，才执行 BE 检查。

---

## 2. 输入和输出

### 输入

每个状态是一个 NPZ，主要包含：

| 字段 | 含义 |
|---|---|
| `atomic_numbers` | 原子元素 |
| `atom_maps` | 原子身份，用于源/目标对齐 |
| `atom_stereo` | 已知手性标签 |
| `steric` | 局部方向、距离、占据摘要 |
| `esp` | 局部静电势点、权重 |
| `orbital` | 局部轨道摘要 |
| `frames` | 局部坐标系 |
| `frame_quality` | 坐标系质量 |
| `be` | 成键/非键电子账本 |

模型只把**源状态**的三模态特征送入编码器。

目标状态的 BE、元素、atom map 和已核验 stereo 可以作为标签；目标的 ESP/steric/orbital 不作为网络输入，避免标签泄漏。

### 输出

```text
一个或多个事件候选
每个候选包含：
  - 稀疏编辑列表
  - 是否 COMMIT
  - policy 分数
  - ranking 分数
  - 可选 feasibility 分数
```

---

## 3. 三模态编码器

三个模态分别编码，再融合：

```text
ESP       → 局部点集 token → 多头自注意力
steric    → 局部方向 token → 多头自注意力
orbital   → 局部 AO 摘要   → 相位规范化 → 多头自注意力
                         ↓
              六个有向 cross-attention
                         ↓
                    原子表示
```

六个方向指模态间的信息关系。代码为每个目标模态构造一次 query，对另外两个模态拼接的 key/value 做 attention；是否共享目标方向的参数由 preset 决定，不等于六套独立 attention。原子级 attention 仍有 N² 成本。局部 frame 是笛卡尔方向基，不是完整 Z-matrix，也不自动保证全局等变性。

### 为什么用局部表示

- 分子大小变化时，局部 token 比全图稠密矩阵更容易扩展。
- 三个模态保留不同的物理信息，不强行压成一个标量。
- 局部坐标系只负责旋转归一化，不声称恢复完整波函数。

### 几何限制

- 只用距离或无符号角度无法表达镜像差异，因此保留有方向的局部通道。
- `frame_quality=2` 才提供完整方向；不可靠的 frame 只保留标量信息。
- 不同片段的独立构象不是真实反应接近姿态；跨片段几何不能当成“已经学会进攻构象”。

### 轨道摘要的限制

V1 对局部 `(s, px, py, pz)` 构造外积上三角，消除整体符号，但会损失跨原子相对相位，也不解决近简并轨道混合。

因此：

```text
局部轨道摘要 ≠ 完整波函数
≠ NBO 分析
≠ n→σ* 稳定化能
```

若需要更完整的电子结构，应改用共同 AO 基下的轨道/算符表示，或补充原始 Molden 数据。

---

## 4. 事件和 BE 账本

### 事件

一个事件由若干编辑组成：

```text
(i, j, delta)
i <= j
delta ∈ {-2, -1, +1, +2}
```

含义：

```text
i == j：原子 i 上的非成键电子数变化
i != j：原子 i 和 j 之间的键级变化
```

一次事件可以同时改多个键和孤对电子。

### BE 的作用

BE 是外部账本：

```text
从源/目标 BE 提取编辑标签
限制哪些编辑合法
提交事件后检查对称性、非负和电子守恒
用 BE 去重状态
```

BE 不进入编码器，也没有 BE embedding 或 BE 查询流。

### 电子态派生账本

`electronic_state.py` 从同一个 BE 与元素信息推导形式电荷、非键电子、键级、邻域和片段状态。形式电荷为 `q_i = V_i - BE_ii - sum(j != i, BE_ij)`；BE 总电子数为 `trace(BE) + 2*sum(i<j, BE_ij)`。两层共享状态，不独立维护另一套可能与 BE 冲突的电荷真值。

校验只在完整事件提交后执行；解码前缀不必是合法中间体。省略电子配置为 off，audit 仅记录，enforce 拒绝非法完成事件，repair 在有限 H 归属/键级模板/电荷分配预算内尝试修复。原 softmax 不变，过滤后不重新归一化。在线修复须保持源原子映射和库存、总电荷/电子数及重原子邻接，并重新提取与评分符合原 grammar、center top-K 和长度限制的事件。离线修复另保留原排名分数，不能把它解释成新结构概率。

O3、Br2 和过氧键采用受限环境规则；不会把任意相邻正负电荷变为双键，也不会把共振表示变成新机理步骤。在线 BE 状态尚未完整携带同位素；不能把离线显式 isotope 检查扩展为全流程保证。规则细节及失败状态见 [ELECTRONIC_VALIDATION.md](ELECTRONIC_VALIDATION.md)。

### 为什么需要元素和 atom map

仅靠三个连续场无法唯一还原化学状态。
元素、原子库存、atom map、已知手性和电子态仍然是必要信息。

---

## 5. 训练目标

总损失由三部分组成：

```text
动作交叉熵
+ 反应中心多标签监督
+ 候选排序
```

### 动作交叉熵

给定真实事件前缀，预测下一个：

```text
(i, j, delta)
```

或：

```text
COMMIT
```

训练时使用规范排序的编辑序列作为监督。这会引入编辑顺序偏差；后续可以比较 permutation augmentation 或 set prediction。

### 中心监督

对每个原子预测“是否可能参与反应中心”，使用多标签损失。

推理时只保留 top-K 中心，这是为了控制候选规模；评估时必须单独报告中心召回，不能把搜索失败都归因于 beam。

### 排序

独立 StepScorer 对完整事件打分。

人工扰动候选只用于学习排序兼容性，带有 synthetic provenance，不能当成实验阴性。

### 可行性和 STOP

- `feasibility` 头只有在真实成功/失败标签、条件和独立校准集都存在时才有意义。
- `STOP` 头只使用显式 `is_stop_label` 监督。
- 默认关闭；缺少标签时不能把随机输出解释成概率。

---

## 6. 候选和 batch 训练

训练时不会为每条记录枚举所有 N² 动作。

默认策略：

```text
top-K 中心内部动作
+ 强制保留 gold
+ 现有边/对角 hard negatives
+ 少量随机 negatives
```

评估时使用完整 canonical 候选，不拿采样候选的准确率冒充完整指标。

### batch 处理

- 每条记录按真实原子数和事件长度 padding。
- 三模态、原子、候选、事件、前缀和监督任务都有 mask。
- padding 不参与概率归一化或 attention。
- 每个 epoch 每条真实记录只计一次。
- 非整除尾组使用零权重载体，不重复计算真实样本。

### 分布式训练

- 每个 GPU 一个 rank。
- DDP 同步梯度。
- 只有 rank 0 写日志和 checkpoint。
- 累积梯度按全局真实样本数归一化。

---

## 7. 模型 preset

当前提供：

| preset | 宽度/头数 | 层数（token/atom/fusion/decoder/scorer） | 参数量 |
|---|---|---|---|
| `small` | 96 / 4 | 2 / 2 / 2 / 2 / 2 | 约 3.17M |
| `scaled` | 256 / 8 | 2 / 4 / 3 / 3 / 2 | 约 14.2M |
| `v03_large` / `flower_scale` | 256 / 8 | 3 / 6 / 4 / 4 / 2 | 约 23.1M |

`v03_large` 是较大的研究配置，不表示一定更好。
实际参数量以启动日志或 `run.py parameters` 为准。

模型通过部分层权重共享控制参数预算，但三个模态的输入投影和表示仍然分开。

---

## 8. 验证、best 和 test

### 全量验证

每个 epoch 完成后：

```text
保存 last.pt
→ 所有 rank 参与全量 validation
→ rank 0 汇总并写 validation.jsonl
```

验证使用完整候选。报告包含：

```text
实际评估记录数
manifest SHA256
评估签名
mean loss
teacher-forced token accuracy
center recall@k
```

`None`/`null` 表示全量；`0` 不是全量。

### best 选择

best 只接受完整 validation，按以下顺序比较：

```text
center recall 高
→ teacher-forced token accuracy 高
→ mean loss 低
```

保存：

```text
best.pt
best.json
```

使用临时文件和 pending journal，避免两次 rename 之间中断导致文件不一致。

自由生成 Top-k 使用 [共同单步评估](SINGLE_STEP_EVALUATION.md)，与此处 teacher-forced 指标分开。发布权重的实测汇总见[模型卡](MODEL_CARD.md)，不以测试选 best。

### test

test 使用独立 CLI 和 Slurm 入口，不参与 best 选择。
不同验证子集、不同 manifest 或不同评估签名的结果不能混在一起选 best。

---

## 9. 推理和搜索

单步：

```text
中心 proposal
→ 编辑候选
→ 打分
→ 输出 top-k
```

多步：

```text
保留不同历史的 beam
→ 每个状态重新计算物理特征
→ 记录 policy/scorer 分数、循环、停止原因和预算
```

每个实际展开的新状态必须取得自己的 ESP/steric/orbital，不能复用起始状态的特征。`on_expand` 模式可不计算被剪枝或已到最终深度状态的特征。
缓存只能命中相同状态、相同构象和相同物理设置。

搜索结果不是实验可行性证明；route score 是启发式累加，跨状态尺度和路线长度还没有校准。

---

## 10. 现在没有实现什么

- 完整立体化学编辑生成
- 学习的路线 value / critic
- MCTS
- 过渡态几何和势垒预测
- 定量产率预测
- 没有标签时的校准可行性
- 过渡金属、周环反应、光化学/激发态的通用支持

这些是当前版本的能力边界，不是“增加注意力层”就能自动解决。

---

## 11. 为什么这样设计

| 方案 | 优点 | 当前限制 | 选择 |
|---|---|---|---|
| 三物理模态 + 稀疏编辑 + 外部 BE | 复用已有 NPZ；输出可检查；容易接排序和 beam | 依赖可靠步骤监督；中心截断可能漏位点 | 当前主架构 |
| 三维轨迹/过渡态生成 | 更直接表达几何变化和立体选择性 | 需要轨迹、势垒或 TS 数据 | 后续 |
| 量子算符/轨道子空间模型 | 更完整保留跨原子电子结构 | 需要统一 AO 基和补充数据 | 值得升级 |
| 学习 value + MCTS | 可分配昂贵物理计算 | 单步阳性数据不足 | 先 beam，后 value |

当前路线是：

```text
物理条件化的基元事件策略
+ 可验证 BE 执行器
+ 独立排序/可行性学习
+ 预算感知搜索
```

交叉注意力只是融合工具，不代表模型已经理解化学。

---

## 12. 评估清单

- 三个模态分别移除/打乱，确认不是只靠单一模态。
- 同预算 BE-only、拓扑基线。
- 固定拓扑，改变构象和立体条件。
- 整体旋转、MO 符号翻转、未来简并子空间旋转。
- 按反应序列/底物族划分，避免同一条机理泄漏。
- 报告中心召回、完整事件 top-k、有效性、校准，不只报告 teacher-forced loss。
- 报告 unsupported 输入和模态缺失，不静默丢弃困难记录。

相关来源和引用见 [README.md](README.md#publishing-and-attribution) 和 [物理后端来源](physics_backend/PROVENANCE.md)。

这些组合是待验证的研究假设，不保证优于所有模型，也不保证不存在相同思路的工作。

## 输入与搜索接口

`preprocessing.py` 复用现有 `physics_backend/`，生成原有 NPZ/JSONL。`quality.py` 在训练前核验来源计算、mask、映射和账本。`pipeline.py` 连接 source NPZ 或 source SMILES 与现有预测入口；目标三模态不参与编码，BE 仍只用于账本和候选。

`search.py` 保留本项目独立事件搜索，实现事件预算与可选 `on_expand` 特征更新。化学循环身份与包含构象的物理缓存身份分开；每个实际展开的源必须有自己的三模态。`structures.py` 只导出连接关系供查看，不推断立体构型。排序仍为累计步骤评分，没有新增学习的整条路线 value。此次接口集成不修改网络结构、训练参数或 checkpoint schema。
