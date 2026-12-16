# 生成结果的电子态检查与修复

这项功能在神经网络之外检查完整候选的元素、形式电荷、非键电子、键级和氢连接。它不增加模型参数，不改变训练数据格式，也不要求重新训练。已有 checkpoint 仍通过原来的加载接口使用。

它解决的是结构记账的一致性，**不是反应能量、势垒或实验可行性的证明**。建议保留原始预测，分别报告原始结果和修复后结果。

## 两种使用方式

### 修复已有 JSONL

在项目根目录运行以下命令。把 `results/original.jsonl` 换成原始预测文件；输出必须是新文件。这里只使用已有预测，不加载权重、不调用 xTB。

```bash
python scripts/repair_step_predictions.py --input results/original.jsonl --output results/repaired.jsonl --report results/repair_report.json
```

如果有人工批注 CSV，可另外加 `--annotations review.csv`。该文件仅在全部修复结束后读取，供报告定位批注；批注和答案不参与修复或候选选择。

电子态诊断采用 `synart_sparse_electronic_state_v1`：用 `nonbonding_electrons` 保存 BE 对角线、`bonds` 保存上三角非零键级，避免为每个备选重复保存大块零矩阵。原有训练文件格式不变。

每个候选保留原排名和原分数，并增加 `original_smiles`、`original_rank`、`repair` 和 `scores_apply_to`。只有 `repaired_unique` 自动替换 `smiles`；有多个解释时，原 `smiles` 保留，可能的结果放在 `repair.alternatives`。预算耗尽时不会把“目前只搜到一个”当成唯一解。游离质子可能是合法物种，质子化建议单独保存，不默认强行归属。

旧分数只属于原始候选，不能作为离线修复产物的生成概率。不要把诊断性 alternatives 展开成更多 Top-5 位置，否则会改变评估候选数。

没有候选结构的旧记录会保留为空。仅有错误信息或 cycle rejection，无法重建被丢弃的分子；输入构象/xTB 失败也不属于输出修复范围。

### 重新生成时启用检查

命令行新增 `--electronic-config`。例子使用已生成的 source NPZ，不重算输入特征：

```bash
python run.py predict --checkpoint runs/model/best.pt --source data/source.npz --device cuda --steps 1 --beam-width 5 --electronic-config configs/electronic_repair.json --output results/checked_prediction.json
```

对原有单步请求 JSONL 批量生成：

```bash
python scripts/generate_synart_step_predictions.py --requests data/requests.jsonl --checkpoint runs/model/best.pt --device cuda --beam-width 5 --electronic-config configs/electronic_repair.json --source-error-policy record --output results/checked_steps.jsonl
```

请求仍使用原来的 `row_id` / `gt_line_number`、`source_smiles` 和 `source_npz`，NPZ 相对路径以请求文件所在目录为准。这里没有开启 `--compute-source-features`，缺失特征将记录为输入错误。

以上命令在 Linux 和 Windows PowerShell 均使用相同参数。Python、PyTorch、NumPy、RDKit 使用项目现有环境；无需新增计算服务。Slurm 资源及数据路径由提交脚本设置，不写入代码。

## 配置怎么改

编辑 `configs/electronic_repair.json`：

| 参数 | 默认示例 | 作用 |
|---|---:|---|
| `mode` | `repair` | `off` 沿用原行为；`audit` 仅记录；`enforce` 过滤非法完整事件；`repair` 额外尝试有限修复 |
| `max_variants` | 128 | H 归属和允许的键级模板组合预算 |
| `max_assignments` | 128 | 每个结构变体的电荷分配解预算 |
| `max_search_nodes` | 20000 | 联合搜索节点预算 |
| `max_alternatives` | 4 | 保存的备选结构上限 |
| `max_repair_events` | 8 | 每次展开一个状态时，最多尝试修复多少个完整事件 |
| `max_repairs_per_event` | 2 | 每个失败事件最多重新评分多少个修复结果 |
| `allow_bond_templates` | true | 允许有限 Br2 / O3 / 过氧键模板 |

**不传此配置时默认 `off`**，方便与原始模型做对照。仅改 JSON 的 `mode` 即可比较 `audit`、`enforce`、`repair`。未知参数会报错，避免配置拼写错误被忽略。

## 具体检查什么

- 从同一 BE 状态推导各原子的形式电荷、非键电子数、邻居元素和各条键级，防止“总电荷守恒，但局部 N/Br 电荷异常”通过检查。
- 普通 H 只能游离或形成一条单键；保留合法 H+ / H−。多中心金属氢化物等超出当前规则范围，不擅自拆解。
- 区分卤鎓离子的两条单键和错误的卤素多重键。
- 支持常用主族和简单旁观离子的规则，并明确标记超出范围的自由基、金属或自旋问题。没有把八隅体要求强加到所有 P/S/Si 结构上。
- 修复必须保持已提供的原子库存、总形式电荷、总 BE 电子数和重原子邻接。离线显式结构还检查同位素库存；在线生成状态未完整携带同位素信息，不能据此宣称全流程同位素保证。只能在明确模板内改变重原子键级，不重建未知的碳骨架。
- 中性独立 Br2 使用单键；中性链状 O3 保留标准电荷分离式；明确 R/H–O–O–R/H 环境可尝试单键，但仍需整体守恒和验证。
- 不把所有相邻正负电荷改成双键。硝基、N-氧化物、臭氧和很多两性离子不能这样处理。`resonance_summary` 只给白名单表示等价信息，不修改真实 BE，也不把共振当成新的机理步骤。

规则表不是所有可能化学态的完整目录。卡宾、特殊高价态、O2 自旋和过渡金属体系需要另行建模；“当前规则不支持”不能等同于“不存在”。

## 如何避免改变模型分数的含义

电子态检查只用于完整 `COMMIT`，不会检查并剪掉尚未完成的编辑前缀。原有动作集合、原有 COMMIT mask 和 softmax 保持不变；新增过滤发生在概率计算之后，不重新归一化剩余候选。

生成时的修复会实际更新 BE，再从源状态提取新的编辑序列。新序列必须仍在原 center top-K、canonical grammar 和 `max_edits` 范围内。符合条件后，由原模型 teacher forcing 重新计算整条编辑序列和 COMMIT 的概率，ranking head 也对新序列重新评分。不能评分的修复不会借用错误母候选的分数。

修复预算会限制召回；预算小并不代表没有其他正确解释。修复候选仍然是新搜索策略的输出，与旧策略相比，需要单独报告配置和耗时。

## 输出与恢复信息

`run.py predict` 的结果包含电子态配置和诊断，记录检查失败、修复、重评分及无法评分的计数。最多保存 32 个失败状态的稀疏 BE 快照（元素、映射、非键电子、键列表），超出数量单独计数。

`scripts/generate_synart_step_predictions.py` 使用不同的文件布局：主 JSONL 保留候选排名、SMILES、分数和原有评测字段；`<output-stem>.diagnostics.jsonl.gz` 保存 `electronic_diagnostics`、`mapped_smiles`、`edits`、`event_metadata` 等诊断；`<output>.run.json` 保存运行设置与完成状态。`--diagnostics-output` 可另指定旁文件。旧 electronic v1 结果可能把诊断直接嵌在主文件里，不要据此判断当前导出布局。

当前离线脚本处理 `candidates[].smiles`，不会把被拒绝的快照提升为预测候选。`input_error` 和空候选不伪装成 STOP 或成功完成的机理。

## 本地短测试

```bash
python -m pytest tests/test_electronic_state.py tests/test_repair_step_predictions.py tests/test_electronic_export.py tests/test_electronic_inference.py tests/test_beam_neural.py tests/test_generate_synart_step_predictions.py -q
```

这些测试不训练、不下载数据、不重算物理特征。推理测试需要已有 PyTorch；缺少时会明确跳过。真实 checkpoint 与 GPU 上的生成耗时、召回和准确率仍需在实际环境验收。

规则定义可对照 [RDKit 价态说明](https://www.rdkit.org/docs/RDKit_Book.html#valence-calculation-and-allowed-valences)、[臭氧结构](https://pubchem.ncbi.nlm.nih.gov/compound/24823) 和 [IUPAC 共振定义](https://goldbook.iupac.org/terms/view/08205)。RDKit sanitize 是必要的表示检查之一，不是量子化学基态判断。


已整理的实验结果见[模型卡](MODEL_CARD.md)。在线 electronic v1、离线 v3、原始模型及人工复核是不同结果，分别报告；Fukuyama 集参与了规则开发，不能将其改善直接称为独立泛化收益。GitHub 代码上传见[发布指南](RELEASING.md)；权重和结果的托管位置后续确定。
