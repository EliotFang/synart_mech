# Synart 与 FlowER 的共同单步生成评估

这里测试的是：给模型一行反应的原料状态，生成下一步候选，检查答案是否位于前 5 名。每行独立计算，所以主族元素筛选破坏步骤连续性后，`test_clean.txt` 仍可以用于这项测试。这个结果不能代表完整机理生成成功率。

`run.py evaluate` 是 teacher-forced 验证，不能代替生成 Top-5。下面的接口不修改神经网络、训练行为或 checkpoint。

## 1. 检查共同输入

在 Synart 项目根目录运行。把示例路径改成自己的运行路径，不要写回公开仓库。

```bash
python scripts/evaluate_step_common.py \
  --gt data/test_clean.txt \
  --prepare-dir outputs/step_eval/input
```

这一步只使用 RDKit，不加载模型或计算特征。输入格式为 `原料SMILES>>下一状态SMILES|sequence_id`，多组分用 `.` 分开；FlowER 格式中夹在反应式和最后一个 sequence ID 之间的其他 `|` 注释字段也能读取。sequence ID 可以重复，不能用它单独关联结果。

输出文件：

| 文件 | 用途 |
|---|---|
| `sources.jsonl` | 原料 SMILES、原始行号、稳定 ID，不含答案 |
| `ground_truth.jsonl` | 独立答案和规范化结果 |
| `input_index.jsonl` | 有效输入的行号对应关系，**不是预测输出的行号对应关系** |
| `invalid_ground_truth.jsonl` | 不能解析的原始数据行 |
| `test_common.txt` | 过滤、整理后的可读文本，供检查 |
| `preflight.json` | 输入哈希、数量和检查范围 |

默认坏 GT 会报错。若希望两个模型共同排除坏 GT 并记录原因，准备和最终评分都加 `--invalid-gt record`。预检只保证文本和 RDKit 可解析，不保证 BE 规则、映射、显式 H、量化计算和各模型词表均支持。GT 合法但模型不支持的题仍进入分母。

空白行和 `#` 注释不算题目，但其他记录保留原文件物理行号。`row_id` 由原始物理行号和原始行文本哈希组成。

**后续 FlowER 的 `TEST_FILE` 和最终评分的 `--gt` 都继续用原始 `test_clean.txt`。** 不要换成 `test_common.txt` 后沿用原 ID，也不要改写或重排原始文件。

## 2. 生成 Synart 预测

### 使用已有源特征

复制 `sources.jsonl` 为 `sources.with_npz.jsonl`，按样本 ID 补上 `source_npz`。相对路径从这份 JSONL 所在目录解析，也支持当前机器的绝对路径；迁移部署优先使用相对路径。

以下只是字段示例，ID、SMILES、路径必须替换成真实对应记录：

```json
{"row_id":"原样保留生成的ID","gt_line_number":1,"sequence_id":"seq-1","source_smiles":"[O:1]([H:2])[H:3]","source_npz":"features/source.npz","temperature_kelvin":null}
```

不要把过滤后的预处理清单按行号直接拼接，应按保存的原始 ID 或明确的化学身份对应。脚本会核对原料与 NPZ 的 atom map、元素、立体标签及 BE；错配或缺失会产生错误记录，不会悄悄使用其他状态的特征。NPZ 不重算、不改写。

```bash
python scripts/generate_synart_step_predictions.py \
  --requests outputs/step_eval/input/sources.with_npz.jsonl \
  --checkpoint runs/example/best.pt \
  --device cuda --beam-width 5 \
  --output outputs/step_eval/synart.jsonl
```

每次批量导出现在产生三个文件：

- `--output`：主预测 JSONL，保留旧版评测所需字段（排名、候选 SMILES、分数等）；不含电子态/修复诊断；
- `<output-stem>.diagnostics.jsonl.gz`：完整诊断，包含 rejected snapshots、`atom_states` 和修复求解诊断；可用 `--diagnostics-output` 改名，`.gz` 后缀决定是否压缩；
- `<output>.run.json`：运行状态和元数据。

主预测文件不写 `electronic_diagnostics`、`edits`、`mapped_smiles`、`event_metadata`、`electronic_validation` 或 `electronic_constraints`。这些信息全部只写入诊断 sidecar；评测仍只读主预测文件。

模型只加载一次，每条只预测一个基元事件。输入只含 source 特征和温度条件，请求中的 target 字段不会传给模型。这个入口是顺序推理，不是训练 batch 或 DDP；不要用多个 rank 的 `torchrun` 包住它。

可调参数有 `--center-top-k`、`--edit-beam`、`--max-edits`、`--proposals-per-state`、`--ranking-weight`、`--max-expansions`，比较时应固定并报告。排序沿用现有 predictor 的分数，不按答案重排。`--beam-width 5` 默认最多提出 20 个事件，评分取最终返回序列的前 5 位，并不保证一定有 5 个有效产物。

`--max-atoms` 默认 256，包含显式 H；超限记录失败，仍计入分母。可在硬件允许时提高，不能暗中删除超限题目。温度未知填 `null` 或省略，不要填 0；已知温度使用 Kelvin。

### 只有原料 SMILES

只有显式加下面的选项才会计算源特征，需要原有 RDKit、xTB 和预处理环境；计算可能很慢：

```bash
python scripts/generate_synart_step_predictions.py \
  --requests outputs/step_eval/input/sources.jsonl \
  --checkpoint runs/example/best.pt --device cuda \
  --compute-source-features \
  --preprocess-config configs/preprocess.json \
  --source-cache-dir .cache/step_eval_source \
  --output outputs/step_eval/synart.jsonl
```

只计算原料，不计算 GT 产物或候选产物的三模态。显式 H 和缺失映射沿用现有 `prepare_source` 的单状态处理，不推断跨反应的原子对应。后端配置或量化运行错误仍中止，不把系统性失败伪装成模型未命中。

输出保留 ID、候选 SMILES 和分数，不重复存每个候选的完整 BE 矩阵。`synart.jsonl.run.json` 保存 checkpoint/请求哈希、参数、完成状态及错误数。`complete: false` 表示中断；即使 `complete: true`，也应检查 `input_error`，因为所有题都缺 NPZ 也可能正常写完错误记录。

## 3. 生成 FlowER 预测

原版 FlowER 会跳过解析失败行，旧预测文本没有原始 ID，不能只靠文件行数恢复对应关系。下面的生成器创建独立评估副本，不覆盖上游文件，也不修改模型。

```bash
python scripts/prepare_flower_step_eval.py \
  --flower-root /path/to/FlowER \
  --output /path/to/FlowER/eval_common.py
```

生成器检查上游相关源码版本，不匹配时明确报错；不要删除检查来强行运行。生成副本保留上游 MIT 许可。副本若在仓库外，运行时设置 `FLOWER_ROOT`。

在 FlowER 原有环境、已申请的 GPU 计算节点执行以下 Linux shell 命令：

```bash
export FLOWER_ROOT=/path/to/FlowER
export TEST_FILE=/path/to/data/test_clean.txt
export MODEL_PATH=/path/to/flower_checkpoints
export MODEL_NAME=checkpoint.pt
export RESULT_PATH=/path/to/outputs/flower_step_fresh

# settings.py 导入时必需；此处为示例，使用自己 FlowER 运行的配置。
export EMB_DIM=256
export SIGMA=0.15
export RBF_HIGH=12
export RBF_GAP=0.1

export NUM_GPUS_PER_NODE=1
export NUM_WORKERS=0
export SAMPLE_SIZE=64
export TEST_BATCH_SIZE=512

torchrun --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS_PER_NODE" \
  "$FLOWER_ROOT/eval_common.py"
```

实际模型结构和 flow 参数由 checkpoint 配置恢复，修改上述环境变量不等于更换架构。副本把 checkpoint 内旧的 `model_path` 改为本次运行目录，避免迁移机器后尝试创建旧目录。

多卡时让 `NUM_GPUS_PER_NODE` 与申请数一致。`TEST_BATCH_SIZE` 是原版 token 预算，不是固定分子数，至少应容纳最大一条记录的 source 和 target 长度之和。显存不足应减少批次或采样量，不能丢题。`SAMPLE_SIZE` 是每条输入的采样次数，不是 Top-K 的 K；请在报告中写清。

示例输出为 `$RESULT_PATH/test-64-checkpoint.common.jsonl`，文件名随采样数和 checkpoint 名变化。每条都有原始行号、输入文件 SHA256、状态和候选频次。错误占位可能写在正常结果前面，因此必须按 ID 关联，不能按输出行号配对。

这个副本继承原版 CUDA/NCCL 环境要求，不能据此宣称上游分布式推理支持 Windows CPU。共同评分和 Synart 包装脚本使用可迁移的 Python 路径处理，实际推理仍依赖各模型原有环境。

## 4. 计算共同 Top-5

把两份预测 JSONL 放到同一位置，在有 RDKit 的环境运行，不需要 GPU：

```bash
python scripts/evaluate_step_common.py \
  --gt data/test_clean.txt \
  --synart outputs/step_eval/synart.jsonl \
  --flower outputs/step_eval/test-64-checkpoint.common.jsonl \
  --k 5 --stereo ignore \
  --output outputs/step_eval/metrics.json \
  --per-row outputs/step_eval/per_row.jsonl
```

共同规则：

- `top1` 固定看第 1 位，`top5` 固定看前 5 位，`topk` 看 `--k` 指定范围。改成 `--k 10` 不会把 top5 偷换成 top10。
- 比较完整下一状态，去 atom map，统一独立 H 与括号 H 的表达，保留电荷、同位素和所有组分。不去盐、不只取最大分子、不合并互变异构体。
- 默认忽略立体化学。另跑 `--stereo preserve` 可作手性诊断，但应单独报告：当前 Synart 生成结构以连接关系为主，尚非完整新手性预测，FlowER 上游也已丢弃相关立体信息。
- Synart 保留生成顺序；FlowER 按采样频次降序，同频保持原顺序。无效、重复候选保留原排名位置，不让后面的候选晋级；明确标记不守恒的候选不能命中。
- 两模型共享合法 GT 分母。缺失预测、输入错误、空候选均计未命中。只有显式使用 `--invalid-gt record` 才共同排除坏 GT 并报告原因。
- 重复/未知 ID、ID 与元数据冲突、预测输入哈希与 GT 不一致均报错。无 ID 的旧 FlowER 输出默认拒绝按位置猜测。

FlowER 原版会先过滤无法转换或不守恒的采样，再汇总候选。这里的候选排名不是扩散采样序号。H/同位素规范化、固定分母及候选槽位规则也不能当成论文数字的逐项复现；请报告为“同一 test_clean 上的共同单步生成评估”，并同时报告搜索/采样预算。FlowER 日志中的 any-sample hit rate 不等于排序后的 Top-5。

除准确率，还应检查 `missing_predictions`、`failed_predictions`、`invalid_gt_rows`、`invalid_candidate_slots`、哈希和任务完成状态；逐题结果在 `per_row.jsonl`。中断后缺失行会计未命中，但这只是未完成结果，不应当作最终模型能力。

若旧预测确有生产端逐条写出的输出顺序索引，可加 `--flower-index` 或 `--synart-index`：每条带真实 `prediction_line_number` 和原 `row_id`，或标记 `index_scope: "prediction_output_order"`。准备阶段的 `input_index.jsonl` 不能代用。`--allow-positional` 只供人工确认完全同序、无跳行的旧结果，并会标为未验证位置配对，不推荐正式比较使用。

## 5. 错误处理、重跑与检查

`generate_synart_step_predictions.py` 默认在 source 预处理失败时中止（`--source-error-policy error`）。
批量评测如需“记录原因后跳过，而不是整批停止”，显式加：

```bash
--source-error-policy record
```

该模式只把 source 的 SMILES/映射/xTB/几何/特征生成失败写成 `status: "input_error"` 并继续；
模型执行、权重、设备、OOM、写盘等运行错误仍然中止。失败行保留在 JSONL 中，最终评分按固定分母计为未命中，不能悄悄删除。

Beam 搜索中，如果某个**候选状态**的特征生成失败，该候选不会被继续展开，但已经生成到该状态的 route 会保留为
`incomplete_routes`，`stop_reason = "feature_unavailable"`；不会因为一个候选失败而丢弃整题已经走过的路径。
根状态本身无法生成特征时仍会中止该题，因为没有可输出的模型路径。

Synart 单条 SMILES/NPZ 输入错误保留 ID 后继续；模型执行、权重、设备、OOM、写盘等运行错误仍中止。容错只加在新批量生成入口，原有单条 `predict`、训练和 teacher-forced 验证保持严格行为。

两个出口都要求新输出文件，不支持按已写行数恢复，避免跳行后恢复位置错误。中断后换新的输出路径重跑。拆分 Synart 请求时应保留原始稳定 ID，合并时检查重复；FlowER 副本直接绑定整份输入，不能把任意切分后新行号的结果拼回原 GT。

下面的接口测试不等同于真实 checkpoint/GPU 验收。已有实验汇总见[模型卡](MODEL_CARD.md)；迁移环境后仍应执行有界检查：

```bash
python -m pytest -q tests/test_evaluate_step_common.py \
  tests/test_step_evaluation_edges.py \
  tests/test_generate_synart_step_predictions.py \
  tests/test_prepare_flower_step_eval.py
```

正式提交前先用少量真实样本确认 NPZ、原子上限、权重加载和 FlowER 环境，再运行全量。mock 测试通过不代表实际 GPU 推理已经通过。


## 6. 发布结果的对应关系

整理好的权重和结果通过独立资产分发，目录为 `weights/`、`fukuyama50/`、`analysis_1000/`，不是源码仓库必需的数据目录。具体数字与哈希见[模型卡](MODEL_CARD.md)。

- 发布权重可用于单设备推理，但不是可续训的原始 checkpoint。生成参数仍需显式设置；`--max-edits` 默认 12，不会自动取历史训练上限 32，批量入口 `--max-atoms` 默认 256，不会自动取历史上限 654。
- 原始 Synart、在线 electronic v1 和后来的离线 v3 是三份不同结果。需要在线规则时在生成命令加 `--electronic-config configs/electronic_repair.json`；评分器不会自动修复结构。
- FlowER 原始结果的共同口径 Top-1 为 51/447；历史直接按存储顺序的摘要为 55/447。Top-5 都是 77/447。差异来自频次排序，不能混为模型变化。
- 人工 CSV 对每个模型只看前五个候选，接受主产物及合理质子化；当前标签为 Synart 112/447、FlowER 91/447，且 FlowER 来自旧修复输出。这不是 strict 全组分评测，也不是原始 FlowER 基线。
- 旧 FlowER 修复文件使用 `repaired_smiles` 等自定义字段，不能直接当作当前 common JSONL 输入；必须保留原 ID、候选槽位与频次对应后显式适配。不要将字段读取失败产生的零分当作模型表现。
- `.gz` 预测需要先解压为 JSONL 再交给当前共同评分器；保留原压缩包及校验和。缺少独立 GT 时不能只凭汇总文档声称完整复现。

修复规则开发使用了 Fukuyama 例题；应另用未参与规则开发的数据评估规则泛化。这个单步任务不报告完整机理或逆合成路线成功率。
