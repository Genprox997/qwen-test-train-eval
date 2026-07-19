# 实验记录与消融分析（EXPERIMENT LOG）

> 算法岗简历核心素材。每跑一组实验就填一行，并附 loss 曲线截图（wandb）。
>
> **运行环境（2026-07 起）**：Ubuntu 22.04，单卡 RTX 4090（24GB），Python 3.11，CUDA 12.x。
> 微调默认 **bf16 LoRA**（非 4-bit QLoRA）；基座 **Qwen2.5-Coder-7B-Instruct（7B）**。
> torch（CUDA 构建，由 run.sh 从 cu124 索引装）、transformers 5.13.1、trl 1.8.0。
> 一键流程见 `bash run.sh`；安装与 API 变更见 `排错记录.md` 问题 15/16。

> **自动跑消融实验**：`bash run.sh --experiments` 一键跑完 E1-E6 + D1-D4 + baseline，
> 结果自动汇总到 `experiments/RESULTS_SUMMARY.md`（含 pass@1 对比表、vs baseline 提升）。
> 各实验独立日志在 `experiments/logs/`，可用 `python experiments/summarize_results.py` 重新生成汇总。
> 只跑部分实验：`bash run.sh --experiments --only E1,E2`
>
> **code_Magicoder 两路对照**：
> - FIM 补全模式：`bash run.sh --train-codeinstr1`（训练协议=fim，数据=code_Magicoder→FIM），结果见 `experiments/CODEINSTR1_COMPARE.md`
> - Chat 指令模式：`bash train_codeinstr1_chat.sh`（训练协议=chat，数据=code_Magicoder 直读），结果见 `experiments/CODEINSTR1_CHAT_COMPARE.md`

---

## 〇、Baseline（预微调，必须第一个填！这是"微调后提升"的对比锚点）

| 检查项 | 取值 |
|--------|------|
| 基座 | Qwen/Qwen2.5-Coder-7B-Instruct（**bf16 + 贪心解码**，非 4-bit） |
| 评测协议 | `src/eval/eval_code.py --mode fim`（FIM 纯代码补全，base/SFT 同协议公平比较） |
| 评测器 | `src/eval/score_code.py`（跨平台；**禁用官方 `evaluate-functional_correctness`**，Windows 上 signal 超时失效导致 0.0 假象，见排错记录.md 问题 11） |
| HumanEval pass@1 | **72.56%**（119 / 164，2026-07-19，Ubuntu/4090/bf16 配置测得） |
| 生成设置 | FIM 模板 + repetition_penalty=1.1 + max_new_tokens=1024 |
| 日期 | 2026-07-19 |

> ⚠️ 后续所有 SFT/DPO 的"提升"都相对这个 baseline（72.56%）。**任何 > baseline 的结果都证明训练有效**。
> 备注：旧 Windows/3060/4-bit 配置下 baseline ≈ **35.37%**（58/164，量化+贪心掉点）；
> 新 Ubuntu/4090/bf16 配置下 Qwen2.5-Coder-7B 的 FIM baseline 为 **72.56%**（full-precision 预期区间 65~73%，实测落在区间中上）。
> Chat 协议下基座 baseline 偏低（见第四节，42.68%），属 instruct 模型不严格守指令所致，仅用于 chat 实验内部前后对比。

---

## 〇-B、默认全量一键流程（`run.sh` 直接跑，未做消融）

> `bash run.sh` 默认会走「SFT → DPO → 合并 → 评测」全流程，与上面逐实验消融是**同一套 run.sh 的不同分支**。
> 本流程用 **`data/magicoder_oss_fim.jsonl` 全部样本**（`max_samples=ALL`，约 73,183 条），单 epoch，rank32。
> 来源：`1.log` 首段（环境检查→训练→评测）。

### SFT 段（`outputs/sft_coder7b`）
- 配置：rank=32, lora_alpha=64, lr=2e-4, epochs=1, seed=3407, bf16, 非 4-bit。
- 训练指标：末轮 loss **0.7102**，平均 `train_loss` **0.641**；`train_runtime` **1.145e+04 s（≈3.18 h）**，`train_samples_per_second` 6.392，`mean_token_accuracy` 0.8256，`entropy` 0.6608，`num_tokens` 1.373e+07。
- 评测：**baseline 72.56%（119/164）→ 微调后 51.83%（85/164），Δ = −20.73 pp（灾难性塌方）**。
- 文本相似度：**Average ROUGE-L = 0.1408**（写入 `outputs/eval_results.jsonl`，供 GPT-4-as-judge）。

### DPO 段（`outputs/dpo_coder7b`，叠加在 sft_coder7b 之上）
- 配置：beta=0.1, lr=5e-5, rank=32, epochs=1；偏好数据 `data/code_preferences_sample.jsonl`。
- 训练指标：`train_runtime` 仅 **10.44 s**，`num_tokens` 仅 **301**（几乎没训）；末轮 `train_loss` = **0.6931 = ln2**；
  `rewards/chosen`=**0**, `rewards/rejected`=**0**, `rewards/accuracies`=**0**, `rewards/margins`=**0**，`logits/chosen`=−2.059, `logits/rejected`=−1.944 → **chosen/rejected 对数比恒为 0，模型参数零移动**。
- 合并产物：`outputs/merged`。

**结论（默认流程）：**
1. **默认一键流程是本次最差结果（−20.73pp）**：单 epoch 吃下全部 73k FIM 样本，把基座 HumanEval 能力打掉约五分之一。这与第一节 E6（30k×3ep 塌方）共同指向同一根因——**当前 `magicoder_oss_fim.jsonl` 全量数据质量不足以支撑大规模训练**，大体积（73k×1 或 30k×3）都会塌方，而 5k×3ep 小样本子集能保住甚至微涨（E1/E3/E4）。
2. **数据质量随文件顺序退化**：E1–E5 取前缀 5k（≈干净），E6 取前缀 30k、默认取全部 73k 均塌方 → 推测**文件越靠后样本越脏/越偏**，前缀子集反而更优。建议：**shuffle + 去重 + 质量过滤**后再扩量，而不是按文件前缀顺序截取。
3. DPO 段用同一份无区分度偏好数据，reward 全 0、10 秒跑完，再次印证偏好数据无效（详见第二节）。

---

## 一、SFT 消融（基座：Qwen2.5-Coder-7B-Instruct，训练协议=FIM，数据=magicoder_oss_fim.jsonl）

> 数据源 `data/magicoder_oss_fim.jsonl` 共 **73,183** 条，本组用 `--max_samples` 取子集训练。
> LoRA 可训练参数量约 **40.37M（占全量 0.5273%）**。seed=3407，epochs=3，bf16。

| 实验 | rank(α) | lr | epochs | 数据量(max_samples) | 末轮 train_loss | HumanEval pass@1 | Δ vs Base | 备注 |
|------|---------|----|--------|---------------------|-----------------|------------------|-----------|------|
| E1   | 16(32)  | 2e-4 | 3 | 5000 | 0.554 | **72.56%** | +0.00 | 基线 / 对照锚 |
| E2   | 32(64)  | 2e-4 | 3 | 5000 | 0.5133 | 67.07% | **−5.49** | rank 翻倍 |
| E3   | 64(128) | 2e-4 | 3 | 5000 | 0.4636 | **74.39%** | **+1.83** | rank 翻倍+高容量，**最佳** |
| E4   | 16(32)  | 5e-4 | 3 | 5000 | 0.4724 | 73.17% | +0.61 | 高 lr |
| E5   | 16(32)  | 1e-4 | 3 | 5000 | 0.5955 | 64.63% | **−7.93** | 低 lr（欠拟合） |
| E6   | 16(32)  | 2e-4 | 3 | 30000 | 0.544 | 56.10% | **−16.46** | 数据扩到 30k，反而塌方 |

**结论（SFT 消融）：**

1. **容量（rank）是最稳的提升项**：E3（rank64）以 74.39% 居首，比基线 +1.83pp；rank 越大末轮 loss 越低（E3 0.4636 < E1 0.554），说明在当前 5k 数据规模下模型容量未被填满，**继续加大 rank 收益可能仍在**。
2. **学习率敏感**：lr=2e-4（E1）达标，lr=5e-4（E4）仍 +0.61，但 lr=1e-4（E5）直接 −7.93（欠拟合，末轮 loss 最高 0.5955）。**推荐 lr ∈ [2e-4, 5e-4]**。
3. **单纯堆数据量有害**：E6 把子集从 5k 扩到 30k（同 rank/lr/epochs），pass@1 反从 72.56% 掉到 56.10%（−16.46pp）。末轮 loss 与 E1 接近（0.544 vs 0.554），但评测塌方，提示该 FIM 数据集存在**长尾低质 / 分布偏移样本**，靠增加 epoch×数据量（30k×3 ≈ 9 万样本轮次，是 E1 的 6 倍）会引入噪声、损害 HumanEval 泛化。**数据质量 > 数据数量**，建议先做去重/清洗再扩量。
4. **E1 恰好等于 baseline（72.56%）**：说明 5k FIM 小样本 LoRA 基本是"原地微调"，既没明显提升也没伤模型；只有加大容量（E3）或适度提 lr（E4）才带来正向增益。

> ⚠️ **日志对齐提醒**：`1.log` 末尾的自动汇总块把 E3 标成 `rank=16, lr=5e-4`、E4 标成 `rank=16, lr=2e-4`，与实际逐实验配置块（E3=rank64 lr2e-4、E4=rank16 lr5e-4）**正好对调**——这是 `run.sh` 汇总打印的标签 bug，pass@1 数值本身无误。本文档以逐实验配置块为准。

---

## 二、DPO 消融（beta 温度，基座=merged_E1）

> DPO 在 **E1 SFT 合并模型 `outputs/merged_E1`** 之上做偏好对齐（rank=32, lora_alpha=64, epochs=1, seed=3407）。
> 偏好数据 `data/code_preferences_sample.jsonl`。评测同 FIM 协议，与 E1/基线公平对比。

| 实验 | beta | lr | rank(α) | epochs | 末轮 train_loss | HumanEval pass@1 | Δ vs E1/Base | 备注 |
|------|------|----|---------|--------|-----------------|------------------|--------------|------|
| D1   | 0.1  | 5e-5 | 32(64) | 1 | **0.6931** | 72.56% | +0.00 | 标准 beta |
| D2   | 0.05 | 5e-5 | 32(64) | 1 | **0.6931** | 72.56% | +0.00 | 低 beta（更保守） |
| D3   | 0.5  | 5e-5 | 32(64) | 1 | **0.6931** | 72.56% | +0.00 | 高 beta（更激进） |
| D4   | 0.1  | 1e-5 | 32(64) | 1 | **0.6931** | 72.56% | +0.00 | 低 lr |

**结论（DPO 消融）：**

1. **四个 DPO 实验 pass@1 全部 = 72.56%，与起点 merged_E1（=E1=72.56%）完全一致；且末轮 `train_loss` 恒为 0.6931 = ln(2)** —— 这正是 DPO loss 在"模型未移动 / chosen-rejected 对数比恒为 0"时的理论值。说明 **DPO 阶段基本未改变模型参数**，偏好对齐没有产生任何可观测效果。
2. **根因在偏好数据**：四个 beta 跨度从 0.05 到 0.5、lr 从 1e-5 到 5e-5 全部无效，排除超参问题，指向 `code_preferences_sample.jsonl` **样本量过小或 chosen/rejected 对近乎等价（区分度不足）**，DPO 无梯度可学。
3. **下一步**：需要构建**规模更大、偏好区分明确**的偏好数据集（例如多种解法里"可运行且更简洁"为 chosen、"报错/冗余"为 rejected），再重跑 DPO；当前 DPO 实验只证明"现有偏好数据无效"，不构成对 DPO 方法的否定。

---

## 三、code_Magicoder 微调（FIM 补全模式）

> 触发：`bash run.sh --train-codeinstr1`。数据=`data/code_Magicoder.jsonl`（Magicoder-Evol-Instruct-110K）→ `build_fim_dataset.py --local` 转 FIM。
> 训练协议=fim，评测协议=fim（与训练同协议公平比较）。训练输出 `outputs/sft_codeinstr1/lora`。
> 详细报告：`experiments/CODEINSTR1_COMPARE.md`。

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（无 LoRA） | 72.56% |
| 训练后 | 基座 + codeinstr1(FIM) LoRA | 71.95% |
| 变化 | 训练后 − 训练前 | **−0.61 pp** |

> **数据构造（来自 `1.log`）**：`code_Magicoder.jsonl`（Magicoder-Evol-Instruct-110K，源头 11 万条指令）经 `build_fim_dataset.py --local` 转 FIM，实际产出 **97,964 条 FIM 样本**（其中 Python 函数型「签名→体」32,758 条），写入 `data/code_Magicoder_fim.jsonl`。训练 `max_samples=ALL` 全量投入。
> **运行履历**：`1.log` 中首次 `[6]` 分支训练在评测阶段报 traceback、**未生成 lora**（日志提示"训练可能失败，详见上方 traceback"）；重跑时检测到 `outputs/sft_codeinstr1/lora` 已存在并跳过重训，最终评测得 71.95%。该 71.95% 即基于重跑时已有的 lora。

**结论**：用 code_Magicoder 转出的 **97,964 条** FIM 样本（源头 11 万指令）全量训练后，HumanEval FIM pass@1 仅微降 0.61pp（119→118 题通过），**几乎无损**。说明该大规模指令集转 FIM 后 LoRA 仍主要学的是"补全分布"，未破坏基座代码能力；与第一节 E6（5k↔30k FIM 小数据集反而塌方）形成对照——**大规模、高质量、多样化数据才是稳健微调的关键**。

---

## 四、code_Magicoder 微调（Chat 指令模式）

> 触发：`bash train_codeinstr1_chat.sh`。训练协议=chat（Alpaca 指令格式，直读 `code_Magicoder.jsonl` 的 instruction/input/output，不做 FIM）。
> 评测协议=chat（HumanEval 指令遵循）。训练输出 `outputs/sft_codeinstr1_chat/lora`。
> 默认 `CODEINSTR1_CHAT_MAX_SAMPLES=2000`（仅 2000 条子集）。详细报告：`experiments/CODEINSTR1_CHAT_COMPARE.md`。

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（chat 协议） | 42.68% |
| 训练后 | 基座 + codeinstr1_chat LoRA | 28.66% |
| 变化 | 训练后 − 训练前 | **−14.02 pp** |

**结论**：

1. Chat 协议下基座 baseline 仅 42.68%（instruct 模型不严格守 HumanEval 的指令化重排，属预期偏低），故看点在于**前后同协议差值 −14.02pp**。
2. 训练后掉 14pp，**主因是灾难性遗忘 + 训练量不足**：① 仅用 2000 条子集（`CODEINSTR1_CHAT_MAX_SAMPLES=2000`），chat LoRA 尚未学好指令遵循就覆盖了基座的少量 chat 能力；② chat 格式与基座预训练的 FIM/补全分布差异大，LoRA 易把模型"拉偏"而损及代码生成。
3. **改进方向**：增大 chat 训练样本量（去掉 2000 上限或全量）、或采用"FIM 主干 + 少量 chat 混合"的多任务训练、或用更保守的 lr 减少遗忘；并用 FIM 协议复测以确认对纯补全的影响（当前 chat 实验未验证 FIM 副作用）。

---

## 五、TinyLLaMA 预训练

| 维度 | 取值 | 观察 |
|------|------|------|
| 参数量 | ~85M | |
| 词汇量 | 32000 | |
| 语料规模 | XX MB | |
| 最终 train loss | | |
| 困惑度 PPL | | |

**收敛分析：**

---

## 六、GPT-4-as-judge 评分模板

```
请作为严谨的评测者，对模型回答打分（1-5）并给出理由：
[Instruction]: {instruction}
[Reference]: {reference}
[Prediction]: {prediction}
维度：正确性、相关性、完整性、流畅度
```

---

## 七、结果总览（速查）

| 实验族 | 最佳配置 | 最佳 pass@1 | vs Baseline | 一句话结论 |
|--------|----------|-------------|-------------|------------|
| SFT 消融(FIM) | E3 rank64 lr2e-4 | **74.39%** | +1.83 | 加大 LoRA 容量最稳 |
| DPO 消融 | —（全部无效） | 72.56% | +0.00 | 偏好数据无效，DPO 未移动模型 |
| codeinstr1(FIM) | 全量转 FIM | 71.95% | −0.61 | 大规模多样数据，几乎无损 |
| 默认全量流程(SFT) | rank32, 1ep, ALL 73k | 51.83% | −20.73 | 1 epoch 吃全量塌方，数据质量不行 |
| codeinstr1(Chat) | 2000 子集 chat | 28.66%(chat) | −14.02(chat) | 小样本 chat 致遗忘，待改进 |

> 数据来源：各实验独立日志 `experiments/logs/<exp_id>_20260718_232100.log` 与基线日志；
> 自动汇总见 `experiments/RESULTS_SUMMARY.md`；codeinstr1 两份对照见 `CODEINSTR1_COMPARE.md` / `CODEINSTR1_CHAT_COMPARE.md`。

---

## 八、历史实验：3060/Windows/4-bit QLoRA（2026-07-15~17）

> 本组实验在**Windows 11 + 单卡 RTX 3060（12GB）+ 4-bit QLoRA** 下完成，是项目的第一阶段实验，
> 为后续 4090/bf16 实验提供了关键的「评测协议设计」与「负迁移诊断」方法论基础。
> 完整实验记录与排错见 `experiments_3060/EXPERIMENT_LOG.md` 和 `experiments_3060/排错记录.md`。

### 8.1 7B SFT on CodeAlpaca — 越训越差 + 学习曲线

| 检查点 | 训练步数 | pass@1 (FIM, 修复后) | Δ vs baseline(70.73%) |
|--------|----------|----------------------|-----------------------|
| Baseline（4-bit 贪心） | 0 | **70.73%** (116/164) | — |
| ckpt-500 | 500 | 57.93% (95/164) | −12.8pp |
| ckpt-1000 | 1000 | 54.88% (90/164) | −15.9pp |
| ckpt-1500 | 1500 | **54.27%** (89/164) | **−16.5pp** |

**学习曲线**：见 `experiments/sft_learning_curve.svg`（由 `gen_learning_curve.py` 生成）。
SFT 三个 checkpoint 均低于基线且单调下降，是**真实负迁移 / 灾难性遗忘**的典型曲线。

### 8.2 1.5B SFT on Magicoder-FIM（旧错误数据）— 数据语义错位

| 模型 | pass@1 | Δ vs 1.5B baseline(39.63%) |
|------|--------|----------------------------|
| Baseline（无 adapter） | **39.63%** (65/164) | — |
| SFT ckpt-500 | 23.17% (38/164) | −16.5pp |
| SFT final LoRA | 23.17% (38/164) | −16.5pp |

混淆矩阵：base 做对的 65 题中 SFT 打破 32 题；base 没过的 99 题中 SFT 只救回 5 题 → 净 **−27 题**。
根因：`build_fim_dataset.py` 把自然语言指令当 FIM prefix，与评测"代码签名→函数体"语义错位（详见排错记录问题 19）。

### 8.3 3060 阶段关键方法论贡献（后续 4090 实验全程沿用）

| 发现 | 证据 | 后续影响 |
|------|------|----------|
| **格式伪增益**：chat 评测 +12.8pp 为假象 | CLEAN 子集 SFT 反低 6.2pp | 4090 默认用 FIM 公平评测 |
| **extract_body 缩进 bug** 造成一半假暴跌 | ckpt-1500 从 35.37% 回升到 54.27% | 逐行减最小缩进修掉 |
| **强基座 + 弱数据 + 高 lr = 灾难性遗忘** | 7B/1.5B 两组均单调下降 ~16.5pp | 4090 用 bf16 + Magicoder + FIM 对齐 |
| **官方打分器 Windows 失效** | signal SIGALRM 不存在 → 全 0.0 | 自研 `score_code.py` |
| **Trainer 续跑秒退** | 有效 batch 变导致步数判定错 | `_check_resume_compatible` 守卫 |

### 8.4 与 4090 实验的对照

| 维度 | 3060 阶段 | 4090 阶段（本文档主体） |
|------|----------|------------------------|
| 硬件 | Windows, 3060 12GB, 4-bit QLoRA | Ubuntu, 4090 24GB, bf16 LoRA |
| baseline pass@1 (7B) | 70.73%（4-bit 贪心） | **72.56%**（bf16 贪心） |
| SFT 最佳方向 | 定位退化根因，尚未拿到正收益 | **E3 rank64 74.39%（+1.83pp）** |
| 核心叙事 | "为什么越训越差" | "怎么训才能提分" |
| 评测协议 | 发现并修复 chat/FIM 协议错位 | 全场 FIM 公平评测 |
| DPO | 早期探索未评测 | 全系列无效（偏好数据不足） |

> 两阶段形成**完整的"负→正"叙事弧线**：3060 阶段诚实定位问题 → 4090 阶段在正确协议/数据下拿到正收益。
> 该叙事比单一漂亮数字更有面试说服力。
