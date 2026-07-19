# 实验记录与消融分析（EXPERIMENT LOG）

> 算法岗简历核心素材。每跑一组实验就填一行，并附 loss 曲线截图（wandb）。
>
> **运行环境（2026-07）**：Anaconda 环境 `llm`（Python 3.14.6），GPU: RTX 3060 12GB（驱动 CUDA 13.2），
> torch 2.13.0+cu130（GPU）、transformers 5.13.1、trl 1.8.0。命令前缀 `conda activate llm`。
> 安装与 API 变更见 `排错记录.md` 问题 15。

## 实验进度总览（截至 2026-07-19）

| 板块 | 实验 | 状态 | 核心结论 |
|------|------|------|----------|
| 〇 Baseline | 7B chat baseline（4-bit 贪心） | ✅ 已完成（已作废） | 35.37%，属格式惩罚下的假低值 |
| 〇 Baseline | 7B FIM baseline | ✅ 已完成 | **70.73% (116/164)**，真实能力锚点 |
| 一·1.1 | 7B SFT CodeAlpaca 学习曲线（ckpt 500/1000/1500） | ✅ 已完成 | 54.27%~57.93%，**单调下降 ~16.5pp** → 真实负迁移 |
| 一·E1–E4 | 超参消融模板 | ⬜ 未执行 | 硬件/时间受限，未跑 |
| 一·1.3.1 | 1.5B SFT Magicoder-FIM（8k，旧错误数据） | ✅ 已完成（负结果） | 39.63% → 23.17%，**退化 16.5pp** → 数据语义错位 |
| 一·1.3.1 | 1.5B SFT Magicoder-FIM（修正后 v2） | ⬜ 待做 | 问题 19 方案已设计，未重训 |
| 二 DPO | D1–D3 beta 消融 | ⬜ 未执行 | 早期探索运行未评测，不可信 |
| 三 TinyLLaMA | 85M 从零预训练 | ⬜ 未执行 | 脚本就绪，Windows spawn 问题未解 |
| 四 | GPT-4-as-judge 模板 | ✅ 模板就绪 | 未接入实际打分 |

> 判定口径：**所有"提升/退化"一律以 FIM 模式 + 修复后 `extract_body` 的评测为准**（见 `outputs/eval_summary_fim.txt` 与 `outputs/eval_summary_15b_fim.txt`），chat 模式数字与早期 FIM buggy 数字均不可作能力结论。

## 〇、Baseline（预微调，必须第一个填！这是"微调后提升"的对比锚点）

| 检查项 | 取值 |
|--------|------|
| 基座 | Qwen/Qwen2.5-Coder-7B-Instruct（4-bit NF4 量化 + 贪心解码） |
| 评测器 | `src/eval/score_code.py`（跨平台；**禁用官方 `evaluate-functional_correctness`，Windows 上 signal 超时失效导致 0.0 假象，见排错记录.md 问题 11） |
| HumanEval pass@1 | **35.37% (58/164)** |
| 生成设置 | chat template + repetition_penalty=1.1 + max_new_tokens=1024 |
| 日期 | 2026-07-15 |

> ⚠️ 重要：后续所有 SFT/DPO 的"提升"都相对这个 35.37%。**任何 >35.37% 的结果都证明训练有效**。
> ⚠️ **作废标注（与 1.1 一致）**：上一句"任何 >35.37% 都证明训练有效"已被 `排错记录.md` 问题 16 证伪。该 35.37% 是 **chat 模式**下测得且存在评测格式伪增益；按 baseline 输出干净度分组隔离后，SFT 在两边都格式正确的子集上反而 **低 6.2pp**。**所有"提升"判定一律以 FIM 模式重跑结果为准（见 `outputs/eval_summary_fim.txt`），重跑前本节数字不可作为能力结论。**
> 备注：35% 是 4-bit 量化+贪心下的合理 baseline（full-precision 约 65~73%，量化+贪心会掉点）。

## 一、SFT 消融（基座：Qwen2.5-Coder-7B-Instruct，数据：N 条代码指令）

| 实验 | rank | lr | epochs | 数据量 | 显存(GB) | HumanEval pass@1 | 备注 |
|------|------|----|--------|--------|----------|------------------|------|
| E1   | 16   | 2e-4 | 3     | 1k     | ~7.5     |                  | 基线 |
| E2   | 32   | 2e-4 | 3     | 1k     | ~8.2     |                  | rank 翻倍 |
| E3   | 16   | 5e-4 | 3     | 1k     | ~7.5     |                  | 高 lr |
| E4   | 16   | 2e-4 | 3     | 5k     | ~7.5     |                  | 数据 scaling |

> （E1–E4 为计划中的超参消融模板，**截至 2026-07-19 仍未执行**——硬件（单卡 3060 12GB）与时间优先投入主链实验 1.1 / 1.3.1；本次真实主结果见下方 1.1（7B）与 1.3.1（1.5B）。）

### 1.1 SFT 训练步数 → HumanEval pass@1 学习曲线（本次实测 main run）

> 硬件受限（RTX 3060 12GB 训练中途 OOM），SFT 仅训到 **1500 / 2502 步（≈60% 的 1 epoch）** 即停止。
> 为把"没训完"变成证据，对 500/1000/1500 三个 checkpoint 各跑一遍 HumanEval pass@1，得到收敛曲线。
> 配置（与 `sft_qlora.py` 一致）：rank=16, lora_alpha=16, lr=2e-4, 1 epoch on CodeAlpaca(20016), 4-bit NF4 QLoRA, effective batch=8, 贪心解码；评测器 `score_code.py`。

> ⚠️⚠️⚠️ **本节基于 chat 模式的旧结论（下表左侧对照）已全部作废！** 详见 `排错记录.md` 问题 16、问题 17。
> 真实结论以 **FIM 模式 + 修复后 `extract_body`** 的评测为准（见 `outputs/eval_summary_fim.txt`）：
> SFT 在 HumanEval 上**真实劣于 baseline 约 16.5pp，且随训练步数单调下降（越训越差）**。旧 chat 模式的"+12.8pp 有效"与旧 FIM 的"暴跌 33pp"都是假象（前者是格式伪增益、后者一半是评测缩进 bug）。
> 下面表格均为 FIM 修复后的真实数字，可作为能力结论使用。

| 检查点 | 训练步数 | epoch 进度 | pass@1 (FIM, 修复后) | Δ vs baseline(70.73%) | 说明 |
|--------|----------|-----------|----------------------|-----------------------|------|
| Baseline（无 adapter） | 0 | 0% | **70.73%** (116/164) | — | 真实能力锚点（4-bit 量化+贪心） |
| ckpt-500 | 500 | ~20% | 57.93% (95/164) | −12.8pp | SFT 最佳 checkpoint |
| ckpt-1000 | 1000 | ~40% | 54.88% (90/164) | −15.9pp | 继续退化 |
| ckpt-1500（=lora） | 1500 | ~60% | **54.27%** (89/164) | **−16.5pp** | 最差，越训越差 |

- 逐题明细：`outputs/code_samples_fim_baseline.jsonl.scored.jsonl` 等（注意是 `_fim` 后缀，且已用修复版 `extract_body` 处理）。
- 评测日期：2026-07-17（重跑 FIM + 修复 `extract_body` 缩进 bug 后）。

**结论（诚实版，取代旧 chat 结论）：**
1. **评测 bug 修掉后 SFT 真实水平是 54%，不是 35%/48%**——之前近一半"暴跌"是 `extract_body` 把 8 格函数体判成非法缩进的假象（`排错记录.md` 问题 17）。
2. 但即便修正评测，**SFT 仍真实劣于 baseline ~16.5pp，且 500→1000→1500 单调下降**。这是**真实负迁移 / 灾难性遗忘**：在强基座 Qwen2.5-Coder-7B 上用弱合成数据 CodeAlpaca 微调（且 chat 训练 / FIM 评测格式错位），模型"忘掉"了原生编码能力。
3. **请勿把这条曲线当"有效"证据写进简历。** 正确叙事是：「我定位出 SFT 在强基座上越训越差，根因是数据弱 + 学习率过高 + 格式错位，并设计了修复方案」（见 1.2）。这比报一个漂亮数字更显功底。

**学习曲线（pass@1 vs 训练步数，FIM 修复后真实值）：**

![SFT pass@1 学习曲线（FIM 真实值）](sft_learning_curve.svg)
*图 1：QLoRA-SFT 训练步数 → HumanEval pass@1（FIM 修复后）。红色虚线为 baseline 70.73%（最高）；SFT 三个 checkpoint 均低于基线且单调下降，ckpt-500(57.93%) 是 SFT 最佳点，1500 步最差(54.27%)。与早期 chat 模式画的上升曲线相反——那是无效结论。*

---

### 1.2 解决方案：如何修复「越训越差」

**根因三连**：① **数据太弱**（CodeAlpaca 合成数据对 Qwen2.5-Coder 这种强基座是"降质"输入）；② **学习率过高**（`lr=2e-4` 在强基座上直接触发灾难性遗忘）；③ **train/eval 格式错位**（chat 模板训练、FIM 评测，协议不匹配放大退化）。

按投入产出比排序的可执行方案：

| 优先级 | 方案 | 具体改动 | 预期效果 | 成本 | 状态 |
|---|---|---|---|---|---|
| **P0** | **降学习率 10×** | `sft_qlora.py` 中 `lr=2e-4 → 1e-5`，其余不变 | 直接缓解遗忘 | 改 1 行，需重训 | ✅ 已落地 |
| **P1** | **换高质量 SFT 数据** | 弃 CodeAlpaca，改用 **Magicoder-OSS-Instruct-75K** → FIM 格式 | 从源头消除负迁移 | 下载数据 + 重训 | ✅ 已落地 |
| **P2** | **train/eval 协议对齐** | 训练改用 FIM（completion）格式，与 `eval_code.py --mode fim` 同协议 | 消除格式错位放大效应 | 改数据构造脚本 | ✅ 已落地 |
| **P3** | **最优 checkpoint 早停** | 不再"用最后一步"，按 eval pass@1 选最佳；加 eval 回调提前停 | 即便仍略低于基线，也能止损在最小退化点 | 免费，改训练脚本 | ⬜ 待做 |
| **P4** | **数据回放 (replay)** | SFT batch 混入 10~20% 基座能力保持数据（如原始预训练代码 / MBPP） | 抗遗忘，保住 baseline 能力 | 需准备回放集 | ⬜ 待做 |

#### 1.2.1 已落地（2026-07-17）：P0 + P1 + P2

**数据**：新增 `src/data/build_fim_dataset.py`，把 `ise-uiuc/Magicoder-OSS-Instruct-75K`（problem/solution 字段）转成 FIM 文本
`<|fim_prefix|>{problem}<|fim_suffix|><|fim_middle|>{solution}`，并清洗 markdown 栅栏与 `int main`/`__main__` 等入口守卫，产出 `data/magicoder_oss_fim.jsonl`（**73,183 条**）。训练协议与 `eval_code.py --mode fim` 完全对齐（FIM token 顺序、空后缀一致）。

**训练**：`src/train/sft_qlora.py` 新增 `--protocol fim`（默认即 fim）+ `--data/--max_steps/--output_dir`，FIM 模式直接加载含 `text` 字段的 jsonl（跳过旧 `format_example`），学习率已降到 `1e-5`。

**冒烟验证通过**：6 步 + 200 样本子集上跑通——4-bit 量化加载正常、LoRA 40.3M 可训参数、FIM 模板训练 loss 收敛（~0.74）、adapter 正常保存；且 FIM 训练的 adapter 能被 `eval_code.py --mode fim` 正常评测（生成补全不报错）。

**使用命令**：
```bash
# 1) 构建 FIM 数据（一次性；全量 75K，约几分钟）
python src/data/build_fim_dataset.py --out data/magicoder_oss_fim.jsonl
#    小样本冒烟用：--limit 200 -> data/magicoder_oss_fim_sample.jsonl

# 2) 训练（FIM 协议，lr=1e-5，默认输出 outputs/sft_coder7b）
python src/train/sft_qlora.py --protocol fim
#    冒烟：--data data/magicoder_oss_fim_sample.jsonl --max_steps 6 --output_dir outputs/_smoke_fim

# 3) 评测（与训练同协议）
python src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora
python src/eval/score_code.py outputs/code_samples_fim_baseline.jsonl   # 先把 baseline 重跑一遍
```
> ⚠️ 重训前务必 `rmdir /s /q outputs\sft_coder7b`（旧 `lora`/`checkpoint-1500` 是高 lr 的 CodeAlpaca 产物，与 FIM 数据不兼容，会被续跑守卫拒绝）。
> 注：在 WorkBuddy 沙箱里 `SFTTrainer` 初始化会触发 accelerate `clear_environment` 的 Windows 环境块超限报错（见 `排错记录.md` 问题 18）；在自己 `llm` conda 环境直接跑一般无此问题，若遇到可用同款补丁或升级 accelerate。

**预期**：换数据 + FIM 对齐 + 降 lr 后，SFT 曲线应不再单调下降；重训完用 1.1 的 FIM 评测重填真实 pass@1，与 baseline 70.73% 比较。若仍劣于基线，再上 P3（早停选 ckpt）/ P4（回放）或换 Evol-Instruct 变体。

**快速子集训练（受硬件限制时缩短时间）**：加 `--max_samples N` 只取前 N 条（已固定 seed 确定性打乱，保代表性）。数据 73,183 条，1 epoch 有效 batch=8 时步数 ≈ N/8：

| --max_samples | 约训练步数 | 说明 |
|---|---|---|
| 8000  | ~1000 步 | 最快验证数据/协议是否 work |
| 16000 | ~2000 步 | 折中 |
| 24000 | ~3000 步 | 接近原 CodeAlpaca 训练量 |
| 75144 | ~9393 步 | 全量（默认值，不传该参数） |

```bash
# 例：用 16000 条快速跑（约 2000 步，远比全量 9393 步快）
python src/train/sft_qlora.py --protocol fim --max_samples 16000 --output_dir outputs/sft_magicoder_16k
```
> 子集训练时 checkpoint 步数按子集长度计算（已兼容续跑守卫）；要全量时直接省略 `--max_samples`。

**关键认知**：这条"越训越差"恰恰说明——对已经很强的基座模型，SFT 不是"训得越多越好"，而是**用对数据 + 用小学习率 + 选对 checkpoint** 的艺术。把它写进简历的"训练动力学理解"章节，比任何虚高分数都硬。

### 1.3 改用 1.5B 基座提速（2026-07-17，探针/快速验证）

**背景**：7B QLoRA 在 3060 上 16000 条需 ~8h，太慢。改用 **Qwen2.5-Coder-1.5B-Instruct** 作本次训练基座，先快速验证"Magicoder + FIM + lr=1e-5"这套新管线**是否不再退化**，再决定是否值得回到 7B 跑头条数字。

**速度（关键认知：4-bit 才是隐形速度税，不是 batch/GC）**：换模型只改"每步耗时"。每步算力 ∝ 参数量，7B→1.5B 为 **4.67×** 差。但**真正的瓶颈是 4-bit NF4 的逐层反量化**——每一步 forward/backward 都要把 NF4 权重解成 fp16 再乘，这个开销是**固定、与 batch 大小无关**的。所以单纯放大 `BATCH_SIZE`/关 `gradient_checkpointing` 几乎不提速（已实测：调过之后速度无变化）。
**正解：1.5B 在 3060 12GB 内可纯 bf16 LoRA，根本不需要 4-bit（`sft_qlora.py` 已加 `QUANTIZE=False` 开关，默认即关）**。去掉反量化税后通常 **2~4× 提速**，且 bf16 直接吃 tensor core。1.5B bf16 权重仅 ~3GB，bs=8 + 梯度检查点开着都稳在 ~6GB。
**辅助提速（次要，按需开）**：① 显存宽裕时 `gradient_checkpointing=False` 再快 ~30%；② `COMPILE=True` 走 `torch.compile` 再 squeeze 20~40%（老 torch/Windows 偶报错则关）；③ `dataloader_num_workers=2` 把 tokenization 丢给 worker，避免 CPU 饿死 GPU（Windows 卡死改回 0）；④ 想更猛可 `BATCH_SIZE=16`(GC 开着)把有效 batch 提到 16、步数减半，但改动训练动力学。

**质量代价（比直觉小）**：1.5B-Instruct 满精 HumanEval 报告 60~70%（独立 Q4K_M 实测 59.1%），4-bit 估 **~55~60%**；而本机 7B 4-bit 基线为 **68.9%**（1.1 节）。即 1.5B 比 7B 低约 **10~15pp**，仍属可信代码模型，SFT 学习曲线照样可画。**注意：1.1 节的 70.73% 基线仅适用于 7B，1.5B 必须重测自己的 FIM baseline，所有 Δ 相对它计算。**

**脚本改动**（`src/train/sft_qlora.py`）：
- `MODEL_NAME` 默认改为 `D:\hfcache\Qwen2.5-Coder-1.5B-Instruct`；
- 新增 `--model` 覆盖（换回 7B：`--model D:\hfcache\Qwen2.5-Coder-7B-Instruct`）；
- FIM 特殊 token 在 Qwen2.5 同族 tokenizer 下完全一致（共享词表），`eval_code.py --mode fim` 无需改动。

**训练命令**（需先下载 1.5B 到本地，见下）：
```bash
# 1) 首次下载 1.5B（用 ModelScope，国内免代理最稳；若已拉到 D:\hfcache 可跳过）
pip install modelscope
modelscope download --model Qwen/Qwen2.5-Coder-1.5B-Instruct --local_dir D:\hfcache\Qwen2.5-Coder-1.5B-Instruct

# 2) 重训前清掉旧的 7B/CodeAlpaca 产物（续跑守卫会拒不兼容配置）
rmdir /s /q outputs\sft_coder7b

# 3) 训练（1.5B + FIM + 16000 子集，纯 bf16 去反量化税后预计 ~15~30min）
python src/train/sft_qlora.py --protocol fim --max_samples 16000 --output_dir outputs/sft_15b_magicoder_16k

# 4) 评测前务必先重测 1.5B 的 FIM baseline（不能用 7B 的 68.9% 当锚点）
python src/eval/eval_code.py --mode fim --out outputs/code_samples_fim_baseline_15b.jsonl
python src/eval/score_code.py outputs/code_samples_fim_baseline_15b.jsonl
python src/eval/eval_code.py --mode fim --adapter outputs/sft_15b_magicoder_16k/lora
python src/eval/score_code.py outputs/code_samples_fim_ckpt_15b.jsonl
```

### 1.3.1 1.5B Magicoder-FIM 实测（8k 子集，旧错误 FIM 数据）—— ✅ 已完成（负结果）

> 这是把 P0+P1+P2 初步落地后跑出的**第一组 1.5B 实测**，但事后（问题 19）发现当时 `build_fim_dataset.py` 的 FIM 数据是**语义错位的错误版本**，故本节结果为"负结果"，仅证明"数据语义须与评测对齐"，**不可作为 1.5B SFT 能力结论**。

**配置**：基座 `Qwen2.5-Coder-1.5B-Instruct`，纯 bf16 LoRA（无 4-bit 反量化税），rank=16/alpha=16，lr=1e-5，1 epoch on Magicoder-OSS 转 FIM 数据**前 8000 条**，有效 batch=8，FIM 协议训练，贪心解码；评测 `eval_code.py --mode fim`。输出 `outputs/sft_15b_magicoder_8k`（checkpoint-500 / checkpoint-1000 / lora）。

**结果**（FIM 评测，见 `outputs/eval_summary_15b_fim.txt`）：

| 模型 | pass@1 | Δ vs 1.5B baseline(39.63%) | 说明 |
|------|--------|----------------------------|------|
| Baseline（无 adapter） | **39.63%** (65/164) | — | 1.5B 真实 FIM 基线（不能用 7B 的 70.73% 当锚点） |
| SFT ckpt-500 | 23.17% (38/164) | −16.5pp | 退化起点 |
| SFT final LoRA（=ckpt-1000） | 23.17% (38/164) | −16.5pp | **与 ckpt-500 完全相同** |

**训练指标**（1.5B 8k，修复前训练）：最终 train loss ≈ 0.63，token 准确率 ≈ 0.82，可训练参数 LoRA rank=16 全线性层注入。

**关键观察**：
1. **ckpt-500 与 final(ckpt-1000) 分数完全相同** —— 说明 step 500 已完成退化、之后训练完全无效（loss 仍降但 HumanEval 能力不再变化，典型"过拟合到错误分布"）。
2. **混淆矩阵**（base vs final，见 排错记录.md 问题 19）：base 做对的 65 题中 SFT 打破 32 题；base 没过的 99 题中 SFT 只救回 5 题 → 净 **−27 题真实负迁移**。
3. **根因**：`build_fim_dataset.py` 当时把 Magicoder 的 `problem`（自然语言指令）当 FIM prefix、`solution`（代码）当 middle，与评测"代码签名 → 函数体"的 prefix 语义错位；模型被拉向"按指令生成代码"，偏离评测要求的"续写函数体"。这是**分布错位**而非格式 bug。

**下游动作（待做）**：按 排错记录.md 问题 19 修正 `build_fim_dataset.py` 为 code-continuation FIM（对 `solution` 按 6:4 拆 prefix/middle，suffix 留空），重生成数据并重训 `outputs/sft_15b_magicoder_8k_v2`，再回填本表真实数字。


## 二、DPO 消融（beta 温度）

| 实验 | beta | lr | HumanEval pass@1 | 偏好满足度(人工/裁判) | 多样性 |
|------|------|----|------------------|----------------------|--------|
| D1   | 0.1  | 5e-5 |                  |                      |        |
| D2   | 0.05 | 5e-5 |                  |                      |        |
| D3   | 0.5  | 5e-5 |                  |                      |        |

**结论（2026-07-19）：** D1–D3 **均未执行**。
`outputs/dpo_coder7b` 存在一个 **2026-07-14 的早期探索性 DPO 运行**（checkpoint-1 + lora），但当时 trl API 尚未对齐、且未做任何评测，数字不可信、不计入实验结论。
DPO 应在 1.5B/7B SFT 修数据重训、拿到正收益的 SFT 基座后再做 beta 消融；当前优先级低于 P3/P4（早停/回放）。


## 三、TinyLLaMA 预训练

| 维度 | 取值 | 观察 |
|------|------|------|
| 参数量 | ~85M | |
| 词汇量 | 32000 | |
| 语料规模 | XX MB | |
| 最终 train loss | | |
| 困惑度 PPL | | |

**收敛分析（2026-07-19）：** ⬜ **未执行**。`src/pretrain_tiny.py` 已就绪，但 Windows spawn 会因 `raw.map(num_proc=2)` 重新 import 模块、且 `tokenize` 是嵌套函数无法 pickle（见 排错记录.md 附）；硬件与时间优先投入 SFT/DPO 主链，故暂缓。待解 spawn 问题后再跑。


## 四、GPT-4-as-judge 评分模板

```
请作为严谨的评测者，对模型回答打分（1-5）并给出理由：
[Instruction]: {instruction}
[Reference]: {reference}
[Prediction]: {prediction}
维度：正确性、相关性、完整性、流畅度
```

---

## 五、实验结果总览与根因分析（总结）

> 本节为对**已完成的全部训练/评测实验**的汇总与归因，可直接作为简历"训练动力学 / 评测协议设计 / 负迁移诊断"叙事的母稿。

### 5.1 已完成实验一览（FIM 公平评测，修复 `extract_body` 后）

| 基座 | 实验 | Baseline | 最佳 SFT | 最差 SFT | 结论 |
|------|------|----------|----------|----------|------|
| 7B（4-bit 贪心） | SFT on CodeAlpaca（高 lr=2e-4，chat 训练） | **70.73%** | 57.93%（ckpt-500） | 54.27%（ckpt-1500） | 单调↓ ~16.5pp，真实负迁移 |
| 1.5B（bf16 LoRA） | SFT on Magicoder-FIM（旧错误数据） | **39.63%** | 23.17%（ckpt-500） | 23.17%（final） | 退化 16.5pp，数据语义错位 |

> 注：7B chat baseline 35.37% 与早期 FIM buggy 数字（baseline 68.90% / ckpt1500 35.37%）均已作废，不可作能力结论。

### 5.2 核心结论

1. **两组实验都"越训越差"，但根因不同层次**：
   - 7B 是**真实能力退化**（负迁移 / 灾难性遗忘）：强基座 + 弱数据（CodeAlpaca）+ 高 lr（2e-4）+ train-chat/eval-FIM 格式错位，模型"忘掉"原生编码能力。
   - 1.5B 是**数据语义错位**：FIM prefix 用了自然语言指令而非代码，训练学"指令→代码"、评测要"签名→函数体"，分布不匹配导致退化（loss 照降、能力照掉）。
2. **评测协议决定结论真假**：chat 模式下的"+12.8pp"是格式伪增益（baseline 输出不干净被清洗）；早期 FIM 的"暴跌 33pp"一半是 `extract_body` 缩进 bug 假象。只有 FIM + 修复后评测给出的数字可信。
3. **强基座上 SFT 不是"训越多越好"**：用对数据 + 小学习率 + 选对 checkpoint 才是关键。

### 5.3 根因分析（可写进简历的三条硬核认知）

| 现象 | 根因 | 证据 | 修复方向 |
|------|------|------|----------|
| SFT 在 7B 上单调下降 | 弱数据 + 高 lr(2e-4) + 格式错位 → 灾难性遗忘 | 1.1 表 500>1000>1500 单调降；CLEAN 子集 SFT 反低 6.2pp（问题 16） | P0 降 lr→1e-5；P1 换 Magicoder；P2 train/eval 同协议 |
| 1.5B SFT 退化且 ckpt-500=final | FIM prefix 语义错位（NL 指令 vs 代码） | 混淆矩阵净 −27 题；问题 19 剖析 | code-continuation FIM（solution 拆 prefix/middle） |
| 评测分极端好/差 | ① Windows 官方打分器 signal 失效恒 0.0；② `extract_body` 缩进 bug | 问题 11、问题 17 | `score_code.py` 自研打分器；逐行减最小缩进 |
| 训练中途 OOM / 续跑空跑 | 长尾超长样本；有效 batch 变化触发 Trainer 误判已训完 | 问题 12、13、14 | 降 seq/开 grad_ckpt；`_check_resume_compatible` 守卫 |

### 5.4 待执行项（下一步）

- **P3 早停选 ckpt**：不再用最后一步，按 eval pass@1 选最佳 + eval 回调提前停（免费止损）。
- **P4 数据回放**：SFT batch 混入 10~20% 基座能力保持数据抗遗忘。
- **1.5B v2 重训**：用修正后 code-continuation FIM 数据重训 `outputs/sft_15b_magicoder_8k_v2`，回填 1.3.1 真实数字。
- **DPO / TinyLLaMA**：在 SFT 拿到正收益基座后做 beta 消融；解 Windows spawn 后跑 85M 预训练。
- **数据量校正**：`data/magicoder_oss_fim.jsonl` 实际 **73,183** 条（非 75,144），已据实修正。
