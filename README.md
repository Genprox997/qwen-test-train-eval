# LLM 微调与预训练研究项目（Ubuntu 22.04 + 单卡 RTX 4090 + 7B）

> 目标：面向 **算法研究 / 大模型算法岗** 的简历项目，覆盖「数据工程 → SFT 微调 → DPO 对齐 → 从零预训练 → 评估」完整链路。
> 硬件约束：单张 NVIDIA RTX 4090（24GB 显存），系统 **Ubuntu 22.04**。基座默认 **Qwen2.5-Coder-7B-Instruct（7B）**，
> 微调默认走 **bf16 LoRA**（24GB 足够把 7B 以 bf16 完整装下，省掉 4-bit 量化税、更快更准）。想跑更大基座或省显存时，把脚本里 `QUANTIZE` 改回 `True` 即退回 4-bit QLoRA。不依赖多卡。

---

## 1. 项目定位与亮点（写简历用）

- **旗舰实验 A —— 代码领域 QLoRA-SFT + DPO 对齐**
  - 在 Qwen2.5-Coder-7B-Instruct（代码专用基座）上用 4-bit QLoRA 做代码指令微调，再叠加 DPO 偏好对齐。
  - 体现能力：代码指令数据构建、参数高效微调、对齐训练、训练动力学理解。
- **旗舰实验 B —— TinyLLaMA 从零预训练（~85M）**
  - 自己训练 BPE tokenizer + 在自有语料上做 causal LM 预训练。
  - 体现能力： tokenizer 训练、数据管线、分布式训练原理（虽单卡，但代码可无缝扩展到多卡）、loss 收敛分析。
- **方法学亮点（算法岗加分）**
  - 全程 wandb 记录 loss / lr / grad_norm；
  - 提供 **消融实验模板**（rank、学习率、beta、数据规模）；
  - 代码评测用 **HumanEval pass@1（真实执行单元测试）**，并辅以 ROUGE / GPT-4-as-judge，附 case 对比。

---

## 2. 环境

> 目标运行环境：**Ubuntu 22.04**，单卡 **RTX 4090（24GB）**，Python 3.11，CUDA 12.x（驱动 ≥ 550）。
> 一条命令完成「建环境 → 装依赖 → 下模型 → 训练 → 评测」全流程（推荐）：

```bash
bash run.sh                 # 全流程：环境 + 模型 + SFT→DPO→合并 + HumanEval 评测
# 常用变体：
bash run.sh --skip-env      # 环境已装好，只跑 模型下载+训练+评测
bash run.sh --eval-only     # 只评测（用已有的 outputs/）
bash run.sh --experiments   # 跑消融实验 E1-E4(SFT) + D1-D3(DPO)，自动汇总到 experiments/RESULTS_SUMMARY.md
bash run.sh --experiments --only E1,D1  # 只跑指定实验
INSTALL_FLASH_ATTN=1 bash run.sh   # 顺带装 flash-attn，训练约提速 1.5~2x
bash train_Magicoder.sh --mode both   # Magicoder-Evol-Instruct-110K：FIM+Chat 训练与评测
```

`run.sh` 会：① 用 conda 或 venv 建环境、从 PyTorch CUDA 索引装 `torch`（**一定是带 CUDA 的轮子**，不会装成 CPU 版）；
② 用 ModelScope / HF 镜像下载 `Qwen2.5-Coder-7B-Instruct` 到 `./model`；③ 跑 SFT→DPO→合并；④ 跑基座 vs 微调后的 HumanEval pass@1。

`run.sh --experiments` 会在上述基础上自动跑 7 组消融实验（E1-E4 调 rank/lr/数据量，D1-D3 调 DPO beta），
每组独立输出目录 + 日志，跑完自动生成 `experiments/RESULTS_SUMMARY.md` 汇总报告。
也可用 `python experiments/summarize_results.py` 从日志重新生成报告（支持中途中断后恢复汇总）。

若你想手动装（不用 run.sh）：
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```
> ⚠️ **不要**用纯 `pip install torch`：PyPI 默认是 CPU 版，跑 bf16/LoRA 不会报错但训练会用 CPU（极慢），跑 4-bit 量化会直接报 `No GPU found`。
> ⚠️ TRL 已升到 1.x，训练脚本 API 有变动（`tokenizer=`→`processing_class=`、`SFTConfig` 用 `max_length`、`DPOConfig` 移除 `max_prompt_length`），详见 `排错记录.md` 的「问题 15」。
> 迁移到 Ubuntu/4090 的要点（bf16 LoRA、配置上调、去掉 Windows hack）见 `排错记录.md` 的「问题 16」。

---

## 3. 目录结构

```
{path}/
├── README.md
├── requirements.txt
├── run.sh                         # 主流程：环境+模型+SFT→DPO→合并+HumanEval 评测
├── train_Magicoder.sh       # Magicoder-Evol-Instruct-110K：FIM + Chat 训练/评测（统一入口）
├── data/
│   ├── code_instructions_sample.jsonl   # SFT 代码样例数据（Alpaca 格式）
│   ├── code_preferences_sample.jsonl    # DPO 代码偏好样例（prompt/chosen/rejected）
│   ├── code_Magicoder.jsonl         # Magicoder-Evol-Instruct-110K（约 11.1 万条，Alpaca 格式）
│   ├── code_Magicoder_fim.jsonl     # 上面转出的 FIM 训练数据（build_fim_dataset.py --local）
│   └── magicoder_oss_fim.jsonl          # Magicoder-OSS-Instruct-75K → FIM（主 SFT 默认训练数据）
├── src/
│   ├── data/
│   │   ├── build_instruction_dataset.py   # 领域文档 → 指令数据（模板 / Self-Instruct）
│   │   ├── build_preference_dataset.py     # 构造 chosen/rejected 偏好对
│   │   └── fetch_code_data.py             # 拉取 CodeAlpaca / Magicoder 等公开代码数据集
│   ├── train/
│   │   ├── sft_qlora.py            # 实验 A：QLoRA 指令微调
│   │   ├── dpo_qlora.py            # 实验 A：DPO 对齐
│   │   ├── pretrain_tiny.py        # 实验 B：TinyLLaMA 从零预训练
│   │   └── merge_lora.py           # 合并 LoRA 适配器到基座
│   └── eval/
│       ├── evaluate.py             # ROUGE + GPT-4-as-judge 评估（通用）
│       └── eval_code.py            # HumanEval pass@1 真实执行评测（代码专用）
├── outputs/                        # 训练产物（lora / merged / 日志）
└── experiments/
    ├── EXPERIMENT_LOG.md           # 消融实验记录模板
    ├── summarize_results.py        # 从日志提取 pass@1，生成 RESULTS_SUMMARY.md
    └── logs/                       # 各实验独立日志（--experiments 模式自动生成）
```

---

## 4. 快速开始（端到端跑通）

> 最简路径就是 `bash run.sh`（见上）。下面是把每一步拆开手动跑的命令。

### 实验 A：SFT → DPO（代码领域，bf16 LoRA，7B）
```bash
# 0) 准备基座模型（run.sh 会自动下；手动则用 modelscope / huggingface-cli 下到 ./model）
export MODEL_DIR=model
export MODEL=$MODEL_DIR/Qwen2.5-Coder-7B-Instruct

# 1) 准备 FIM 训练数据（Magicoder-OSS-Instruct-75K → FIM；data/ 下已有全量文件可跳过）
python src/data/build_fim_dataset.py --out data/magicoder_oss_fim.jsonl

# 2) LoRA 微调（默认 Qwen2.5-Coder-7B-Instruct，单卡 4090 24GB，bf16）
python src/train/sft_qlora.py --model $MODEL

# 3) DPO 对齐（偏好数据 data/code_preferences_sample.jsonl；换成你自己的）
python src/train/dpo_qlora.py --model $MODEL

# 4) 合并 LoRA 到基座 → outputs/merged
python src/train/merge_lora.py --base $MODEL

# 5) 代码评测：HumanEval pass@1（真实执行单元测试）
python src/eval/eval_code.py --mode fim --base $MODEL --out outputs/code_samples_base.jsonl   # 基座 baseline
python src/eval/score_code.py outputs/code_samples_base.jsonl
python src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora --out outputs/code_samples_sft.jsonl
python src/eval/score_code.py outputs/code_samples_sft.jsonl   # 微调后
```

> ⚠️ 评测打分一律用本项目自带的跨平台打分器 `src/eval/score_code.py`（subprocess + timeout），
> 不要用官方 `evaluate-function-correctness` / `evaluate_functional_correctness`：它在 **Windows** 上因 `SIGALRM` 超时机制缺失会恒输出 `pass@1=0.0`（见 `排错记录.md` 问题 11）。在 Linux 上官方工具可用，但 `score_code.py` 行为一致且更省心，统一用它即可。

### 实验 B：从零预训练
```bash
# 准备语料（每行一个文档），至少几十 MB 起步
python src/train/pretrain_tiny.py
```

### 实验 C：Magicoder 数据集工作流（下载 / 训练 / 评测）

> Magicoder 系列是本项目代码微调的主力数据源，含两份：
> - **Magicoder-OSS-Instruct-75K**（`ise-uiuc/Magicoder-OSS-Instruct-75K`，由真实 OSS 代码经 OSS-Instruct 合成，质量高于 CodeAlpaca）→ 转 **FIM** 协议，作为主 SFT 默认训练数据；
> - **Magicoder-Evol-Instruct-110K**（`ise-uiuc/Magicoder-Evol-Instruct-110K`，约 11.1 万条指令）→ 同时支持 **FIM 补全** 与 **Chat 指令** 两种模式训练，统一入口在 `train_Magicoder.sh`。
>
> 两步对齐原则（见 `排错记录.md` 问题 19/20）：FIM 训练文本与 HumanEval 评测的 `<|fim_prefix|>{签名+docstring}<|fim_suffix|><|fim_middle|>{函数体}` 结构严格一致，否则协议错配会越训越差。

#### C.1 下载 Magicoder 数据

```bash
# (a) 拉取 Magicoder-Evol-Instruct-110K → Alpaca(jsonl)，到 data/code_Magicoder.jsonl
#     脚本自动走 HF 国内镜像（HF_ENDPOINT=https://hf-mirror.com），无需翻墙
python src/data/fetch_code_data.py --name magicoder --out data/code_Magicoder.jsonl

# (b) 构建主 SFT 的 FIM 数据：直接从 HF 下载 Magicoder-OSS-Instruct-75K 并转 FIM
#     -> data/magicoder_oss_fim.jsonl（也可用 --local 吃本地 jsonl，免联网）
python src/data/build_fim_dataset.py --out data/magicoder_oss_fim.jsonl
# 免联网版本：直接把 (a) 的指令集转成 FIM（用于 codeinstr1 训练，见 C.2）
python src/data/build_fim_dataset.py --local data/code_Magicoder.jsonl --out data/code_Magicoder_fim.jsonl
```

> 数据文件已存在时上述命令可跳过。`build_fim_dataset.py` 会打印「Python 函数型(签名->体)」占比，用来确认与 HumanEval 评测的对齐程度。

#### C.2 训练（FIM 补全 & Chat 指令 两种模式）

**方式一（推荐，一键搞定两种模式）**：`train_Magicoder.sh` 已把 FIM 与 Chat 的训练+前后对比评测合并，默认 `--mode both` 两种都跑。

```bash
bash train_Magicoder.sh                 # FIM + Chat 都训练并各自评测对比
bash train_Magicoder.sh --mode fim      # 仅 FIM 补全模式（data/code_Magicoder_fim.jsonl）
bash train_Magicoder.sh --mode chat     # 仅 Chat 指令模式（data/code_Magicoder.jsonl）
# 快速验证可缩小子集；跳过环境/训练用原有开关
CODEINSTR1_FIM_MAX_SAMPLES=2000  bash train_Magicoder.sh --mode fim   # FIM 只取前 2000
CODEINSTR1_CHAT_MAX_SAMPLES=2000 bash train_Magicoder.sh --mode chat  # Chat 只取前 2000
bash train_Magicoder.sh --skip-env --force --mode both   # 跳过建环境，强制重训
```

**方式二（手动分步，等价于脚本内部动作）**：

```bash
export MODEL_DIR=model
export MODEL=$MODEL_DIR/Qwen2.5-Coder-7B-Instruct

# —— FIM 补全模式（协议与评测一致）——
python src/train/sft_qlora.py --model $MODEL \
  --data data/code_Magicoder_fim.jsonl --tag codeinstr1 --max_samples 0

# —— Chat 指令模式（改用 --protocol chat）——
python src/train/sft_qlora.py --model $MODEL --protocol chat \
  --data data/code_Magicoder.jsonl --tag codeinstr1_chat --max_samples 2000
```

> 主 SFT（实验 A）默认吃的 `data/magicoder_oss_fim.jsonl` 也是 Magicoder 来源，无需单独再跑；这里 C.2 是「用更大规模 Magicoder-Evol-Instruct-110K」的增强实验。

#### C.3 评测（HumanEval pass@1，前后对比）

```bash
# 基座 baseline（训练前）
python src/eval/eval_code.py --mode fim --base $MODEL --out outputs/code_samples_base.jsonl
python src/eval/score_code.py outputs/code_samples_base.jsonl

# FIM 模式微调后（基座 + outputs/sft_codeinstr1/lora）
python src/eval/eval_code.py --mode fim --base $MODEL --adapter outputs/sft_codeinstr1/lora \
  --out outputs/code_samples_codeinstr1.jsonl
python src/eval/score_code.py outputs/code_samples_codeinstr1.jsonl

# Chat 模式微调后（基座 + outputs/sft_codeinstr1_chat/lora，--mode chat）
python src/eval/eval_code.py --mode chat --base $MODEL --adapter outputs/sft_codeinstr1_chat/lora \
  --out outputs/code_samples_codeinstr1_chat.jsonl
python src/eval/score_code.py outputs/code_samples_codeinstr1_chat.jsonl
```

> 评测打分统一用 `src/eval/score_code.py`（跨平台，Windows/Linux 一致），不要用官方 `evaluate-function-correctness`（见 `排错记录.md` 问题 11）。
> 脚本运行后自动生成两份对照报告：`experiments/CODEINSTR1_COMPARE.md`（FIM 前后对比）与 `experiments/CODEINSTR1_CHAT_COMPARE.md`（Chat 前后对比）。

#### C.4 已知经验（来自 experiments/EXPERIMENT_LOG.md，调参参考）

- **E3（rank64 / 5k 数据）是 SFT 最优**：pass@1 = 74.39%（+1.83pp vs 基线 72.56%），LoRA 容量是最稳的提升项。
- **大规模 FIM 反而塌方**：默认全量 73k×1ep 仅 51.83%（−20.73pp）、30k×3ep 仅 56.10%（−16.46pp）—— 当前 `magicoder_oss_fim.jsonl` 质量随文件顺序退化，**不要按前缀大段截取或盲目扩量**，建议先 shuffle + 去重 + 质量过滤。
- **DPO 阶段无效**：自带的 `code_preferences_sample.jsonl` 规模/区分度不足，导致 rewards 恒为 0、参数零移动（loss=ln2）；需重建「可运行且简洁=chosen、报错/冗余=rejected」的偏好集后重跑。
- **Chat 模式比 FIM 更易遗忘**：小样本 Chat LoRA 把模型分布拉偏，需全量训练或更保守 lr / FIM 主干混合多任务来缓解。

---

## 5. 消融实验

> **一键自动跑**：`bash run.sh --experiments` 自动完成以下全部实验 + 评测 + 汇总。
> 结果写入 `experiments/RESULTS_SUMMARY.md`，各实验日志在 `experiments/logs/`。

### SFT 消融（E1-E4）

| 实验 | rank | lr | epochs | 数据量 | 说明 |
|------|------|----|--------|--------|------|
| E1   | 16   | 2e-4 | 3     | 1k     | 基线 |
| E2   | 32   | 2e-4 | 3     | 1k     | rank 翻倍 |
| E3   | 16   | 5e-4 | 3     | 1k     | 高 lr |
| E4   | 16   | 2e-4 | 3     | 5k     | 数据 scaling |

### DPO 消融（D1-D3，基于 E1 merged 模型）

| 实验 | beta | lr | 说明 |
|------|------|----|------|
| D1   | 0.1  | 5e-5 | 标准 beta |
| D2   | 0.05 | 5e-5 | 低 beta（更保守） |
| D3   | 0.5  | 5e-5 | 高 beta（更激进） |

### 其他可扩展维度

| 维度 | 取值 | 观测指标 |
|------|------|----------|
| LoRA rank | 8 / 16 / 32 / 64 | 显存、收敛速度、下游指标 |
| 学习率 | 1e-4 / 2e-4 / 5e-4 | loss 曲线、过拟合 |
| DPO beta | 0.05 / 0.1 / 0.5 | 偏好满足度 vs 多样性 |
| 数据规模 | 1k / 5k / 20k | Scaling 趋势 |
| 4-bit vs 8-bit | nf4 / fp8 | 精度损失量化 |


---

## 6. 给简历的一句话描述（参考）

> 在单卡 RTX 3060（12GB）上，基于 QLoRA 对 Qwen2.5-Coder-7B 进行代码指令微调与 DPO 偏好对齐，并从零预训练一个 85M TinyLLaMA（含自训 BPE tokenizer）；在 HumanEval 上以 pass@1 量化代码生成能力，通过消融实验系统分析 rank / 学习率 / beta 对收敛与对齐质量的影响。

---

## 7. 下一步可扩展（体现深度）

- 长上下文：RoPE NTK-aware / YaRN 扩展位置编码；
- 推理优化：AWQ/GPTQ 量化 + vLLM 部署；
- 继续预训练（CPT）：在领域语料上做增量预训练再 SFT。
