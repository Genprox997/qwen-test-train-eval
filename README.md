# LLM 微调与预训练研究项目（单卡 RTX 3060 可复现）

> 目标：面向 **算法研究 / 大模型算法岗** 的简历项目，覆盖「数据工程 → SFT 微调 → DPO 对齐 → 从零预训练 → 评估」完整研发链路（DPO 对齐与 TinyLLaMA 预训练当前为**规划 / 待执行**状态，已完成的 SFT + FIM 评测见 `experiments/EXPERIMENT_LOG.md`）。
> 硬件约束：单张 NVIDIA RTX 3060（12GB 显存），不依赖多卡。7B 走 **4-bit QLoRA**；1.5B 走**纯 bf16 LoRA**（默认，避开 4-bit 反量化税、显存内可纯 bf16）。

---

## 1. 项目定位与亮点（写简历用）

- **旗舰实验 A —— 代码领域 QLoRA/LoRA-SFT（✅ 已完成） + DPO 对齐（⬜ 待执行）**
  - ✅ SFT：在 Qwen2.5-Coder-7B / 1.5B 上用 4-bit QLoRA / bf16 LoRA 做代码指令微调，并配合 FIM 公平评测，诚实定位出"强基座上越训越差"的负迁移现象（详见 `experiments/EXPERIMENT_LOG.md`）。
  - ⬜ DPO：偏好对齐脚本 `src/train/dpo_qlora.py` 已就绪，但**尚未执行有效实验**（仅 2026-07-14 早期探索运行、未评测），需在 SFT 修数据拿到正收益基座后再做 beta 消融。
  - 体现能力：代码指令 / FIM 数据构建、参数高效微调、评测协议设计、训练动力学与负迁移诊断。
- **旗舰实验 B —— TinyLLaMA 从零预训练（~85M）（⬜ 待执行）**
  - 自己训练 BPE tokenizer + 在自有语料上做 causal LM 预训练。脚本 `src/train/pretrain_tiny.py` 已就绪，但**尚未执行**（Windows spawn 会因嵌套 `tokenize` 函数无法 pickle 报错，待解；且硬件时间优先给 SFT/DPO 主链）。
  - 体现能力： tokenizer 训练、数据管线、分布式训练原理（虽单卡，但代码可无缝扩展到多卡）、loss 收敛分析。
- **方法学亮点（算法岗加分）**
  - 全程 wandb 记录 loss / lr / grad_norm；
  - 提供 **消融实验模板**（rank、学习率、beta、数据规模）；
  - 代码评测用 **HumanEval pass@1（真实执行单元测试）**，并辅以 ROUGE / GPT-4-as-judge，附 case 对比。

---

## 2. 环境

> 本机运行环境：**Anaconda 虚拟环境 `llm`**（Python 3.14.6），GPU：NVIDIA RTX 3060 12GB（驱动 CUDA 13.2），Windows 11。
> 下面所有 `python ...` 命令都需先 `conda activate llm` 进入该环境再执行。

```bash
conda activate llm
# 关键：Python 3.14 上 PyTorch 只有 CPU 轮子，GPU 版必须从 pytorch 的 cu130 索引装（带 +cu130），
# 因此必须加 --extra-index-url，否则会装到 torch 2.13.0+cpu，跑 4-bit 量化会报 “No GPU found”。
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

装完验证（应输出 `2.13.0+cu130`、CUDA 版本、`True`、以及你的显卡名）：
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. 目录结构

```
llm/
├── README.md
├── requirements.txt
├── data/
│   ├── code_instructions.jsonl          # SFT 代码指令数据（CodeAlpaca，~20k，Alpaca 格式）
│   ├── magicoder_oss_fim.jsonl          # Magicoder-OSS 转 FIM 代码续写数据（73,183 条）
│   ├── code_instructions_sample.jsonl   # SFT 代码样例数据（Alpaca 格式）
│   ├── magicoder_oss_fim_sample.jsonl   # FIM 数据样例
│   └── code_preferences_sample.jsonl    # DPO 代码偏好样例（prompt/chosen/rejected）
├── src/
│   ├── data/
│   │   ├── build_instruction_dataset.py   # 领域文档 → 指令数据（模板 / Self-Instruct）
│   │   ├── build_fim_dataset.py           # Magicoder-OSS → FIM 代码续写格式（与评测对齐）
│   │   ├── build_preference_dataset.py     # 构造 chosen/rejected 偏好对
│   │   └── fetch_code_data.py             # 拉取 CodeAlpaca / Magicoder 等公开代码数据集
│   ├── train/
│   │   ├── sft_qlora.py            # 实验 A：QLoRA/LoRA 指令微调（默认 1.5B bf16 + FIM）
│   │   ├── dpo_qlora.py            # 实验 A：DPO 对齐（脚本就绪，待执行有效实验）
│   │   ├── pretrain_tiny.py        # 实验 B：TinyLLaMA 从零预训练（待执行）
│   │   └── merge_lora.py           # 合并 LoRA 适配器到基座
│   └── eval/
│       ├── eval_code.py            # HumanEval 生成补全（--mode fim/chat，默认 fim）
│       ├── score_code.py           # HumanEval pass@1 跨平台真实执行打分（替代官方失效工具）
│       └── evaluate.py             # ROUGE + GPT-4-as-judge 评估（通用）
├── outputs/                        # 训练产物（lora / checkpoint / 评测打分）
└── experiments/
    ├── EXPERIMENT_LOG.md           # 已填充的消融实验记录与分析
    ├── gen_learning_curve.py       # 由评测结果生成 pass@1 学习曲线
    └── sft_learning_curve.svg      # 7B SFT 学习曲线图
```

---

## 4. 快速开始（端到端跑通）

### 0) 下载基座模型（ModelScope 镜像，国内更快更稳）
> 项目默认基座路径为 `D:\hfcache\Qwen2.5-Coder-1.5B-Instruct`（见 `src/train/sft_qlora.py` 的 `MODEL_NAME`）。
> 下面把模型下到这个路径，这样 `python src/train/sft_qlora.py` 无需任何参数即可直接加载。
> （HuggingFace 访问慢/不通时，ModelScope 是更稳的国内镜像；脚本里也配置了 `HF_ENDPOINT=https://hf-mirror.com` 作为备选。）

```bash
# 安装 ModelScope CLI（只需一次）
pip install modelscope

# 下载默认基座 Qwen2.5-Coder-1.5B-Instruct（路径与脚本默认 MODEL_NAME 一致）
modelscope download --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --local_dir D:/hfcache/Qwen2.5-Coder-1.5B-Instruct

# 若用 7B 基座（4-bit QLoRA），先下 7B，训练时用 --model 指定本地路径：
modelscope download --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --local_dir D:/hfcache/Qwen2.5-Coder-7B-Instruct
#   python src/train/sft_qlora.py --model D:/hfcache/Qwen2.5-Coder-7B-Instruct
```

若偏好 Python API（或在脚本里自动拉取），等价写法：
```python
from modelscope import snapshot_download
# 返回本地缓存路径
path = snapshot_download(
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    local_dir="D:/hfcache/Qwen2.5-Coder-1.5B-Instruct",
)
print("模型已下载到：", path)
```

> 注：`modelscope download` 会拉取仓库全部文件（含 `safetensors` 权重与配置）。若只想缓存到默认 `modelscope` 缓存目录而非指定 `--local_dir`，可省略 `--local_dir`，但需相应调整 `MODEL_NAME` 指向缓存路径。

### 实验 A：SFT → DPO（代码领域）
```bash
# 1) 拉取公开代码指令数据集（或先用样例 data/code_instructions_sample.jsonl）
python src/data/fetch_code_data.py --name codealpaca --out data/code_instructions.jsonl
python src/data/build_preference_dataset.py --in data/code_instructions.jsonl --out data/code_preferences.jsonl

# 2) 微调（默认基座 Qwen2.5-Coder-1.5B-Instruct + 纯 bf16 LoRA；换 7B 加 --model .../7B-Instruct 走 4-bit QLoRA）
python src/train/sft_qlora.py

# 3) DPO 对齐（⬜ 待执行：脚本就绪但未做有效实验，详见 experiments/EXPERIMENT_LOG.md 二）
python src/train/dpo_qlora.py

# 4) 代码评测：HumanEval pass@1（FIM 公平协议 + 真实执行单元测试）
pip install human-eval
#    评测统一用 FIM 模式（与训练同协议，避免格式伪增益）；输出带 _fim 后缀便于区分
python src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora \
    --out outputs/code_samples_fim_sft.jsonl

# ⚠️ 不要用官方的 evaluate-functional-correctness！它在 Windows 上用
#    signal.setitimer/SIGALRM 做超时，而这两个机制 Windows 不支持，会抛
#    AttributeError 导致每题都判失败 -> 永远输出 pass@1=0.0。
#    用本项目自带的跨平台打分器（subprocess + timeout）对 FIM 生成的补全打分：
python src/eval/score_code.py outputs/code_samples_fim_sft.jsonl
```

### 实验 B：从零预训练
```bash
# 准备语料（每行一个文档），至少几十 MB 起步
python src/train/pretrain_tiny.py
```

---

## 5. 推荐做的消融实验（放进简历的「方法」小节）

| 维度 | 取值 | 观测指标 |
|------|------|----------|
| LoRA rank | 8 / 16 / 32 / 64 | 显存、收敛速度、下游指标 |
| 学习率 | 1e-5 / 1e-4 / 2e-4 | loss 曲线、过拟合（实测：强基座上 2e-4 触发灾难性遗忘，降到 1e-5 才安全，见 EXPERIMENT_LOG 1.2） |
| DPO beta | 0.05 / 0.1 / 0.5 | 偏好满足度 vs 多样性 |
| 数据规模 | 1k / 5k / 20k | Scaling 趋势 |
| 4-bit vs 8-bit | nf4 / fp8 | 精度损失量化 |

把结果填进 `experiments/EXPERIMENT_LOG.md`，这是算法岗面试官最想看的部分。

---

## 6. 给简历的一句话描述（参考）

> 在单卡 RTX 3060（12GB）上，对 Qwen2.5-Coder-7B/1.5B 做 QLoRA/LoRA 代码指令微调，并以 FIM 公平协议 + 真实执行单元测试在 HumanEval 上量化 pass@1；诚实定位并诊断出"强基座上 SFT 越训越差"的负迁移根因（弱数据 + 高学习率 + train/eval 协议错位），据此将学习率降至 1e-5、重构 FIM 数据构造实现训练-评测语义对齐；通过系统消融分析 rank / 学习率对收敛与遗忘的影响。（DPO 偏好对齐与 85M TinyLLaMA 从零预训练为规划中，见 `experiments/EXPERIMENT_LOG.md`。）

---

## 7. 下一步可扩展（体现深度）

- 长上下文：RoPE NTK-aware / YaRN 扩展位置编码；
- 推理优化：AWQ/GPTQ 量化 + vLLM 部署；
- 继续预训练（CPT）：在领域语料上做增量预训练再 SFT。
