#!/usr/bin/bash
# =============================================================================
# LLM 微调端到端脚本  (Ubuntu 22.04 + 单卡 RTX 4090 + 7B)
# 覆盖：① 环境/依赖安装（命令执行） → ② 训练（SFT→DPO→合并） → ③ 推理/评测
# -----------------------------------------------------------------------------
# 用法示例：
#   bash run.sh                         # 全流程：装环境 + 下模型 + 训练 + 评测
#   bash run.sh --skip-env              # 跳过环境安装（已装好）
#   bash run.sh --skip-train            # 只装环境 + 下模型 + 评测（不训练）
#   bash run.sh --eval-only             # 只评测（用已有的 outputs/，跳环境+训练）
#   bash run.sh --experiments           # 跑消融实验 E1-E4(SFT) + D1-D3(DPO)（详见 experiments/EXPERIMENT_LOG.md）
#   bash run.sh --experiments --only E1,E2   # 只跑指定实验
#   MODEL_DIR=/data/llm_models bash run.sh        # 模型缓存挂大盘
#   MODEL=Qwen/Qwen2.5-Coder-7B-Instruct bash run.sh   # 指定基座（HF id 或本地路径）
#   INSTALL_FLASH_ATTN=1 bash run.sh    # 装 flash-attn（约提速 1.5~2x，编译较慢）
#
# 关键环境变量（均可命令行覆盖）：
#   MODEL_DIR        模型/缓存目录        默认 model
#   MODEL            基座 HF id 或本地路径 默认 Qwen/Qwen2.5-Coder-7B-Instruct
#   HF_ENDPOINT      HF 镜像（设空=官方源）默认 https://hf-mirror.com
#   ENV_NAME         conda/venv 名        默认 llm
#   PYTHON_VERSION   Python 版本          默认 3.11
#   USE_CONDA        auto/1/0             auto=有 conda 用 conda 否则 venv
#   CUDA_TORCH_INDEX torch CUDA 构建索引   默认 .../cu124
#   INSTALL_FLASH_ATTN 1=装 flash-attn
# =============================================================================
# set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- 可配置变量 ----------
MODEL_DIR="/home/ubuntu/llm/model"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ENV_NAME="${ENV_NAME:-llm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
USE_CONDA="${USE_CONDA:-auto}"

INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"

# ---------- 解析命令行参数 ----------
SKIP_ENV=0; SKIP_TRAIN=0; EVAL_ONLY=0; EXPERIMENTS=0; ONLY_EXPS=""; FORCE_TRAIN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-env)  SKIP_ENV=1; shift;;
    --skip-train) SKIP_TRAIN=1; shift;;
    --eval-only)  EVAL_ONLY=1; SKIP_ENV=1; SKIP_TRAIN=1; shift;;
    --experiments) EXPERIMENTS=1; shift;;
    --only)  ONLY_EXPS="$2"; shift 2;;
    --model-dir)  MODEL_DIR="$2"; shift 2;;
    --model)      MODEL="$2"; shift 2;;
    --force)      FORCE_TRAIN=1; shift;;
    -h|--help)    sed -n '1,30p' "$0"; exit 0;;
    *) echo "未知参数: $1（用 -h 看帮助）"; exit 1;;
  esac
done

# 把 MODEL_DIR 归一为绝对路径：避免 './model' 这种相对前缀被 transformers
# 当成 HF repo id（目录缺失时会抛 HFValidationError，报错极不友好）。
# mkdir -p "$MODEL_DIR"
# MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"

export MODEL_DIR HF_ENDPOINT
export HF_HOME="$MODEL_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---------- 0. 前置检查 ----------
echo "==> [0/4] 环境检查"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "警告：未检测到 nvidia-smi（无 GPU / 驱动未装？训练将无法进行）"
fi
python3 --version

# ---------- 1. 准备 Python 环境 + 装依赖（命令执行） ----------
# ⚠️ 关键：强制隔离环境（venv 默认【不】继承系统 site-packages）。
#    否则 Ubuntu 22.04 系统自带的旧 Pillow（/usr/lib/python3/dist-packages，9.0.1）
#    会优先于你装在用户目录的新 Pillow 被加载，导致 transformers/peft 在
#    `import PIL.Image.Resampling` 处崩溃（该属性 9.1.0 才加入）。
#    隔离 venv 的 sys.path 不含系统 dist-packages，从根上避开这个冲突。
ensure_env() {
  if [[ "$USE_CONDA" == "1" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda env list | grep -q "^$ENV_NAME " || conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
    conda activate "$ENV_NAME"
  else
    if [[ ! -d .venv ]]; then
      # Ubuntu 22.04 最小化镜像可能没装 python3-venv，先探测，缺失给清晰提示
      if ! python3 -m venv --help >/dev/null 2>&1; then
        echo "✗ 当前 python3 无法创建 venv（多半缺 python3-venv）。请先执行："
        echo "    sudo apt-get update && sudo apt-get install -y python3-venv python3-pip"
        exit 1
      fi
      echo "    创建隔离虚拟环境 .venv（不继承系统 site-packages）..."
      python3 -m venv .venv
    fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
  fi
}

install_deps() {
  python3 -m pip install --upgrade pip
  echo "    安装 torch..."
  python3 -m pip install torch torchvision
  # 其余依赖（requirements.txt 已移除 torch，避免拉到 CPU 版）
  python3 -m pip install -r requirements.txt
  # 保险：确保 PIL.Image.Resampling 存在（Ubuntu22.04 系统 Pillow 9.0.1 缺失）
  python3 -m pip install --upgrade pillow
  if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
    echo "    安装 flash-attn（编译较慢，请耐心）..."
    python3 -m pip install flash-attn
    export LLM_ATTN=flash_attention_2
  fi
  echo "==> 依赖安装完成"
}

if [[ "$USE_CONDA" == "auto" ]]; then
  command -v conda >/dev/null 2>&1 && USE_CONDA=1 || USE_CONDA=0
fi
echo "==> [1/4] 准备 Python 环境 ($ENV_NAME, py$PYTHON_VERSION)"
# ensure_env

if [[ $SKIP_ENV -eq 0 ]]; then
  install_deps
else
  echo "    （SKIP_ENV=1，跳过依赖安装）"
  # 隔离环境里若还没有 torch（例如新建的 .venv），仍需补装一次
  if ! python3 -c "import torch" >/dev/null 2>&1; then
    echo "    隔离环境中未检测到 torch，自动补装依赖..."
    install_deps
  else
    echo "    隔离环境中已存在 torch，跳过安装"
  fi
fi

# 安装后校验：PIL.Resampling 与 GPU 可用性（提前暴露环境冲突）
python3 - <<'PY'
import sys
try:
    from PIL.Image import Resampling  # 9.1.0+ 才有；系统旧 Pillow 会挂
except Exception as e:
    print("✗ PIL 校验失败（缺 Resampling，多半是系统旧 Pillow 被优先加载）：", e)
    sys.exit(1)
import torch
print("✓ PIL OK; torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("⚠️ 警告：CUDA 不可用，训练无法进行（检查驱动 / torch 构建索引是否匹配驱动版本）")
PY

# ---------- 2. 下载基座模型 ----------
echo "==> [2/4] 准备基座模型 -> $MODEL_DIR"
mkdir -p "$MODEL_DIR"
# 若 MODEL 是 HF id（含 / 且不是本地目录），下载到 $MODEL_DIR/<仓库名>
if [[ "$MODEL" == */* && ! -d "$MODEL" ]]; then
  MODEL_NAME="$(basename "$MODEL")"
  LOCAL_MODEL="$MODEL_DIR/$MODEL_NAME"
  if [[ ! -f "$LOCAL_MODEL/config.json" ]]; then
    echo "    下载 $MODEL -> $LOCAL_MODEL ..."
    # 两种下载源互为兜底：优先 modelscope（国内快），失败回退 huggingface-cli；
    # 每种最多重试 2 次，避免瞬时网络抖动直接挂掉。
    dl_ok=0
    for attempt in 1 2 3; do
      echo "      [尝试 $attempt/3]"
      if python3 -m pip show modelscope >/dev/null 2>&1; then
        python3 -m modelscope download --model "$MODEL" --local_dir "$LOCAL_MODEL" && dl_ok=1 && break
        echo "      modelscope 失败，回退 huggingface-cli ..."
        HF_ENDPOINT="$HF_ENDPOINT" python3 -m huggingface-cli download "$MODEL" --local-dir "$LOCAL_MODEL" && dl_ok=1 && break
      else
        HF_ENDPOINT="$HF_ENDPOINT" python3 -m huggingface-cli download "$MODEL" --local-dir "$LOCAL_MODEL" && dl_ok=1 && break
        echo "      huggingface-cli 失败，回退 modelscope ..."
        python3 -m modelscope download --model "$MODEL" --local_dir "$LOCAL_MODEL" && dl_ok=1 && break
      fi
    done
    if [[ $dl_ok -ne 1 || ! -f "$LOCAL_MODEL/config.json" ]]; then
      echo "✗ 模型下载失败：$LOCAL_MODEL/config.json 不存在。"
      echo "  排查：① 网络是否可访问 HF 镜像($HF_ENDPOINT) 或 modelscope；"
      echo "        ② 是否需设置代理（export HTTPS_PROXY=http://... ；HTTP_PROXY=...）；"
      echo "        ③ 也可手动把模型放到 $LOCAL_MODEL 后重跑本脚本。"
      exit 1
    fi
  else
    echo "    已存在，跳过下载：$LOCAL_MODEL"
  fi
  # 归一为绝对路径，避免 './' 前缀传给 python 后被当成 repo id
  export MODEL="$(cd "$LOCAL_MODEL" && pwd)"
else
  # 已是本地路径：存在则归一绝对路径，缺失则给出清晰报错（不再往下跑一串 HFValidationError）
  if [[ -d "$MODEL" ]]; then
    export MODEL="$(cd "$MODEL" && pwd)"
  else
    echo "✗ 指定的基座路径不存在：$MODEL"
    echo "  --model 应传入已存在的本地目录，或省略以自动下载默认 HF id。"
    exit 1
  fi
fi
echo "    基座路径：$MODEL"

# ---------- 3. 训练（SFT → DPO → 合并） ----------
# 实验模式（--experiments）跳过单次训练，改在步骤 5 跑批量消融
if [[ $SKIP_TRAIN -eq 0 && $EXPERIMENTS -eq 0 ]]; then
  echo "==> [3/4] 训练"

  # 3.1 准备 FIM 训练数据（缺失 / 旧格式自动重建）
  #     旧格式标志：<|fim_suffix|>|> （旧版把自然语言题目作 prefix、完整程序作 middle，会导致越训越差）
  FIM="data/magicoder_oss_fim.jsonl"
  if [[ ! -f "$FIM" ]] || grep -qF '<|fim_suffix|>|>' "$FIM"; then
    echo "    生成/重建 FIM 训练数据（签名->函数体，对齐评测）..."
    rm -f "$FIM"
    python3 src/data/build_fim_dataset.py --out "$FIM"
  fi
  # 3.2 SFT：Qwen2.5-Coder-7B LoRA 微调（bf16）
  #     已存在则跳过（省时省盘；--force 可强制重训）
  if [[ -d outputs/sft_coder7b/lora && $FORCE_TRAIN -eq 0 ]]; then
    echo "    [SFT] 已存在 outputs/sft_coder7b/lora，跳过（--force 可强制重训）"
  else
    echo "    [SFT] LoRA 微调 ..."
    python3 src/train/sft_qlora.py --model "$MODEL"
  fi
  # 3.3 DPO：偏好对齐（样例偏好数据；换成你自己的 data/xxx.jsonl 即可）
  #     数据缺失时不崩溃，清晰报错并跳过，避免中断后续 merge/评测
  if [[ ! -f data/code_preferences_sample.jsonl ]]; then
    echo "✗ [DPO] 偏好数据 data/code_preferences_sample.jsonl 不存在，跳过 DPO。"
  else
    echo "    [DPO] 偏好对齐 ..."
    python3 src/train/dpo_qlora.py --model "$MODEL"
  fi
  # 3.4 合并 LoRA 到基座 → outputs/merged（仅在 SFT 产物存在时）
  if [[ -d outputs/sft_coder7b/lora ]]; then
    echo "    [合并] 合并 LoRA -> outputs/merged ..."
    python3 src/train/merge_lora.py --base "$MODEL" 
  else
    echo "    [合并] 未找到 outputs/sft_coder7b/lora，跳过合并（先跑 SFT）"
  fi
fi

# ---------- 4. 推理 / 评测 ----------
# 实验模式（--experiments）跳过单次评测，改在步骤 5 跑批量消融
if [[ $EVAL_ONLY -eq 0 && $EXPERIMENTS -eq 0 ]]; then
echo "==> [4/4] 推理与评测"
score_if_exists() {
  # $1 = samples.jsonl; 存在才打分，否则清晰报错（不再抛裸 FileNotFoundError）
  if [[ -f "$1" ]]; then
    python3 src/eval/score_code.py "$1"
  else
    echo "    [跳过] 未找到 $1（上游 eval_code.py 未成功生成，请检查其报错）"
  fi
}
# 4.1 基座 baseline
echo "    [评测] 基座 baseline (HumanEval FIM) ..."
python3 src/eval/eval_code.py --mode fim --base "$MODEL" --out outputs/code_samples_base.jsonl || echo "    [错误] 基座评测失败，详情见上方 traceback"
score_if_exists outputs/code_samples_base.jsonl
# 4.2 微调后
if [[ -d outputs/sft_coder7b/lora ]]; then
  echo "    [评测] 微调后 (HumanEval FIM) ..."
  python3 src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora --out outputs/code_samples_sft.jsonl || echo "    [错误] 微调后评测失败，详情见上方 traceback"
  score_if_exists outputs/code_samples_sft.jsonl
else
  echo "    [评测] 未找到 outputs/sft_coder7b/lora，跳过微调后评测（先跑训练）"
fi
# 4.3 ROUGE 自动指标（可选）
if [[ -d outputs/sft_coder7b/lora ]]; then
  echo "    [评测] ROUGE-L ..."
  python3 src/eval/evaluate.py --base "$MODEL" --adapter outputs/sft_coder7b/lora || echo "    （ROUGE 评测跳过）"
fi
fi  # 关闭 step 4 的 if

# ---------- 5. 消融实验（E1-E4 SFT + D1-D3 DPO） ----------
# 用法：bash run.sh --experiments
#       bash run.sh --experiments --only E1,E2    # 只跑指定实验
#       bash run.sh --experiments --skip-env       # 跳过环境安装
# 每个实验独立输出目录（outputs/sft_<tag>, outputs/dpo_<tag>）+ 独立日志
# 最终汇总到 experiments/RESULTS_SUMMARY.md
if [[ $EXPERIMENTS -eq 1 ]]; then
echo "==> [5] 消融实验（E1-E4 SFT + D1-D3 DPO）"

EXP_LOG_DIR="experiments/logs"
SUMMARY_FILE="experiments/RESULTS_SUMMARY.md"
EXP_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="$EXP_LOG_DIR/run_${EXP_TIMESTAMP}.log"
mkdir -p "$EXP_LOG_DIR" outputs

# 初始化总日志
echo "消融实验运行日志 - $(date '+%Y-%m-%d %H:%M:%S')" > "$RUN_LOG"
echo "基座模型: $MODEL" >> "$RUN_LOG"

# 检查 FIM 训练数据是否存在 / 是否为旧格式（E1-E4 需要），缺失或旧格式则重建
FIM="data/magicoder_oss_fim.jsonl"
if [[ ! -f "$FIM" ]] || grep -qF '<|fim_suffix|>|>' "$FIM"; then
  echo "    [数据] FIM 训练数据缺失或旧格式，重建中..." | tee -a "$RUN_LOG"
  rm -f "$FIM"
  python3 src/data/build_fim_dataset.py --out "$FIM" 2>&1 | tee -a "$RUN_LOG"
fi
# 检查 DPO 偏好数据是否存在（D1-D3 需要）
if [[ ! -f data/code_preferences_sample.jsonl ]]; then
  echo "    [警告] DPO 偏好数据 data/code_preferences_sample.jsonl 不存在，DPO 实验将失败" | tee -a "$RUN_LOG"
fi

# 解析 --only E1,E2 → 跳过未列出的实验
declare -A EXP_ENABLED
if [[ -n "$ONLY_EXPS" ]]; then
  IFS=',' read -ra _exps <<< "$ONLY_EXPS"
  for e in "${_exps[@]}"; do EXP_ENABLED["${e// /}"]=1; done
  echo "    --only 指定实验：${ONLY_EXPS}"
fi
exp_is_enabled() { [[ -z "$ONLY_EXPS" ]] || [[ "${EXP_ENABLED[$1]:-0}" == "1" ]]; }

# 从日志中提取 pass@1 百分比（score_code.py 输出 "pass@1 = XX.XX%"）
extract_pass1() {
  grep "pass@1" "$1" 2>/dev/null | tail -1 | sed 's/.*pass@1 = \([0-9.]*\)%.*/\1/' | tr -d '[:space:]'
}

# 初始化汇总文件（baseline 值在最后回填，因为此时还没评测）
cat > "$SUMMARY_FILE" <<'MDEOF'
# 消融实验结果汇总（自动生成）

> 生成时间：占位（运行结束时更新）
> 运行环境：Ubuntu 22.04, 单卡 RTX 4090 (24GB), bf16 LoRA, Qwen2.5-Coder-7B-Instruct
> FIM 评测协议：src/eval/eval_code.py --mode fim（base/SFT 同协议）
> 打分器：src/eval/score_code.py（跨平台，subprocess+timeout）

## Baseline（预微调）

| 检查项 | 取值 |
|--------|------|
| HumanEval pass@1 | __BASELINE_PLACEHOLDER__ |

## 一、SFT 消融

| 实验 | rank | lr | epochs | 数据量 | HumanEval pass@1 | 状态 |
|------|------|----|--------|--------|------------------|------|
MDEOF

SFT_RESULTS=""
DPO_RESULTS=""
BASELINE_PASS1=""

# 全局变量：run_train_eval 执行后的 pass@1（避免 $(...) 捕获训练输出）
LAST_PASS1=""
LAST_EXP_RC=0

# ---- 通用：训练 + 评测 + 记录 ----
# 参数: $1=实验ID  $2=类型(sft/dpo)  $3..=训练命令（不含 python3 前缀）
# 副作用: 设置全局 LAST_PASS1 和 LAST_EXP_RC
run_train_eval() {
  local exp_id="$1"; shift
  local exp_type="$1"; shift
  local exp_log="$EXP_LOG_DIR/${exp_id}_${EXP_TIMESTAMP}.log"
  local samples_file="outputs/code_samples_${exp_id}.jsonl"
  LAST_PASS1=""
  LAST_EXP_RC=0

  echo "----------------------------------------" | tee -a "$RUN_LOG"
  echo "==> [$exp_id] 开始 ($(date '+%H:%M:%S'))" | tee -a "$RUN_LOG"

  # ---- 训练（输出只写日志，不污染 stdout）----
  echo "    [训练] python3 $* " | tee -a "$RUN_LOG"
  set +e
  python3 "$@" > "$exp_log" 2>&1
  local train_rc=$?
  set -e
  if [[ $train_rc -ne 0 ]]; then
    echo "    [错误] $exp_id 训练失败 (exit $train_rc)，跳过评测" | tee -a "$RUN_LOG"
    LAST_EXP_RC=1
    return 1
  fi
  echo "    [训练] 完成" | tee -a "$RUN_LOG"

  # ---- 确定评测参数 ----
  local eval_base="$MODEL"
  local adapter_path=""
  if [[ "$exp_type" == "sft" ]]; then
    adapter_path="outputs/sft_${exp_id}/lora"
    eval_base="$MODEL"
  else
    adapter_path="outputs/dpo_${exp_id}/lora"
    eval_base="${DPO_BASE_MODEL:-$MODEL}"
  fi
  if [[ ! -d "$adapter_path" ]]; then
    echo "    [错误] $exp_id 未找到 adapter $adapter_path，跳过评测" | tee -a "$RUN_LOG"
    LAST_EXP_RC=1
    return 1
  fi

  # ---- 评测生成（输出追加到日志）----
  echo "    [评测] eval_code.py --mode fim --base $eval_base --adapter $adapter_path" | tee -a "$RUN_LOG"
  set +e
  python3 src/eval/eval_code.py --mode fim --base "$eval_base" --adapter "$adapter_path" --out "$samples_file" >> "$exp_log" 2>&1
  local eval_rc=$?
  set -e
  if [[ $eval_rc -ne 0 ]] || [[ ! -f "$samples_file" ]]; then
    echo "    [错误] $exp_id 评测生成失败 (exit $eval_rc)" | tee -a "$RUN_LOG"
    LAST_EXP_RC=1
    return 1
  fi

  # ---- 打分（输出追加到日志）----
  echo "    [打分] score_code.py $samples_file" | tee -a "$RUN_LOG"
  set +e
  python3 src/eval/score_code.py "$samples_file" >> "$exp_log" 2>&1
  set -e

  # ---- 提取 pass@1 ----
  LAST_PASS1="$(extract_pass1 "$exp_log")"
  if [[ -z "$LAST_PASS1" ]]; then
    LAST_PASS1="N/A"
    echo "    [警告] $exp_id 未能从日志提取 pass@1" | tee -a "$RUN_LOG"
  fi
  echo "==> [$exp_id] 完成: pass@1 = ${LAST_PASS1}%" | tee -a "$RUN_LOG"
}

# ---- 0. Baseline 评测 ----
if exp_is_enabled "BASE"; then
  echo "==> [Baseline] 基座模型评测 ($(date '+%H:%M:%S'))" | tee -a "$RUN_LOG"
  BASELINE_LOG="$EXP_LOG_DIR/BASELINE_${EXP_TIMESTAMP}.log"
  set +e
  python3 src/eval/eval_code.py --mode fim --base "$MODEL" --out outputs/code_samples_base.jsonl > "$BASELINE_LOG" 2>&1
  python3 src/eval/score_code.py outputs/code_samples_base.jsonl >> "$BASELINE_LOG" 2>&1
  set -e
  BASELINE_PASS1="$(extract_pass1 "$BASELINE_LOG")"
  [[ -z "$BASELINE_PASS1" ]] && BASELINE_PASS1="N/A"
  echo "    Baseline pass@1 = ${BASELINE_PASS1}%" | tee -a "$RUN_LOG"
fi

# ---- 1. SFT 消融 E1-E4 ----
# 格式: "实验ID rank lr epochs max_samples"
SFT_EXPS=(
  "E1 16 2e-4 3 5000"
  "E2 32 2e-4 3 5000"
  "E3 64 2e-4 3 5000"
  "E4 16 5e-4 3 5000"
  "E5 16 1e-4 3 5000"
  "E6 16 2e-4 3 30000"
)

for exp_def in "${SFT_EXPS[@]}"; do
  read -r eid rank lr epochs nsamples <<< "$exp_def"
  if ! exp_is_enabled "$eid"; then
    echo "==> [$eid] 跳过（--only 未指定）" | tee -a "$RUN_LOG"
    continue
  fi
  echo "========================================" | tee -a "$RUN_LOG"
  echo "==> [$eid] SFT: rank=$rank lr=$lr epochs=$epochs data=${nsamples}" | tee -a "$RUN_LOG"

  # 清理旧产物（确保干净重训，避免续跑兼容性问题）
  rm -rf "outputs/sft_${eid}"

  run_train_eval "$eid" "sft" \
    src/train/sft_qlora.py \
    --model "$MODEL" \
    --tag "$eid" \
    --rank "$rank" \
    --lora_alpha $((rank * 2)) \
    --lr "$lr" \
    --epochs "$epochs" \
    --max_samples "$nsamples" 

  # 记录到汇总表（LAST_PASS1 / LAST_EXP_RC 由函数设置）
  if [[ $LAST_EXP_RC -eq 0 ]]; then
    echo "| $eid | $rank | $lr | $epochs | ${nsamples} | ${LAST_PASS1}% | OK |" >> "$SUMMARY_FILE"
    SFT_RESULTS="${SFT_RESULTS}${eid}:${LAST_PASS1} "
  else
    echo "| $eid | $rank | $lr | $epochs | ${nsamples} | - | FAILED |" >> "$SUMMARY_FILE"
    SFT_RESULTS="${SFT_RESULTS}${eid}:FAIL "
  fi
done

# ---- 2. 合并 E1 LoRA → outputs/merged_E1（DPO 的基座）----
DPO_BASE_MODEL=""
if exp_is_enabled "D1" || exp_is_enabled "D2" || exp_is_enabled "D3"; then
  E1_LORA="outputs/sft_E1/lora"
  MERGED_E1="outputs/merged_E1"
  if [[ -d "$E1_LORA" ]]; then
    echo "========================================" | tee -a "$RUN_LOG"
    echo "==> [Merge] 合并 E1 LoRA -> $MERGED_E1" | tee -a "$RUN_LOG"
    rm -rf "$MERGED_E1"
    set +e
    python3 src/train/merge_lora.py --base "$MODEL" --adapter "$E1_LORA" --out "$MERGED_E1" 2>&1 | tee -a "$RUN_LOG"
    set -e
    if [[ -d "$MERGED_E1" ]]; then
      DPO_BASE_MODEL="$MERGED_E1"
      echo "    合并完成 -> $DPO_BASE_MODEL" | tee -a "$RUN_LOG"
    else
      echo "    [警告] E1 合并失败，DPO 实验将基于原始基座" | tee -a "$RUN_LOG"
      DPO_BASE_MODEL="$MODEL"
    fi
  else
    echo "    [警告] 未找到 E1 SFT adapter ($E1_LORA)，DPO 实验将基于原始基座" | tee -a "$RUN_LOG"
    DPO_BASE_MODEL="$MODEL"
  fi
fi

# ---- 3. DPO 消融 D1-D3 ----
# 追加 DPO 表头到汇总文件
cat >> "$SUMMARY_FILE" <<'MDEOF'

## 二、DPO 消融（beta 温度）

| 实验 | beta | lr | HumanEval pass@1 | 状态 |
|------|------|----|------------------|------|
MDEOF

# 格式: "实验ID beta lr"
DPO_EXPS=(
  "D1 0.1  5e-5"
  "D2 0.05 5e-5"
  "D3 0.5  5e-5"
  "D4 0.1  1e-5"
)

for exp_def in "${DPO_EXPS[@]}"; do
  read -r eid beta lr <<< "$exp_def"
  if ! exp_is_enabled "$eid"; then
    echo "==> [$eid] 跳过（--only 未指定）" | tee -a "$RUN_LOG"
    continue
  fi
  echo "========================================" | tee -a "$RUN_LOG"
  echo "==> [$eid] DPO: beta=$beta lr=$lr (base=$DPO_BASE_MODEL)" | tee -a "$RUN_LOG"

  # 清理旧产物
  rm -rf "outputs/dpo_${eid}"

  run_train_eval "$eid" "dpo" \
    src/train/dpo_qlora.py \
    --model "$DPO_BASE_MODEL" \
    --tag "$eid" \
    --beta "$beta" \
    --lr "$lr"

  if [[ $LAST_EXP_RC -eq 0 ]]; then
    echo "| $eid | $beta | $lr | ${LAST_PASS1}% | OK |" >> "$SUMMARY_FILE"
    DPO_RESULTS="${DPO_RESULTS}${eid}:${LAST_PASS1} "
  else
    echo "| $eid | $beta | $lr | - | FAILED |" >> "$SUMMARY_FILE"
    DPO_RESULTS="${DPO_RESULTS}${eid}:FAIL "
  fi
done

# ---- 4. 汇总收尾 ----
# 回填 baseline 值和元数据到汇总文件
sed -i "s|__BASELINE_PLACEHOLDER__|${BASELINE_PASS1:-N/A}%|" "$SUMMARY_FILE"
sed -i "s|占位（运行结束时更新）|$(date '+%Y-%m-%d %H:%M:%S')|" "$SUMMARY_FILE"
# 在元数据区插入运行日志路径
sed -i "/^> 打分器/a > 运行日志：$RUN_LOG" "$SUMMARY_FILE"

cat >> "$SUMMARY_FILE" <<MDEOF

## 三、结果速览

- Baseline pass@1: ${BASELINE_PASS1:-N/A}%
- SFT: ${SFT_RESULTS:-无}
- DPO: ${DPO_RESULTS:-无}

> 详细日志见 experiments/logs/ 目录（各实验独立日志 + run_${EXP_TIMESTAMP}.log 总日志）。
> 请将 pass@1 结果手动填入 experiments/EXPERIMENT_LOG.md 对应表格。
MDEOF

echo "========================================" | tee -a "$RUN_LOG"
echo "==> 消融实验全部完成！" | tee -a "$RUN_LOG"
echo "    汇总报告：$SUMMARY_FILE" | tee -a "$RUN_LOG"
echo "    运行日志：$RUN_LOG" | tee -a "$RUN_LOG"
echo "    各实验日志：$EXP_LOG_DIR/<exp_id>_${EXP_TIMESTAMP}.log" | tee -a "$RUN_LOG"

# 调用 Python 脚本做最终整理（可选，脚本不存在则跳过）
if [[ -f experiments/summarize_results.py ]]; then
  echo "    [整理] 调用 summarize_results.py 生成最终报告 ..." | tee -a "$RUN_LOG"
  set +e
  python3 experiments/summarize_results.py --log-dir "$EXP_LOG_DIR" --timestamp "$EXP_TIMESTAMP" 2>&1 | tee -a "$RUN_LOG"
  set -e
fi

fi  # 关闭 EXPERIMENTS if

if [[ $EXPERIMENTS -eq 0 ]]; then
echo "==> 全部完成。"
echo "    - 训练产物：outputs/sft_coder7b/lora、outputs/dpo_coder7b/lora、outputs/merged"
echo "    - 评测结果：outputs/code_samples_base.jsonl(.scored.jsonl)、outputs/code_samples_sft.jsonl(.scored.jsonl)"
echo "    - 把 pass@1 填进 experiments/EXPERIMENT_LOG.md 的「微调前 vs 微调后」对比表"
fi

