#!/usr/bin/bash
# =============================================================================
# code_Magicoder 训练/评测脚本（FIM 补全模式 + Chat 指令模式 二合一）
# -----------------------------------------------------------------------------
# 数据来源：data/code_Magicoder.jsonl（Magicoder-Evol-Instruct-110K, ~111k 条）
#
# 两种训练协议：
#   - FIM  (--mode fim)  ：把指令数据转成 FIM 补全协议训练（build_fim_dataset.py --local），
#                          评测用 --mode fim（HumanEval 补全，与训练协议一致）。
#                          即原 run.sh --train-codeinstr1 那段，已迁移至此。
#   - Chat (--mode chat) ：直接用 instruction/input/output 做 Alpaca 指令 SFT（--protocol chat），
#                          评测用 --mode chat（HumanEval 指令遵循）。
#
# 用法：
#   bash train_codeinstr1_chat.sh                 # FIM + Chat 都跑
#   bash train_codeinstr1_chat.sh --mode fim      # 仅 FIM 补全模式
#   bash train_codeinstr1_chat.sh --mode chat     # 仅 Chat 指令模式
#   bash train_codeinstr1_chat.sh --skip-env      # 已装好环境，跳过安装
#   bash train_codeinstr1_chat.sh --skip-train    # 只做前后对比（用已有 LoRA）
#   bash train_codeinstr1_chat.sh --force         # 强制重训（忽略已存在 LoRA）
#   CODEINSTR1_FIM_MAX_SAMPLES=2000  bash train_codeinstr1_chat.sh --mode fim   # FIM 小子集
#   CODEINSTR1_CHAT_MAX_SAMPLES=0     bash train_codeinstr1_chat.sh --mode chat  # Chat 全量
#   MODEL_DIR=/data/llm_models bash train_codeinstr1_chat.sh
#   INSTALL_FLASH_ATTN=1 bash train_codeinstr1_chat.sh     # 装 flash-attn 加速训练
#
# 说明：
#   - 本脚本已整合原 run.sh 的 code_Magicoder（FIM 段）与此前独立的 Chat 段；
#     run.sh 中对应的代码已移除（见 run.sh 注释「section 6 已迁移」）。
#   - FIM 默认全量训练（CODEINSTR1_FIM_MAX_SAMPLES=0）；Chat 默认 2000 子集
#     （小样本 chat 易致灾难性遗忘，见 experiments/EXPERIMENT_LOG.md）。
#   - 前后对比的样本若已存在会复用，不再重跑基座评测。
# =============================================================================
#set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- 可配置变量 ----------
MODEL_DIR="${MODEL_DIR:-/home/ubuntu/model/llm/model}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
ENV_NAME="${ENV_NAME:-llm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
USE_CONDA="${USE_CONDA:-auto}"
CUDA_TORCH_INDEX="${CUDA_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"

# FIM 默认全量（0=全部）；Chat 默认 2000 子集（避免灾难性遗忘）
CODEINSTR1_FIM_MAX_SAMPLES="${CODEINSTR1_FIM_MAX_SAMPLES:-0}"
CODEINSTR1_CHAT_MAX_SAMPLES="${CODEINSTR1_CHAT_MAX_SAMPLES:-2000}"

export MODEL_DIR HF_ENDPOINT
export HF_HOME="$MODEL_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---------- 参数解析 ----------
SKIP_ENV=0; SKIP_TRAIN=0; FORCE_TRAIN=0; RUN_MODE="both"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-env)   SKIP_ENV=1; shift;;
    --skip-train) SKIP_TRAIN=1; shift;;
    --force)      FORCE_TRAIN=1; shift;;
    --mode)       RUN_MODE="$2"; shift 2;;
    --model-dir)  MODEL_DIR="$2"; shift 2;;
    --model)      MODEL="$2"; shift 2;;
    -h|--help)    sed -n '1,40p' "$0"; exit 0;;
    *) echo "未知参数: $1（用 -h 看帮助）"; exit 1;;
  esac
done

case "$RUN_MODE" in
  fim|chat|both) ;;
  *) echo "未知 --mode: $RUN_MODE（可选 fim | chat | both）"; exit 1 ;;
esac

# ---------- 0. 环境检查 ----------
echo "==> [0/3] 环境检查"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "警告：未检测到 nvidia-smi（无 GPU / 驱动未装？训练将无法进行）"
fi
python3 --version

# ---------- 1. 准备 Python 环境 + 装依赖 ----------
# 与 run.sh 一致：默认不继承系统 site-packages，避免 Ubuntu22.04 旧 Pillow 冲突。
ensure_env() {
  if [[ "$USE_CONDA" == "1" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda env list | grep -q "^$ENV_NAME " || conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
    conda activate "$ENV_NAME"
  else
    if [[ ! -d .venv ]]; then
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
  echo "    安装 torch（CUDA 构建：$CUDA_TORCH_INDEX）..."
  python3 -m pip install torch torchvision --index-url "$CUDA_TORCH_INDEX"
  python3 -m pip install -r requirements.txt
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
echo "==> [1/3] 准备 Python 环境 ($ENV_NAME, py$PYTHON_VERSION)"

if [[ $SKIP_ENV -eq 0 ]]; then
  install_deps
else
  echo "    （SKIP_ENV=1，跳过依赖安装）"
  if ! python3 -c "import torch" >/dev/null 2>&1; then
    echo "    隔离环境中未检测到 torch，自动补装依赖..."
    install_deps
  else
    echo "    隔离环境中已存在 torch，跳过安装"
  fi
fi

# 安装后校验：PIL.Resampling 与 GPU 可用性
python3 - <<'PY'
import sys
try:
    from PIL.Image import Resampling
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
echo "==> [2/3] 准备基座模型 -> $MODEL_DIR"
mkdir -p "$MODEL_DIR"
if [[ "$MODEL" == */* && ! -d "$MODEL" ]]; then
  MODEL_NAME="$(basename "$MODEL")"
  LOCAL_MODEL="$MODEL_DIR/$MODEL_NAME"
  if [[ ! -f "$LOCAL_MODEL/config.json" ]]; then
    echo "    下载 $MODEL -> $LOCAL_MODEL ..."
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
  export MODEL="$(cd "$LOCAL_MODEL" && pwd)"
else
  if [[ -d "$MODEL" ]]; then
    export MODEL="$(cd "$MODEL" && pwd)"
  else
    echo "✗ 指定的基座路径不存在：$MODEL"
    echo "  --model 应传入已存在的本地目录，或省略以自动下载默认 HF id。"
    exit 1
  fi
fi
echo "    基座路径：$MODEL"

# ---------- 通用函数 ----------
# pass@1 提取（score_code.py 输出 "pass@1 = XX.XX%"）
extract_pass1() {
  grep "pass@1" "$1" 2>/dev/null | tail -1 | sed 's/.*pass@1 = \([0-9.]*\)%.*/\1/' | tr -d '[:space:]'
}

# 磁盘空间预检（LoRA checkpoint + 评测样本都吃空间）
disk_check() {
  AVAIL_GB=$(df -BG "$SCRIPT_DIR" | awk 'NR==2 {print $4}' | sed 's/G//')
  MIN_GB=20
  if [[ -z "$AVAIL_GB" || $AVAIL_GB -lt $MIN_GB ]]; then
    echo "✗ 磁盘可用空间 ${AVAIL_GB:-?}GB < ${MIN_GB}GB，训练/评测可能无法写入。"
    echo "  清理建议：df -h . ; du -sh outputs model .venv ~/.cache"
    return 1
  fi
  return 0
}

# =============================================================================
# FIM 补全模式：训练 + 前后对比（--mode fim）
# 对应报告：experiments/CODEINSTR1_COMPARE.md
# =============================================================================
run_fim() {
  echo "========================================"
  echo "==> [FIM] code_Magicoder FIM 补全模式"
  echo "========================================"
  SRC1="data/code_Magicoder.jsonl"
  if [[ ! -f "$SRC1" ]]; then
    echo "✗ 未找到 $SRC1（请先运行 fetch_code_data.py 生成），无法训练。"
    exit 1
  fi
  if ! disk_check; then exit 1; fi

  # 构建 FIM 训练数据（来自 code_Magicoder.jsonl，免联网，协议对齐评测）
  FIM1="data/code_Magicoder_fim.jsonl"
  echo "    用 $SRC1 构建 FIM 数据 -> $FIM1 ..."
  python3 src/data/build_fim_dataset.py --local "$SRC1" --out "$FIM1"

  # 训练（独立目录 outputs/sft_codeinstr1；已存在则跳过，--force 强制重训）
  FIM_TAG="codeinstr1"
  ADAPTER="outputs/sft_${FIM_TAG}/lora"
  if [[ $SKIP_TRAIN -eq 0 ]]; then
    if [[ -d "$ADAPTER" && $FORCE_TRAIN -eq 0 ]]; then
      echo "    [SFT-FIM] 已存在 $ADAPTER，跳过（--force 可强制重训）"
    else
      echo "    [SFT-FIM] LoRA 微调（FIM 协议，数据=$FIM1）..."
      MAXS="${CODEINSTR1_FIM_MAX_SAMPLES:-0}"
      python3 src/train/sft_qlora.py --model "$MODEL" \
        --data "$FIM1" --tag "$FIM_TAG" --max_samples "$MAXS"
    fi
  fi

  if [[ ! -d "$ADAPTER" ]]; then
    echo "✗ 未找到 $ADAPTER，无法评测对比（训练可能失败，详见上方 traceback）。"
    exit 1
  fi

  # 前后对比：baseline(基座) vs 微调后(基座+LoRA)
  BASE_SAMPLES="outputs/code_samples_base.jsonl"
  BASE_LOG="outputs/codeinstr1_fim_base_eval.log"
  if [[ ! -f "$BASE_SAMPLES" ]]; then
    echo "    [评测-前] 基座 baseline (HumanEval FIM) ..."
    python3 src/eval/eval_code.py --mode fim --base "$MODEL" --out "$BASE_SAMPLES" > "$BASE_LOG" 2>&1 \
      || echo "    [错误] 基座评测失败，详情见 $BASE_LOG"
  fi
  echo "    [打分-前] score_code.py $BASE_SAMPLES"
  python3 src/eval/score_code.py "$BASE_SAMPLES" 2>&1 | tee -a "$BASE_LOG"
  BEFORE_P1="$(extract_pass1 "$BASE_LOG")"
  [[ -z "$BEFORE_P1" ]] && BEFORE_P1="N/A"

  AFTER_SAMPLES="outputs/code_samples_${FIM_TAG}.jsonl"
  AFTER_LOG="outputs/codeinstr1_fim_after_eval.log"
  echo "    [评测-后] 微调后 (HumanEval FIM) ..."
  python3 src/eval/eval_code.py --mode fim --base "$MODEL" --adapter "$ADAPTER" \
    --out "$AFTER_SAMPLES" > "$AFTER_LOG" 2>&1 || echo "    [错误] 微调后评测失败，详情见 $AFTER_LOG"
  echo "    [打分-后] score_code.py $AFTER_SAMPLES"
  python3 src/eval/score_code.py "$AFTER_SAMPLES" 2>&1 | tee -a "$AFTER_LOG"
  AFTER_P1="$(extract_pass1 "$AFTER_LOG")"
  [[ -z "$AFTER_P1" ]] && AFTER_P1="N/A"

  COMPARE_MD="experiments/CODEINSTR1_COMPARE.md"
  mkdir -p experiments
  DELTA="N/A"
  if [[ "$BEFORE_P1" != "N/A" && "$AFTER_P1" != "N/A" ]]; then
    DELTA=$(awk "BEGIN{printf \"%.2f\", $AFTER_P1 - $BEFORE_P1}")
  fi
  cat > "$COMPARE_MD" <<MDEOF
# code_Magicoder.jsonl 微调前后效果对比（FIM 补全模式）

> 生成时间：$(date '+%Y-%m-%d %H:%M:%S')
> 基座模型：$MODEL
> 训练协议：FIM（build_fim_dataset.py --local 将指令转 FIM 补全协议）
> 训练数据：data/code_Magicoder.jsonl（Magicoder-Evol-Instruct-110K）-> $FIM1
> 评测协议：src/eval/eval_code.py --mode fim（HumanEval FIM，与训练协议一致）
> 训练输出：outputs/sft_${FIM_TAG}/lora

## HumanEval pass@1 对比（--mode fim）

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（无 LoRA） | ${BEFORE_P1}% |
| 训练后 | 基座 + codeinstr1 LoRA | ${AFTER_P1}% |
| 变化 | 训练后 − 训练前 | ${DELTA} pp |

> 正值为提升；负值为下降（可能过拟合或训练/评测协议错配，参考 排错记录）。
> 训练前样本若已存在（outputs/code_samples_base.jsonl）会直接复用，不再重跑基座评测。
MDEOF

  echo "========================================"
  echo "==> [FIM] code_Magicoder 训练前后对比："
  echo "    训练前 pass@1 = ${BEFORE_P1}%"
  echo "    训练后 pass@1 = ${AFTER_P1}%"
  echo "    变化        = ${DELTA} pp"
  echo "    详细报告：$COMPARE_MD"
  echo "========================================"
}

# =============================================================================
# Chat 指令模式：训练 + 前后对比（--mode chat）
# 对应报告：experiments/CODEINSTR1_CHAT_COMPARE.md
# =============================================================================
run_chat() {
  echo "========================================"
  echo "==> [Chat] code_Magicoder Chat 指令模式"
  echo "========================================"
  SRC1="data/code_Magicoder.jsonl"
  if [[ ! -f "$SRC1" ]]; then
    echo "✗ 未找到 $SRC1（请先运行 fetch_code_data.py 生成），无法训练。"
    exit 1
  fi
  if ! disk_check; then exit 1; fi

  TAG="codeinstr1_chat"
  ADAPTER="outputs/sft_${TAG}/lora"
  MAXS="${CODEINSTR1_CHAT_MAX_SAMPLES:-0}"

  if [[ $SKIP_TRAIN -eq 0 ]]; then
    if [[ -d "$ADAPTER" && $FORCE_TRAIN -eq 0 ]]; then
      echo "    [SFT-Chat] 已存在 $ADAPTER，跳过（--force 可强制重训）"
    else
      echo "    [SFT-Chat] LoRA 微调（chat 协议，数据=$SRC1）..."
      python3 src/train/sft_qlora.py --model "$MODEL" \
        --protocol chat --data "$SRC1" --tag "$TAG" --max_samples "$MAXS"
    fi
  fi

  if [[ ! -d "$ADAPTER" ]]; then
    echo "✗ 未找到 $ADAPTER，无法评测对比（请先训练，或去掉 --skip-train）。"
    exit 1
  fi

  # 前后对比（--mode chat）
  BASE_SAMPLES="outputs/code_samples_${TAG}_base.jsonl"
  BASE_LOG="outputs/${TAG}_base_eval.log"
  if [[ ! -f "$BASE_SAMPLES" ]]; then
    echo "    [评测-前] 基座 baseline (HumanEval chat) ..."
    python3 src/eval/eval_code.py --mode chat --base "$MODEL" --out "$BASE_SAMPLES" > "$BASE_LOG" 2>&1 \
      || echo "    [错误] 基座评测失败，详情见 $BASE_LOG"
  fi
  echo "    [打分-前] score_code.py $BASE_SAMPLES"
  python3 src/eval/score_code.py "$BASE_SAMPLES" 2>&1 | tee -a "$BASE_LOG"
  BEFORE_P1="$(extract_pass1 "$BASE_LOG")"
  [[ -z "$BEFORE_P1" ]] && BEFORE_P1="N/A"

  AFTER_SAMPLES="outputs/code_samples_${TAG}.jsonl"
  AFTER_LOG="outputs/${TAG}_after_eval.log"
  echo "    [评测-后] 微调后 (HumanEval chat) ..."
  python3 src/eval/eval_code.py --mode chat --base "$MODEL" --adapter "$ADAPTER" \
    --out "$AFTER_SAMPLES" > "$AFTER_LOG" 2>&1 || echo "    [错误] 微调后评测失败，详情见 $AFTER_LOG"
  echo "    [打分-后] score_code.py $AFTER_SAMPLES"
  python3 src/eval/score_code.py "$AFTER_SAMPLES" 2>&1 | tee -a "$AFTER_LOG"
  AFTER_P1="$(extract_pass1 "$AFTER_LOG")"
  [[ -z "$AFTER_P1" ]] && AFTER_P1="N/A"

  COMPARE_MD="experiments/CODEINSTR1_CHAT_COMPARE.md"
  mkdir -p experiments
  DELTA="N/A"
  if [[ "$BEFORE_P1" != "N/A" && "$AFTER_P1" != "N/A" ]]; then
    DELTA=$(awk "BEGIN{printf \"%.2f\", $AFTER_P1 - $BEFORE_P1}")
  fi
  cat > "$COMPARE_MD" <<MDEOF
# code_Magicoder.jsonl（Chat 协议，非 FIM）微调前后效果对比

> 生成时间：$(date '+%Y-%m-%d %H:%M:%S')
> 基座模型：$MODEL
> 训练协议：chat（Alpaca 指令格式，src/train/sft_qlora.py --protocol chat）
> 训练数据：data/code_Magicoder.jsonl（Magicoder-Evol-Instruct-110K，instruction/input/output 直读，无 FIM 构建）
> 评测协议：src/eval/eval_code.py --mode chat（HumanEval 指令遵循）
> 训练输出：outputs/sft_${TAG}/lora

## HumanEval pass@1 对比（--mode chat）

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（无 LoRA） | ${BEFORE_P1}% |
| 训练后 | 基座 + codeinstr1_chat LoRA | ${AFTER_P1}% |
| 变化 | 训练后 − 训练前 | ${DELTA} pp |

> 正值为提升；负值为下降。chat 评测下基座 baseline 通常偏低（instruct 模型不严格守指令），
> 故「前后同协议」的差值更能反映 chat 训练带来的指令遵循变化。
> 若想看对纯代码补全(FIM)的影响，可把本脚本 run_chat 中两处 \`--mode chat\` 改为 \`--mode fim\` 重跑。
> 训练前样本若已存在（outputs/code_samples_${TAG}_base.jsonl）会直接复用，不再重跑基座评测。
MDEOF

  echo "========================================"
  echo "==> [Chat] code_Magicoder 训练前后对比："
  echo "    训练前 pass@1 = ${BEFORE_P1}%"
  echo "    训练后 pass@1 = ${AFTER_P1}%"
  echo "    变化        = ${DELTA} pp"
  echo "    详细报告：$COMPARE_MD"
  echo "========================================"
}

# ---------- 调度 ----------
case "$RUN_MODE" in
  fim)  run_fim ;;
  chat) run_chat ;;
  both) run_fim; run_chat ;;
esac

echo "==> 全部完成。"
