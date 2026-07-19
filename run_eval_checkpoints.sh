#!/usr/bin/env bash
# ==========================================================================
# 一键评测：baseline + SFT 三个 checkpoint（500/1000/1500 步）
# 用法（在 Windows 的 Git Bash / WSL / 或 env1 的 bash 里运行）：
#   cd D:/code/llm
#   bash run_eval_checkpoints.sh
#
# 说明：
#   - 每张卡（3060 12GB）上 4-bit 模型加载 + 164 题生成约 10~20 分钟，
#     4 次评测串行约 1 小时。建议后台跑：
#       nohup bash run_eval_checkpoints.sh > eval.log 2>&1 &
#   - 评测是纯推理，不需要继续训练；baseline 35.37% 作为对比锚点。
#   - 各产物分开命名互不覆盖；score_code.py 另写 *.scored.jsonl 逐题明细。
#   - 每次打分的 pass@1 汇总进 outputs/eval_summary.txt，结尾一并打印。
# ==========================================================================

# 确保从项目根目录执行（脚本放哪就从哪跑）
cd "$(dirname "$0")"

# 与训练脚本保持一致：国内镜像 + 模型缓存改到 D 盘
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="${HF_HOME:-D:\hfcache}"

SUMMARY="outputs/eval_summary.txt"
: > "$SUMMARY"   # 清空旧汇总

run_one() {
  # $1 = 标签  $2 = adapter 路径（baseline 传 "none"）
  local label="$1"; local adapter="$2"; local out="$3"
  echo "===== $label ====="
  if [ "$adapter" = "none" ]; then
    python src/eval/eval_code.py --out "$out"
  else
    python src/eval/eval_code.py --adapter "$adapter" --out "$out"
  fi
  echo -n "$label  " >> "$SUMMARY"
  python src/eval/score_code.py "$out" | tee -a "$SUMMARY"
  echo >> "$SUMMARY"
}

# 1) Baseline（基座，无 adapter）
run_one "[1/4] Baseline（无 adapter）" none outputs/code_samples_baseline.jsonl

# 2) Checkpoint-500
run_one "[2/4] SFT checkpoint-500" outputs/sft_coder7b/checkpoint-500 outputs/code_samples_ckpt500.jsonl

# 3) Checkpoint-1000
run_one "[3/4] SFT checkpoint-1000" outputs/sft_coder7b/checkpoint-1000 outputs/code_samples_ckpt1000.jsonl

# 4) Checkpoint-1500（= outputs/sft_coder7b/lora）
run_one "[4/4] SFT checkpoint-1500（= lora）" outputs/sft_coder7b/checkpoint-1500 outputs/code_samples_ckpt1500.jsonl

echo
echo "==================== 汇总（pass@1）===================="
cat "$SUMMARY"
echo "全部完成。逐题明细见各 *.scored.jsonl；汇总见 $SUMMARY"
