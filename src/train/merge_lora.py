"""
把 LoRA 适配器合并回基座模型，便于推理 / 评估 / 部署。

用法：
  python src/train/merge_lora.py
  python src/train/merge_lora.py --base /path/to/base --adapter outputs/sft_coder7b/lora --out outputs/merged
"""
import os
import argparse

# Linux / Ubuntu 22.04 缓存路径
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
os.environ.setdefault("HF_HOME", MODEL_DIR)
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 默认基座（用 run.sh 下载到 $MODEL_DIR）
BASE = os.path.join(MODEL_DIR, "Qwen2.5-Coder-7B-Instruct")
LORA = "outputs/sft_coder7b/lora"
OUT = "outputs/merged"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default=LORA)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    # 本地路径归一，避免 './' 相对前缀被 transformers 当成 repo id 报 HFValidationError
    if os.path.exists(args.base):
        args.base = os.path.abspath(os.path.expanduser(args.base))
    elif "/" not in args.base:
        raise FileNotFoundError(f"--base 指定的基座路径不存在：{os.path.abspath(args.base)}")
    if os.path.exists(args.adapter):
        args.adapter = os.path.abspath(os.path.expanduser(args.adapter))
    args.out = os.path.abspath(os.path.expanduser(args.out))
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, dtype="auto", device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Merged model saved -> {args.out}")


if __name__ == "__main__":
    main()
