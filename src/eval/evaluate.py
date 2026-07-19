"""
评估微调后的模型：
  - 自动指标：ROUGE-L（与参考回答对比）
  - GPT-4-as-judge：生成 (instruction, prediction, reference) 记录，供人工/强模型打分

默认以 bf16 加载（4090 24GB 足够装下 7B）；如显存紧张可加 --quantize 退回 4-bit。

用法：
  python src/eval/evaluate.py --adapter outputs/sft_coder7b/lora
  python src/eval/evaluate.py --base /path/to/base --adapter outputs/sft_coder7b/lora
"""
import argparse
import json
import os

# Linux / Ubuntu 22.04 缓存路径
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
os.environ.setdefault("HF_HOME", MODEL_DIR)
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel
from datasets import load_dataset
from rouge_score import rouge_scorer

BASE = os.path.join(MODEL_DIR, "Qwen2.5-Coder-7B-Instruct")
ATTN = os.environ.get("LLM_ATTN", "sdpa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default="outputs/sft_coder7b/lora")
    ap.add_argument("--test", default="data/code_instructions_sample.jsonl")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--quantize", action="store_true",
                    help="显存紧张时用 4-bit 量化加载（默认 bf16）")
    args = ap.parse_args()

    load_kwargs = dict(attn_implementation=ATTN, device_map="auto")
    if args.quantize:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        load_kwargs["quantization_config"] = bnb
    else:
        load_kwargs["dtype"] = torch.bfloat16

    # 本地路径归一，避免 './' 相对前缀被 transformers 当成 repo id 报 HFValidationError
    if os.path.exists(args.base):
        args.base = os.path.abspath(os.path.expanduser(args.base))
    elif "/" not in args.base:
        raise FileNotFoundError(f"--base 指定的基座路径不存在：{os.path.abspath(args.base)}")
    if os.path.exists(args.adapter):
        args.adapter = os.path.abspath(os.path.expanduser(args.adapter))
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    test = load_dataset("json", data_files=args.test, split="train")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rouge_sum = 0.0
    records = []

    for ex in test:
        prompt = ex["instruction"] + ("\n" + ex["input"] if ex.get("input") else "")
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        ref = ex["output"]
        r = scorer.score(ref, pred)["rougeL"].fmeasure
        rouge_sum += r
        records.append({
            "instruction": prompt,
            "prediction": pred,
            "reference": ref,
            "rougeL": round(r, 4),
        })

    avg = rouge_sum / max(len(test), 1)
    print(f"Average ROUGE-L: {avg:.4f}")
    with open("outputs/eval_results.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Wrote outputs/eval_results.jsonl (可用于 GPT-4-as-judge)")


if __name__ == "__main__":
    main()
