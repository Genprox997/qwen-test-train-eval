"""
评估微调后的模型：
  - 自动指标：ROUGE-L（与参考回答对比）
  - GPT-4-as-judge：生成 (instruction, prediction, reference) 记录，供人工/强模型打分

用法：python src/eval/evaluate.py --adapter outputs/sft_coder7b/lora
"""
import argparse
import json
import os

# 使用 HuggingFace 国内镜像；模型缓存重定向到 D 盘（与训练脚本保持一致）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("HF_HOME", r"D:\hfcache")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel
from datasets import load_dataset
from rouge_score import rouge_scorer


def main():
    ap = argparse.ArgumentParser()
    # 本地模型路径（用 ModelScope 下载到 D:\hfcache，离线推理）
    ap.add_argument("--base", default=r"D:\hfcache\Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--adapter", default="outputs/sft_coder7b/lora")
    ap.add_argument("--test", default="data/code_instructions_sample.jsonl")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map="auto"
    )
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
