"""
把 QLoRA 适配器合并回基座模型，便于推理 / 评估 / 部署。

用法：python src/train/merge_lora.py
"""
import os

# 使用 HuggingFace 国内镜像；模型缓存重定向到 D 盘（与训练脚本保持一致）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("HF_HOME", r"D:\hfcache")

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 本地基座模型路径（用 ModelScope 下载到 D:\hfcache）
# 如需换回在线仓库，改为 "Qwen/Qwen2.5-Coder-7B-Instruct"
BASE = r"D:\hfcache\Qwen2.5-Coder-7B-Instruct"
LORA = "outputs/sft_coder7b/lora"
OUT = "outputs/merged"


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype="auto",
                                                 device_map="auto")
    model = PeftModel.from_pretrained(base, LORA)
    model = model.merge_and_unload()
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print(f"Merged model saved -> {OUT}")


if __name__ == "__main__":
    main()
