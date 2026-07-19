"""
实验 A-2：DPO 偏好对齐（4-bit QLoRA） —— 单卡 RTX 3060 (12GB)。
输入：偏好数据集 JSONL，字段 {prompt, chosen, rejected}。
注意：ref_model=None 时，TRL 会用训练初始权重作为参考模型（最省显存）。

用法：python src/train/dpo_qlora.py
"""
import os
# 使用 HuggingFace 国内镜像，加速模型权重下载（避免直连官方 CDN 超时）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 将模型/数据集缓存从 C 盘用户目录重定向到 D 盘，防止 C 盘空间不足导致下载失败
os.environ.setdefault("HF_HOME", r"D:\hfcache")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

# ---------------------- 实验配置（消融时改这里） ----------------------
# 本地路径：用 ModelScope 下载到 D:\hfcache 后离线加载（避开 HuggingFace Xet 在国内极慢）
# 原始 HuggingFace 仓库名（如需换回在线下载）："Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_NAME = r"D:\hfcache\Qwen2.5-Coder-7B-Instruct"
DATA_PATH = "data/code_preferences_sample.jsonl"   # 换成你自己的代码偏好数据
OUTPUT_DIR = "outputs/dpo_coder7b"
MAX_SEQ_LENGTH = 2048
RANK = 16
LORA_ALPHA = 16
BETA = 0.1               # DPO 温度，消融：0.05 / 0.1 / 0.5
LR = 5e-5                # DPO 学习率通常比 SFT 小
NUM_EPOCHS = 1
BATCH_SIZE = 2
GRAD_ACCUM = 4
SEED = 3407
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj"]
# ---------------------------------------------------------------------

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    # Qwen2.5-Coder 未定义 bos_token（bos_token_id 为 None），TRL 的 tokenize_row 会在每条
    # 序列头部拼入 bos_token_id；若为 None 则拼入 None，导致后续 collate 报
    # "TypeError: 'NoneType' object cannot be interpreted as an integer"。用 eos_token 顶上即可。
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data = load_dataset("json", data_files=DATA_PATH, split="train")

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,           # 用初始权重作参考，省显存
        # TRL 1.x 的 DPOTrainer 需要 DPOConfig（而非 TrainingArguments），
        # 否则会因缺少对应字段报错；beta/max_length 放进 DPOConfig。
        # 注意：tokenizer 参数已改名为 processing_class；max_prompt_length 在 1.x 已移除，只用 max_length。
        args=DPOConfig(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=NUM_EPOCHS,
            learning_rate=LR,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            seed=SEED,
            output_dir=OUTPUT_DIR,
            report_to="none",     # 想用 wandb 可视化：先 pip install wandb 再改回 "wandb"
            beta=BETA,
            max_length=MAX_SEQ_LENGTH,
        ),
        train_dataset=data,
        processing_class=tokenizer,   # TRL 1.x：tokenizer 参数已改名为 processing_class
    )

    dpo_trainer.train()
    model.save_pretrained(OUTPUT_DIR + "/lora")
    tokenizer.save_pretrained(OUTPUT_DIR + "/lora")
    print(f"Saved DPO LoRA adapter -> {OUTPUT_DIR}/lora")


if __name__ == "__main__":
    main()
