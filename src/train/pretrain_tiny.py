"""
实验 B：TinyLLaMA 从零预训练（~85M），演示完整预训练管线：
  (1) 训练 BPE tokenizer -> (2) 语料 tokenize -> (3) causal LM 训练。
单卡 RTX 3060 可跑；代码可无缝扩展到多卡（accelerate launch）。

依赖语料：data/pretrain_corpus.txt，每行一个文档（建议几十 MB 起步）。

用法：python src/train/pretrain_tiny.py
"""
import os
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    LlamaConfig,
)
from datasets import load_dataset

CORPUS_PATH = "data/pretrain_corpus.txt"
VOCAB_SIZE = 32000
MAX_LENGTH = 512
OUTPUT_DIR = "outputs/tinyllama"
TOKENIZER_OUT = "outputs/tinyllama_tokenizer"


def train_tokenizer():
    """训练一个 BPE tokenizer。"""
    os.makedirs(TOKENIZER_OUT, exist_ok=True)
    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel()
    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<s>", "<pad>", "</s>"],
    )

    def corpus_iter():
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                yield line

    tok.train_from_iterator(corpus_iter(), trainer)
    tok.save(os.path.join(TOKENIZER_OUT, "tokenizer.json"))
    # 生成兼容 HF 的 tokenizer 文件
    tok.save(os.path.join(TOKENIZER_OUT, "tokenizer.json"))
    return tok


def build_model(vocab_size):
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=512,
        intermediate_size=1360,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=MAX_LENGTH,
        bos_token_id=0,
        eos_token_id=2,
        pad_token_id=1,
    )
    return AutoModelForCausalLM.from_config(cfg)


def pretrain():
    train_tokenizer()
    hf_tok = AutoTokenizer.from_pretrained(TOKENIZER_OUT)

    raw = load_dataset("text", data_files=CORPUS_PATH, split="train")

    def tokenize(batch):
        return hf_tok(
            batch["text"], truncation=True, max_length=MAX_LENGTH
        )

    tokenized = raw.map(tokenize, batched=True, num_proc=2)

    model = build_model(VOCAB_SIZE)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=3e-3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_steps=500,
        seed=3407,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(hf_tok, mlm=False),
    )
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    hf_tok.save_pretrained(OUTPUT_DIR)
    print(f"TinyLLaMA saved -> {OUTPUT_DIR}")


if __name__ == "__main__":
    pretrain()
