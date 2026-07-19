"""
实验 A-2：DPO 偏好对齐（bf16 LoRA） —— 单卡 RTX 4090 (24GB) / Ubuntu 22.04。
输入：偏好数据集 JSONL，字段 {prompt, chosen, rejected}。
注意：ref_model=None 时，TRL 会用训练初始权重作为参考模型（最省显存）。

相比旧版（RTX 3060 12GB + 4-bit QLoRA）的变化（详见 排错记录.md 问题 16）：
  - 4-bit QLoRA → bf16 LoRA；序列 / batch / rank 上调；Linux 路径。
若显存紧张，把 QUANTIZE 改回 True 走 4-bit QLoRA。

用法：
  python src/train/dpo_qlora.py
  python src/train/dpo_qlora.py --model /path/to/Qwen2.5-Coder-7B-Instruct
  python src/train/dpo_qlora.py --data data/my_preferences.jsonl

消融实验（配合 run.sh --experiments，基于 E1 merged 模型）：
  python src/train/dpo_qlora.py --tag D1 --model outputs/merged_E1 --beta 0.1  --lr 5e-5
  python src/train/dpo_qlora.py --tag D2 --model outputs/merged_E1 --beta 0.05 --lr 5e-5
  python src/train/dpo_qlora.py --tag D3 --model outputs/merged_E1 --beta 0.5  --lr 5e-5
"""
import os
import argparse

# ---- 环境与路径（Linux / Ubuntu 22.04）----
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
os.environ.setdefault("HF_HOME", MODEL_DIR)
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset

# 兼容性补丁：同 sft_qlora.py（TRL 1.8.0 _patch_chunked_ce_lm_head 对 partial 崩溃）。
import functools as _ft
try:
    import trl.trainer.sft_trainer as _sft_mod
    _orig_patch_ce = _sft_mod._patch_chunked_ce_lm_head
    def _safe_patch_ce(target, chunk_size=None, is_vlm=False):
        try:
            return _orig_patch_ce(target, chunk_size=chunk_size, is_vlm=is_vlm)
        except AttributeError:
            return
    _sft_mod._patch_chunked_ce_lm_head = _safe_patch_ce
    import trl.trainer.dpo_trainer as _dpo_mod
    if hasattr(_dpo_mod, "_patch_chunked_ce_lm_head"):
        _dpo_mod._patch_chunked_ce_lm_head = _safe_patch_ce
except Exception:
    pass

torch.cuda.set_device(0)

# ---------------------- 实验配置（消融时改这里） ----------------------
MODEL_NAME = os.path.join(MODEL_DIR, "Qwen2.5-Coder-7B-Instruct")
DATA_PATH = "data/code_preferences_sample.jsonl"   # 换成你自己的代码偏好数据
OUTPUT_DIR = "outputs/dpo_coder7b"
MAX_SEQ_LENGTH = 2048
RANK = 32
LORA_ALPHA = 64
BETA = 0.1               # DPO 温度，消融：0.05 / 0.1 / 0.5
LR = 5e-5                # DPO 学习率通常比 SFT 小
NUM_EPOCHS = 1
BATCH_SIZE = 4
GRAD_ACCUM = 4
SEED = 3407
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj"]
# ---------------------------------------------------------------------

QUANTIZE = False
ATTN = os.environ.get("LLM_ATTN", "sdpa")

# bnb_config / prepare_model_for_kbit_training 仅在 QUANTIZE=True 分支内惰性导入，
# 避免无谓 import bitsandbytes 触发本机缺失的 libnvJitLink.so.13 告警（bf16 路径根本用不到）。


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="覆盖基座模型路径（可指向 SFT merged 模型）")
    ap.add_argument("--data", default=None, help="覆盖偏好数据路径")
    ap.add_argument("--output_dir", default=None, help="覆盖 OUTPUT_DIR")
    # ---- 消融实验参数（不传则用模块顶层默认值）----
    ap.add_argument("--beta", type=float, default=BETA, help=f"DPO beta 温度（默认 {BETA}）")
    ap.add_argument("--lr", type=float, default=LR, help=f"学习率（默认 {LR}）")
    ap.add_argument("--rank", type=int, default=RANK, help=f"LoRA rank（默认 {RANK}）")
    ap.add_argument("--lora_alpha", type=int, default=LORA_ALPHA,
                    help=f"LoRA alpha（默认 {LORA_ALPHA}）")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                    help=f"训练轮数（默认 {NUM_EPOCHS}）")
    ap.add_argument("--seed", type=int, default=SEED, help=f"随机种子（默认 {SEED}）")
    ap.add_argument("--tag", default=None,
                    help="实验标签（如 D1/D2/D3）；指定后输出目录变为 outputs/dpo_<tag>，"
                         "便于消融实验批量管理。--output_dir 优先级更高。")
    args = ap.parse_args()

    model_name = args.model or MODEL_NAME
    # 本地路径归一：消除 './' 前缀隐患；repo/id 形式原样交给 from_pretrained；否则报错。
    if args.model:
        if os.path.exists(args.model):
            model_name = os.path.abspath(os.path.expanduser(args.model))
        elif "/" in args.model:
            model_name = args.model
        else:
            raise FileNotFoundError(
                f"--model 指定的基座路径不存在：{os.path.abspath(args.model)}\n"
                f"请确认基座模型已下载（或 SFT 合并产物 outputs/merged_E1 存在）。"
            )
    data_path = args.data or DATA_PATH

    # 消融超参：CLI 值覆盖全局默认
    beta = args.beta
    lr = args.lr
    rank = args.rank
    lora_alpha = args.lora_alpha
    num_epochs = args.epochs
    seed = args.seed

    # 输出目录优先级：--output_dir > --tag > 默认
    if args.output_dir:
        output_dir = args.output_dir
    elif args.tag:
        output_dir = os.path.join("outputs", f"dpo_{args.tag}")
    else:
        output_dir = OUTPUT_DIR

    # 打印实验配置（消融实验时便于日志追溯）
    print(f"[实验配置] tag={args.tag or 'N/A'} | beta={beta} | lr={lr} | rank={rank} | "
          f"lora_alpha={lora_alpha} | epochs={num_epochs} | seed={seed}")
    print(f"[输出目录] {output_dir}")
    print(f"[模型] {model_name}")
    print(f"[数据] {data_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    # Qwen2.5-Coder 未定义 bos_token（bos_token_id 为 None），TRL 的 tokenize_row 会在每条
    # 序列头部拼入 bos_token_id；若为 None 则拼入 None，导致后续 collate 报
    # "TypeError: 'NoneType' object cannot be interpreted as an integer"。用 eos_token 顶上即可。
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token

    if QUANTIZE:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=ATTN,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # bf16 LoRA（默认）：不要传 device_map="auto"（理由同 sft_qlora.py），
        # 否则参考模型会落在 meta 设备，DPOTrainer 初始化时 ref_param.data.copy_ 直接崩。
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation=ATTN,
        )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        target_modules=TARGET,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data = load_dataset("json", data_files=data_path, split="train")

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,           # 用初始权重作参考，省显存
        args=DPOConfig(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=num_epochs,
            learning_rate=lr,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=1,
            # 同 sft：用标准 AdamW，避开 bitsandbytes 的 CUDA13 依赖
            optim="adamw_torch",
            dataloader_num_workers=4,
            seed=seed,
            output_dir=output_dir,
            report_to="none",     # 想用 wandb 可视化：先 pip install wandb 再改回 "wandb"
            beta=beta,
            max_length=MAX_SEQ_LENGTH,
            # 关键：DPO 要算 policy + reference 两次前向，激活占用比 SFT 高一截；
            # 不开 gradient_checkpointing 在 24GB 上极可能 OOM。用计算换显存，与 SFT 对齐。
            gradient_checkpointing=True,
            # TRL 1.x 已移除 max_prompt_length，只用 max_length
        ),
        train_dataset=data,
        processing_class=tokenizer,   # TRL 1.x：tokenizer 参数已改名为 processing_class
    )

    dpo_trainer.train()
    model.save_pretrained(output_dir + "/lora")
    tokenizer.save_pretrained(output_dir + "/lora")
    print(f"Saved DPO LoRA adapter -> {output_dir}/lora")


if __name__ == "__main__":
    main()
