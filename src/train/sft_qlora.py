"""
实验 A-1：LoRA 指令微调（bf16） —— 单卡 RTX 4090 (24GB) / Ubuntu 22.04。
默认基座：Qwen2.5-Coder-7B-Instruct（代码专用，7B）。可换成 DeepSeek-Coder / Llama-3.x 等。

相比旧版（RTX 3060 12GB + 4-bit QLoRA）的变化（详见 排错记录.md 问题 16）：
  - 4-bit QLoRA → bf16 LoRA：24GB 足以把 7B 以 bf16 完整装下，省掉量化税，训练更快更准；
  - 序列长度 / batch / rank 全面上调（见下方配置）；
  - 去掉 Windows 专属 hack（D 盘缓存、页面文件、spawn 重复加载），改为 Linux 友好路径。
若显存紧张（如换更大基座），把下方 QUANTIZE 改回 True 即可退回 4-bit QLoRA。

# 可选加速（Ubuntu 22.04 强烈推荐）：装 flash-attn 后切换注意力实现
#   pip install flash-attn
#   export LLM_ATTN=flash_attention_2   # 脚本会自动读取，无需改代码
# 另可 export LLM_COMPILE=1 开启 torch.compile（首次编译略慢，约 +20~40%）。

用法：
  python src/train/sft_qlora.py
  python src/train/sft_qlora.py --model /path/to/Qwen2.5-Coder-7B-Instruct
  python src/train/sft_qlora.py --max_samples 2000   # 子集快速验证

消融实验（配合 run.sh --experiments）：
  python src/train/sft_qlora.py --tag E1 --rank 16 --lr 2e-4 --epochs 3 --max_samples 1000
  python src/train/sft_qlora.py --tag E2 --rank 32 --lr 2e-4 --epochs 3 --max_samples 1000
  python src/train/sft_qlora.py --tag E3 --rank 16 --lr 5e-4 --epochs 3 --max_samples 1000
  python src/train/sft_qlora.py --tag E4 --rank 16 --lr 2e-4 --epochs 3 --max_samples 5000
"""
import os
import json
import math
import sys
import argparse

# ---- 环境与路径（Linux / Ubuntu 22.04）----
# 模型/缓存目录：默认项目内 ./model（可用环境变量覆盖，便于挂到 /data 等大盘）。
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
# 与缓存共用同一目录，避免占满系统盘；外部设了 HF_HOME 则以外部为准。
os.environ.setdefault("HF_HOME", MODEL_DIR)
# HuggingFace 镜像：默认国内 hf-mirror；网络可达官方源时可设 HF_ENDPOINT="" 关闭。
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
# 减少 CUDA 显存碎片，训练更稳（可选）。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# 兼容性补丁：TRL 1.8.0 的 _patch_chunked_ce_lm_head 在 lm_head.forward 为
# functools.partial（accelerate 的 device_map 分派或 PEFT 包装导致）时会因
# original_forward.__func__ 报错崩溃。这里捕获该 AttributeError，跳过分块交叉熵
# 的签名补丁（退化为标准交叉熵，不影响正确性，仅略增显存占用）。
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

torch.cuda.set_device(0)   # 单卡 4090

# ---------------------- 实验配置（消融时改这里） ----------------------
# 默认基座（本地路径，由 run.sh 下载到 $MODEL_DIR/Qwen2.5-Coder-7B-Instruct）。
# 换基座：--model /path/to/model；或在 run.sh 里 export MODEL_DIR / MODEL。
MODEL_NAME = os.path.join(MODEL_DIR, "Qwen2.5-Coder-7B-Instruct")

# 训练协议：
#   "fim"  = fill-in-the-middle 纯代码补全，与 eval_code.py --mode fim 对齐（推荐，公平）
#   "chat" = 旧 Alpaca 指令格式（仅复现用）
TRAIN_PROTOCOL = "fim"
FIM_DATA_PATH = "data/magicoder_oss_fim.jsonl"      # build_fim_dataset.py 生成（Magicoder-OSS → FIM）
CHAT_DATA_PATH = "data/code_instructions.jsonl"     # 旧：CodeAlpaca 全量
DATA_PATH = FIM_DATA_PATH if TRAIN_PROTOCOL == "fim" else CHAT_DATA_PATH

OUTPUT_DIR = "outputs/sft_coder7b"
MAX_SEQ_LENGTH = 2048      # 4090 24GB：比 3060 的 1536 更宽松，覆盖更多长样本（可试 4096）
RANK = 32                  # 消融：16 / 32 / 64
LORA_ALPHA = 64            # 常见取 2*RANK
LR = 2e-4                  # 标准 LoRA-SFT 学习率（首要消融轴；注：4-bit QLoRA 上 2e-4 易灾难性遗忘，bf16 LoRA 下一般安全）
NUM_EPOCHS = 1
BATCH_SIZE = 4             # 4090 24GB + bf16 7B：单卡每步 4 条；想更大可试 8（相应调小 GRAD_ACCUM）
GRAD_ACCUM = 4             # 有效 batch = 4×4 = 16
SEED = 3407
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj"]
# ---------------------------------------------------------------------

# ── 量化开关 ────────────────────────────────────────────
# QUANTIZE=False : bf16 LoRA（默认，4090 推荐：无量化税、质量更高、更快）
# QUANTIZE=True  : 4-bit NF4 QLoRA（显存吃紧 / 跑更大基座时退回）
QUANTIZE = False

# 注意力实现：默认 sdpa（开箱即用，走 tensor core）；装了 flash-attn 后设 LLM_ATTN=flash_attention_2 提速约 1.5~2x
ATTN = os.environ.get("LLM_ATTN", "sdpa")
# 可选 torch.compile 加速（Ubuntu 下可用；首次会编译，启动略慢）
COMPILE = os.environ.get("LLM_COMPILE", "0") == "1"

# bnb_config / prepare_model_for_kbit_training 仅在 QUANTIZE=True 分支内惰性导入，
# 避免无谓 import bitsandbytes 触发本机缺失的 libnvJitLink.so.13 告警（bf16 路径根本用不到）。

# 数据集格式化函数放在模块顶层：即使 dataloader 多进程，子进程 import 模块时也能拿到它。
def format_example(ex):
    instr, inp, out = ex["instruction"], ex.get("input", ""), ex["output"]
    if inp:
        prompt = (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            f"completes the request.\n\n### Instruction:\n{instr}\n\n"
            f"### Input:\n{inp}\n\n### Response:\n"
        )
    else:
        prompt = (
            "Below is an instruction that describes a task. Write a response that "
            f"appropriately completes the request.\n\n### Instruction:\n{instr}\n\n"
            "### Response:\n"
        )
    return {"text": prompt + out + tokenizer.eos_token}


def _check_resume_compatible(ckpt_dir, *, num_train_epochs, per_device_train_batch_size,
                             gradient_accumulation_steps, num_samples):
    """续跑前校验：当前配置必须与 checkpoint 的 trainer_state.json 兼容。

    若不兼容（例如改过 per_device_train_batch_size / gradient_accumulation_steps /
    num_train_epochs），HuggingFace Trainer 会把『已保存的 global_step』误判为
    「已超过本 run 的每 epoch 步数」，导致训练 for 循环为空、一步不训直接 save_pretrained
    （见排错记录 问题 14）。这里提前报错退出，避免「看起来跑成功了其实啥也没训」。
    """
    state_path = os.path.join(ckpt_dir, "trainer_state.json")
    if not os.path.isfile(state_path):
        return  # 无 state 文件，交给 Trainer 自行处理
    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    # 复刻 transformers Trainer 的步数计算，得到「当前配置」下的总步数
    len_dataloader = math.ceil(num_samples / max(1, per_device_train_batch_size))
    num_update_steps_per_epoch = max(len_dataloader // max(1, gradient_accumulation_steps), 1)
    cur_max_steps = math.ceil(num_train_epochs * num_update_steps_per_epoch)

    ckpt_max_steps = state.get("max_steps")
    ckpt_num_epochs = state.get("num_train_epochs")
    # trainer_state 的 train_batch_size 不含 grad_accum，约等于 per_device * n_gpu
    ckpt_train_bs = state.get("train_batch_size")

    problems = []
    if ckpt_max_steps is not None and cur_max_steps != ckpt_max_steps:
        problems.append(
            f"总步数 max_steps 不一致：当前配置算得 {cur_max_steps}，"
            f"checkpoint 记录 {ckpt_max_steps}（有效 batch 变了："
            f"per_device_train_batch_size 或 gradient_accumulation_steps 被改过）"
        )
    if ckpt_num_epochs is not None and ckpt_num_epochs != num_train_epochs:
        problems.append(
            f"num_train_epochs 不一致：当前 {num_train_epochs}，checkpoint 记录 {ckpt_num_epochs}"
        )
    if ckpt_train_bs is not None and ckpt_train_bs != per_device_train_batch_size:
        problems.append(
            f"per_device_train_batch_size 不一致：当前 {per_device_train_batch_size}，"
            f"checkpoint 记录 {ckpt_train_bs}"
        )

    if problems:
        msg = (
            "\nXXX 拒绝续跑：当前配置与 checkpoint 不兼容，强行续跑会被 Trainer 判定为"
            "『已训完』而一步不训直接退出（见排错记录 问题 14）。\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\n解决：1. 把配置改回与 checkpoint 完全一致再续跑；或 2. "
            "删除 outputs 目录用新配置从头训练（推荐，配置与结果完全对应）。"
        )
        print(msg, file=sys.stderr)
        sys.exit(1)


def main():
    global tokenizer

    # CLI 覆盖：方便切换模型 / 协议 / 指定数据 / 冒烟小步数 / 指定输出目录
    #          消融实验：--rank / --lora_alpha / --lr / --epochs / --seed / --tag
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["fim", "chat"], default=TRAIN_PROTOCOL)
    ap.add_argument("--model", default=None, help="覆盖基座模型路径（默认 7B；已下载到 $MODEL_DIR）")
    ap.add_argument("--data", default=None, help="覆盖 DATA_PATH")
    ap.add_argument("--max_steps", type=int, default=0,
                    help=">0 时限制训练步数（冒烟测试用），0=按 num_train_epochs")
    ap.add_argument("--max_samples", type=int, default=0,
                    help=">0 时只取前 N 条训练（减少训练时间）；默认 0=用全部数据")
    ap.add_argument("--output_dir", default=None, help="覆盖 OUTPUT_DIR")
    # ---- 消融实验参数（不传则用模块顶层默认值）----
    ap.add_argument("--rank", type=int, default=RANK, help=f"LoRA rank（默认 {RANK}）")
    ap.add_argument("--lora_alpha", type=int, default=LORA_ALPHA,
                    help=f"LoRA alpha（默认 {LORA_ALPHA}，常见取 2*rank）")
    ap.add_argument("--lr", type=float, default=LR, help=f"学习率（默认 {LR}）")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                    help=f"训练轮数 num_train_epochs（默认 {NUM_EPOCHS}）")
    ap.add_argument("--seed", type=int, default=SEED, help=f"随机种子（默认 {SEED}）")
    ap.add_argument("--tag", default=None,
                    help="实验标签（如 E1/E2/E3/E4）；指定后输出目录变为 outputs/sft_<tag>，"
                         "便于消融实验批量管理。--output_dir 优先级更高。")
    args = ap.parse_args()

    protocol = args.protocol
    model_name = args.model or MODEL_NAME
    # 本地路径归一：消除 './model/...' 这类相对前缀（否则 transformers 会把它
    # 当成 HF repo id，目录缺失时抛 HFValidationError，报错极不友好）；
    # 若形如 repo/id 则原样交给 from_pretrained 在线拉取；否则明确报错。
    if args.model:
        if os.path.exists(args.model):
            model_name = os.path.abspath(os.path.expanduser(args.model))
        elif "/" in args.model:
            model_name = args.model
        else:
            raise FileNotFoundError(
                f"--model 指定的基座路径不存在：{os.path.abspath(args.model)}\n"
                f"请确认 run.sh 已成功下载基座模型（默认 ./model/Qwen2.5-Coder-7B-Instruct）。"
            )
    data_path = args.data or (FIM_DATA_PATH if protocol == "fim" else CHAT_DATA_PATH)

    # 消融超参：CLI 值覆盖全局默认
    rank = args.rank
    lora_alpha = args.lora_alpha
    lr = args.lr
    num_epochs = args.epochs
    seed = args.seed

    # 输出目录优先级：--output_dir > --tag > 默认
    if args.output_dir:
        output_dir = args.output_dir
    elif args.tag:
        output_dir = os.path.join("outputs", f"sft_{args.tag}")
    else:
        output_dir = OUTPUT_DIR

    # 打印实验配置（消融实验时便于日志追溯）
    print(f"[实验配置] tag={args.tag or 'N/A'} | rank={rank} | lora_alpha={lora_alpha} | "
          f"lr={lr} | epochs={num_epochs} | seed={seed} | max_samples={args.max_samples or 'ALL'}")
    print(f"[输出目录] {output_dir}")
    print(f"[数据] protocol={protocol} | data={data_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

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
        # bf16 LoRA（默认）：7B 以 bf16 装卡，吃满 4090 的 tensor core。
        # 注意：训练时不要传 device_map="auto" —— 它会触发 accelerate 分派，
        # 把 lm_head.forward 包成 functools.partial 并可能让部分参数留在 meta 设备，
        # 导致 TRL 的 _patch_chunked_ce_lm_head 崩溃、DPO 的参考模型拷贝报
        # "Cannot copy out of meta tensor"。交给 Trainer 自己把模型搬到 cuda:0 即可。
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation=ATTN,
        )
    model.config.use_cache = False
    print(f"[模型] dtype={model.dtype}, 是否4-bit量化={getattr(model, 'is_loaded_in_4bit', False)}, attn={ATTN}, compile={COMPILE}")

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

    dataset = load_dataset("json", data_files=data_path, split="train")
    total = len(dataset)

    # 子集训练：--max_samples > 0 时只取一部分，显著缩短训练时间（受硬件限制 / 快速验证用）。
    if args.max_samples and args.max_samples > 0:
        n = min(args.max_samples, total)
        dataset = dataset.shuffle(seed=seed).select(range(n))
        print(f"[子集] 仅用 {n}/{total} 条训练（--max_samples={args.max_samples}）")

    if protocol == "fim":
        # FIM jsonl 已含 "text" 字段（FIM 模板：<|fim_prefix|>..<|fim_suffix|><|fim_middle|>..），
        # 直接喂 SFT，跳过 format_example；只在末尾补 eos。
        eos = tokenizer.eos_token
        dataset = dataset.map(
            lambda ex, eos=eos: {"text": ex["text"] + eos},
            batched=False, num_proc=1,
        )
    else:
        dataset = dataset.map(format_example, batched=False, num_proc=1)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,   # TRL 1.x：tokenizer 参数已改名为 processing_class
        train_dataset=dataset,
        args=SFTConfig(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=num_epochs,
            learning_rate=lr,
            bf16=torch.cuda.is_bf16_supported(),   # 4090 原生支持 bf16
            fp16=not torch.cuda.is_bf16_supported(),
            logging_steps=1,
            # 标准 PyTorch AdamW：bf16 LoRA 在 24GB 4090 上无需 8-bit 优化器，
            # 且 adamw_8bit 依赖 bitsandbytes（需 libnvJitLink.so.13 / CUDA13，
            # 与本机 CUDA12 冲突），故改用 adamw_torch 彻底避开该依赖。
            optim="adamw_torch",
            gradient_checkpointing=True,    # 用计算换显存，允许更大 batch/seq；4090 上仍很稳
            dataloader_num_workers=4,       # Linux 多 worker 加速数据加载（Windows 上易卡死故原设 0）
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=seed,
            output_dir=output_dir,
            max_steps=args.max_steps if args.max_steps > 0 else -1,  # >0 用于冒烟小步数
            save_strategy="steps",
            save_steps=2000,
            save_total_limit=3,
            torch_compile=COMPILE,          # 由 Trainer 在 PEFT 之后编译（正确时机）
            report_to="none",   # 想用 wandb 可视化：先 pip install wandb 再改回 "wandb"
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
            dataset_num_proc=1,
        ),
    )

    # 续跑逻辑：若 OUTPUT_DIR 下已有 checkpoint-*，自动从最新一个续跑（断点续训）。
    # 想彻底重训：先删 outputs/sft_coder7b 再跑即可。
    resume_ckpt = get_last_checkpoint(output_dir)
    if resume_ckpt is not None:
        # 续跑前校验配置兼容性：有效 batch / epoch 不一致会导致 Trainer 误判已训完、
        # 一步不训直接存盘（见排错记录 问题 14）。不一致直接报错退出。
        _check_resume_compatible(
            resume_ckpt,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_samples=len(dataset),
        )
        print(f"[续跑] 检测到已有 checkpoint，将从 {resume_ckpt} 继续（跳过已训练步数）")
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        print("[从头] 未检测到 checkpoint，全新开始训练")
        trainer.train()
    model.save_pretrained(output_dir + "/lora")
    tokenizer.save_pretrained(output_dir + "/lora")
    print(f"Saved LoRA adapter -> {output_dir}/lora")


if __name__ == "__main__":
    main()
