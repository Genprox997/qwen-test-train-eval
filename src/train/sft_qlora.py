"""
实验 A-1：QLoRA 指令微调（4-bit） —— 单卡 RTX 3060 (12GB) 可运行。
默认基座：Qwen/Qwen2.5-Coder-7B-Instruct（代码专用）。可换成 DeepSeek-Coder / Llama-3.1-8B 等。

# 若使用 WSL2/Linux，可改为 unsloth（顶部替换 import，约 2x 提速）：
#   from unsloth import FastLanguageModel
#   model, tokenizer = FastLanguageModel.from_pretrained(model_name=MODEL_NAME,
#       max_seq_length=MAX_SEQ_LENGTH, dtype=None, load_in_4bit=True)
#   model = FastLanguageModel.get_peft_model(model, r=RANK, target_modules=TARGET,
#       lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
#       use_gradient_checkpointing="unsloth", random_state=SEED)
#   其余 SFTTrainer 部分一致。

用法：python src/train/sft_qlora.py
"""
import os
import json
import math
import sys
import argparse
# 使用 HuggingFace 国内镜像，加速模型权重下载（避免直连官方 CDN 超时）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 将模型/数据集缓存从 C 盘用户目录重定向到 D 盘，防止 C 盘空间不足导致下载失败
# （如需改到其他盘，改下面这个路径即可；已用 setdefault，外部设了 HF_HOME 则以外部为准）
os.environ.setdefault("HF_HOME", r"D:\hfcache")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# TRL 0.12+：dataset_text_field / max_length / dataset_num_proc 已移入 SFTConfig，
# 不再作为 SFTTrainer 的关键字参数（旧写法会报 TypeError）；字段名是 max_length（不是 max_seq_length）。
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# ---------------------- 实验配置（消融时改这里） ----------------------
# 本地路径：下载到 D:\hfcache 后离线加载（避开 HuggingFace Xet 在国内极慢）。
# 默认改用 1.5B 以大幅缩短训练时间：7B→1.5B 参数量约 1/4.7，每步耗时约 1/4~1/5，
#   16000 条从 ~8h 降到 ~1.5~2h；1.5B 的 4-bit 基线 HumanEval 约 55~60%（仍可信的代码模型）。
# 也可用 --model 覆盖；换回 7B：--model D:\hfcache\Qwen2.5-Coder-7B-Instruct
# 下载：modelscope download --model Qwen/Qwen2.5-Coder-1.5B-Instruct --local_dir D:\hfcache\Qwen2.5-Coder-1.5B-Instruct
#   （HuggingFace 镜像备用：set HF_ENDPOINT=https://hf-mirror.com && huggingface-cli download ... 同款 local-dir）
MODEL_NAME = r"D:\hfcache\Qwen2.5-Coder-1.5B-Instruct"

# 训练协议（见 EXPERIMENT_LOG 1.2 P1+P2）：
#   "fim"  = fill-in-the-middle 纯代码补全，与 eval_code.py --mode fim 对齐（推荐）
#   "chat" = 旧 Alpaca 指令格式（已证伪，仅复现用）
TRAIN_PROTOCOL = "fim"
FIM_DATA_PATH = "data/magicoder_oss_fim.jsonl"      # build_fim_dataset.py 生成（Magicoder-OSS-Instruct-75K → FIM）
CHAT_DATA_PATH = "data/code_instructions.jsonl"     # 旧：CodeAlpaca 全量
DATA_PATH = FIM_DATA_PATH if TRAIN_PROTOCOL == "fim" else CHAT_DATA_PATH

OUTPUT_DIR = "outputs/sft_coder7b"
MAX_SEQ_LENGTH = 1536           # 3060 12GB 防 OOM：覆盖绝大多数代码样本；超长样本被截断
RANK = 16                 # 消融：8 / 16 / 32 / 64
LORA_ALPHA = 16
LR = 1e-5                 # 消融：2e-4(旧,已证伪) / 1e-5(推荐)。强基座上 2e-4 触发灾难性遗忘(越训越差,见排错记录问题17)；降到 1e-5 缓解。
NUM_EPOCHS = 1
BATCH_SIZE = 8            # 3060 12GB 防 OOM：单卡每步只喂 1 条，激活显存减半
GRAD_ACCUM = 1            # 累计 8 步做 1 次更新 → 有效 batch 仍是 8（与之前 2×4 一致，训练动力学不变）
SEED = 3407
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj"]
# ---------------------------------------------------------------------

# ── 量化开关 ────────────────────────────────────────────
# QUANTIZE=True  : 4-bit NF4 QLoRA（原始配置；7B 装不进 12GB 必须，1.5B 也可用，显存更省）。
# QUANTIZE=False : 纯 bf16 LoRA（无反量化税，但 1.5B 上提速很小，见下方说明）。
# 已回退到 4-bit（原始配置）。说明：4-bit 权重仅【存储】省，矩阵乘仍在 fp16 下做，
#   所以 4-bit 与 bf16 每步算力几乎相同；「bf16 大幅提速」判断有误，回退后行为可预期、稳定。
QUANTIZE = False

# 可选加速（按风险从低到高依次开；当前均关闭，回退到最稳配置）：
#   COMPILE=True  : torch.compile，约 +20~40%。⚠️ 中文 Windows 必须先用 `set PYTHONUTF8=1`
#          启动 python，否则 torch inductor 读模板用 GBK 解码会 UnicodeDecodeError 崩溃。嫌麻烦就保持 False。
#          （已改为由 SFTConfig(torch_compile=COMPILE) 在 PEFT 之后编译，避免手动 compile 触发
#            TRL chunked-CE 补丁 AttributeError，见排错记录 问题18。）
#   ATTN="sdpa"  : PyTorch 内置高效注意力，无需装包；想再快可装 flash-attn 后改 "flash_attention_2"。
#          当前未启用（回退到默认注意力实现），需要时把下面 ATTN 设回 "sdpa" 并在模型加载处传入。
COMPILE = False
ATTN = "sdpa"
if QUANTIZE:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
else:
    bnb_config = None

# 数据集格式化函数放在模块顶层：即使 dataloader 用多进程，子进程 import 模块时也能拿到它，
# 且不会因为下面包了 __main__ 守卫而缺失。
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["fim", "chat"], default=TRAIN_PROTOCOL)
    ap.add_argument("--model", default=None, help="覆盖基座模型路径（默认 1.5B；换 7B 用 --model ...）")
    ap.add_argument("--data", default=None, help="覆盖 DATA_PATH")
    ap.add_argument("--max_steps", type=int, default=0,
                    help=">0 时限制训练步数（冒烟测试用），0=按 num_train_epochs")
    ap.add_argument("--max_samples", type=int, default=0,
                    help=">0 时只取前 N 条训练（减少训练时间）；默认 0=用全部数据")
    ap.add_argument("--output_dir", default=None, help="覆盖 OUTPUT_DIR")
    args = ap.parse_args()

    protocol = args.protocol
    model_name = args.model or MODEL_NAME
    data_path = args.data or (FIM_DATA_PATH if protocol == "fim" else CHAT_DATA_PATH)
    output_dir = args.output_dir or OUTPUT_DIR

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    if QUANTIZE:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            attn_implementation=ATTN,
        )
    else:
        # 1.5B 纯 bf16：直接吃 tensor core。注意 bf16 与 4-bit 的「每步矩阵乘」算力几乎相同，
        #    切 bf16 提速很小；真正能 squeeze 的是下面 attn/sdpa、compile、关 GC、数据加载。
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=ATTN,
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    print(f"[模型] dtype={model.dtype}, 是否4-bit量化={getattr(model, 'is_loaded_in_4bit', False)}, attn={ATTN}, compile={COMPILE}")
    # ⚠️ 不在这里手动 torch.compile：会让 base_model 变成 OptimizedModule，其 .forward 无 __func__，
    #    触发 TRL chunked-CE 补丁的 AttributeError。改为下方 SFTConfig(torch_compile=COMPILE)，
    #    由 Trainer 在 get_peft_model 之后、正确时机编译（补丁此时已用普通 bound method 打好）。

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

    dataset = load_dataset("json", data_files=data_path, split="train")
    total = len(dataset)

    # 子集训练：--max_samples > 0 时只取一部分，显著缩短训练时间（受硬件限制 / 快速验证用）。
    # 先以固定 seed 确定性打乱，再取前 N 条，避免直接取前 N 条带来的顺序偏差（数据非完全 iid）。
    if args.max_samples and args.max_samples > 0:
        n = min(args.max_samples, total)
        dataset = dataset.shuffle(seed=SEED).select(range(n))
        print(f"[子集] 仅用 {n}/{total} 条训练（--max_samples={args.max_samples}）")

    # dataset_num_proc=1：避免 Windows 下 datasets 多进程 spawn 子进程重复执行本脚本、
    # 再次 mmap 大模型权重导致“页面文件太小 (os 1455)”。数据量不大时几乎无影响。
    if protocol == "fim":
        # FIM jsonl 已含 "text" 字段（FIM 模板：<|fim_prefix|>..<|fim_suffix|><|fim_middle|>..），
        # 直接喂 SFT，跳过 format_example；只在末尾补 eos（与旧 chat 流水线一致）。
        # 注意：eos 用默认参数按值捕获，避免 datasets 多进程 worker 无法解析 main 局部变量 tokenizer。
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
        # TRL 0.12+：数据集格式化相关参数都放进 SFTConfig（不再作为 SFTTrainer 的关键字参数）
        args=SFTConfig(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            warmup_steps=10,
            num_train_epochs=NUM_EPOCHS,
            learning_rate=LR,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            gradient_checkpointing=True,    # 3060 12GB 防 OOM 关键：用计算换显存，显著降低激活峰值（原始配置）
            dataloader_num_workers=0,      # 默认单进程（Windows 多 worker 偶发卡死；需更快数据加载再调大）
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=SEED,
            output_dir=output_dir,
            max_steps=args.max_steps if args.max_steps > 0 else -1,  # >0 用于冒烟小步数
            save_strategy="steps",         # 每 500 步存一次 checkpoint
            save_steps=500,
            save_total_limit=10,            # 最多保留 10 个，避免占满磁盘；再 OOM 可直接续跑
            torch_compile=COMPILE,          # 由 Trainer 在 PEFT 之后编译（正确时机），替代手动 torch.compile
            report_to="none",   # 想用 wandb 可视化：先 pip install wandb 再改回 "wandb"
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
            dataset_num_proc=1,
        ),
    )

    # 续跑逻辑：若 OUTPUT_DIR 下已有 checkpoint-*，自动从最新的一个续跑（断点续训），
    # 跳过已训练的步数；否则正常从头训练。
    # 注意：Trainer 默认不会可靠地自动续跑，必须显式传 resume_from_checkpoint。
    # 想彻底重训：先 rmdir outputs\sft_coder7b 再跑即可（get_last_checkpoint 找不到就全新开始）。
    resume_ckpt = get_last_checkpoint(output_dir)
    if resume_ckpt is not None:
        # 续跑前校验配置兼容性：若当前配置与 checkpoint 的有效 batch / epoch 不一致，
        # Trainer 会把「已保存的 global_step」误判为已超过本 run 的每 epoch 步数，
        # 导致训练循环空转、一步不训直接存盘（见排错记录 问题 14）。不一致直接报错退出。
        _check_resume_compatible(
            resume_ckpt,
            num_train_epochs=NUM_EPOCHS,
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
