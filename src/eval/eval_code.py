"""
代码领域评测：HumanEval pass@1（真实执行打分，算法岗最认可指标）。
流程：
  1) 用模型对每个 HumanEval 问题做补全，写出 completions；
  2) 用 score_code.py 执行单元测试得到 pass@1。

HumanEval 评测器把我们的 `completion` 直接拼到 prompt 后面当成一个完整函数来跑单元测试。
因此 `completion` 必须是**纯函数体**，不能包含重复 `def` 签名行 / markdown 栅栏 / 解释文字。

默认以 bf16 加载（4090 24GB 足够装下 7B）；如显存紧张可加 --quantize 退回 4-bit。

两种评测模式（--mode）：
  fim  （默认，推荐）fill-in-the-middle 纯代码补全，base / SFT 同一协议，公平。
  chat （旧的复现用）chat template + "只输出函数体"系统提示。基座 instruct 模型常不遵守指令，
        导致 baseline 异常偏低，不要拿它当能力结论。

用法：
  python src/eval/eval_code.py --mode fim                      # FIM 评测基座模型（baseline）
  python src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora   # FIM 评测微调后
  python src/eval/eval_code.py --mode fim --quantize           # 显存紧张时 4-bit 推理
  python src/eval/eval_code.py --debug                         # 打印前 3 条清洗后的样本
  python src/eval/eval_code.py --limit 2                       # 只跑前 2 题（冒烟测试）
"""
import argparse
import json
import os
import re

# Linux / Ubuntu 22.04 缓存路径
MODEL_DIR = os.environ.get("MODEL_DIR", "model")
os.environ.setdefault("HF_HOME", MODEL_DIR)
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT

# 默认基座（用 run.sh 下载到 $MODEL_DIR）。评测其他基座用 --base 覆盖。
BASE = os.path.join(MODEL_DIR, "Qwen2.5-Coder-7B-Instruct")

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given function. "
    "Respond with ONLY the function body code (no explanations, no markdown, "
    "no test code, no repeated def line)."
)

# Qwen2.5-Coder 的 FIM 特殊 token
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"

ATTN = os.environ.get("LLM_ATTN", "sdpa")


def _strip_blank_lines(s: str) -> str:
    s = re.sub(r"^\s*\n", "", s)
    s = re.sub(r"\n\s*$", "", s)
    return s


def _func_name(line: str):
    m = re.match(r"(?:async\s+)?def\s+(\w+)", line.strip())
    return m.group(1) if m else None


def extract_body(raw: str, signature: str = None) -> str:
    """把模型原始输出清洗成纯函数体（拼到 HumanEval prompt 后面用）。"""
    text = raw

    # 1) 优先提取 ```python ... ``` 代码块
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        text = _strip_blank_lines(m.group(1))
    else:
        if "```" in text:
            text = _strip_blank_lines(text.split("```")[0])

    # 2) 仅当首行是「与 prompt 同名的函数签名」时才丢掉（prompt 里已有），
    #    嵌套辅助函数（不同名）一律保留。
    lines = text.split("\n")
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start < len(lines) and lines[start].lstrip().startswith(("def ", "async def ")):
        drop = False
        if signature:
            sig_name = _func_name(signature)
            comp_name = _func_name(lines[start])
            if sig_name and comp_name and sig_name == comp_name:
                drop = True
        if drop:
            lines = lines[:start] + lines[start + 1:]

    # 2.5) 截掉可运行脚本 boilerplate（if __name__ == '__main__' / doctest.testmod()）
    _MAIN_RE = re.compile(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:")
    _DOC_RE = re.compile(r"doctest\.testmod\(")
    cut = len(lines)
    for idx in range(start, len(lines)):
        if _MAIN_RE.match(lines[idx]) or _DOC_RE.search(lines[idx]):
            cut = idx
            break
    if cut < len(lines):
        lines = lines[:cut]

    body = "\n".join(lines).strip("\n")
    if not body:
        return ""

    # 3) 缩进归一（逐行减最小缩进，再整体缩进 4 空格）
    body = body.replace("\t", "    ")
    body_lines = body.split("\n")
    indents = [len(ln) - len(ln.lstrip()) for ln in body_lines if ln.strip()]
    min_indent = min(indents) if indents else 0
    norm_lines = []
    for ln in body_lines:
        if ln.strip():
            norm_lines.append("    " + ln[min_indent:])
        else:
            norm_lines.append("")
    body = "\n".join(norm_lines)

    # 4) 前置换行
    return "\n" + body


def main():
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import PeftModel
    from datasets import load_dataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default=None,
                    help="LoRA 适配器路径；留空则评测基座模型（baseline）")
    ap.add_argument("--out", default="outputs/code_samples.jsonl")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--quantize", action="store_true",
                    help="显存紧张时用 4-bit 量化加载（默认 bf16）")
    ap.add_argument("--debug", action="store_true", help="打印前 3 条清洗后的样本")
    ap.add_argument("--mode", default="fim", choices=["fim", "chat"])
    ap.add_argument("--limit", type=int, default=None,
                    help="只评测前 N 题（冒烟测试用，默认全部 164 题）")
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
    if args.adapter and os.path.exists(args.adapter):
        args.adapter = os.path.abspath(os.path.expanduser(args.adapter))
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter)
    else:
        model = base
        print("[baseline] 评测基座模型（无 adapter）")
    model.eval()

    # 新版 datasets/huggingface_hub 要求 namespace/name 格式，旧名 "openai_humaneval"
    # 会报 HfUriError: Repository id must be 'namespace/name'。统一用 "openai/openai_humaneval"。
    humaneval = load_dataset("openai/openai_humaneval", split="test")
    if args.limit:
        humaneval = humaneval.select(range(args.limit))

    samples = []
    total = len(humaneval)
    for i, prob in enumerate(humaneval, 1):
        if args.mode == "fim":
            prompt_text = f"{FIM_PREFIX}{prob['prompt']}{FIM_SUFFIX}{FIM_MIDDLE}"
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prob["prompt"]},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,            # 贪心，保证 pass@1 可复现
                temperature=1.0,
                top_p=1.0,
                repetition_penalty=1.1,
            )
        raw = tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        signature = prob["prompt"].split("\n", 1)[0]
        completion = extract_body(raw, signature=signature)
        samples.append({"task_id": prob["task_id"], "completion": completion})
        if args.debug and i <= 3:
            print(f"=== {prob['task_id']} raw ===\n{raw[:300]}\n=== cleaned ===\n{completion[:300]}\n")
        print(f"[{i}/{total}] 已生成 {prob['task_id']}  (mode={args.mode}, quantize={args.quantize})", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"生成 {len(samples)} 条补全 (mode={args.mode}) -> {args.out}")
    print("运行打分：python src/eval/score_code.py " + args.out)


if __name__ == "__main__":
    main()
