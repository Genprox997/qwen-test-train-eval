"""
代码领域评测：HumanEval pass@1（真实执行打分，算法岗最认可指标）。
流程：
  1) 用模型对每个 HumanEval 问题做补全，写出 completions；
  2) 用官方 human-eval 包执行单元测试得到 pass@1。

HumanEval 评测器的工作方式：它持有每张题的 `prompt`（含函数签名+docstring），
把我们的 `completion` 直接拼到 prompt 后面当成一个完整函数来跑单元测试。
因此 `completion` 必须是**纯函数体**，不能包含：
  - 重复的 `def ...` 签名行（prompt 里已经有了）
  - markdown 代码栅栏 ```python ... ```
  - 解释性文字、测试代码、尾巴乱码

安装打分器：pip install human-eval
运行打分：  python src/eval/score_code.py outputs/code_samples.jsonl
           （注意：不要用官方 evaluate-functional-correctness，Windows 上会因
            signal 超时机制失效而恒输出 pass@1=0.0，见 score_code.py 头部说明）

两种评测模式（--mode）：
  fim  （默认，推荐）fill-in-the-middle 纯代码补全。直接用基座模型的原生强项做
        函数体续写，base / SFT 在同一协议下比较，不被"是否遵守指令格式"干扰。
        格式：<|fim_prefix|>{prompt}<|fim_suffix|><|fim_middle|> 然后生成函数体。
  chat （旧的复现用）用 chat template + "只输出函数体"系统提示。注意：该模式下
        基座 instruct 模型常不遵守指令、重复写 def 签名，导致 baseline 异常偏低，
        SFT 的增益里混入"格式遵循"成分（详见排错记录 问题 16），不要拿它当能力结论。

用法：
  python src/eval/eval_code.py --mode fim                      # FIM 评测基座模型（baseline）
  python src/eval/eval_code.py --mode fim --adapter outputs/sft_coder7b/lora   # FIM 评测微调后
  python src/eval/eval_code.py --mode chat                     # 复现旧的 chat 模式结果
  python src/eval/eval_code.py --debug                         # 打印前 3 条清洗后的样本
  python src/eval/eval_code.py --limit 2                       # 只跑前 2 题（冒烟测试，省时）
"""
import argparse
import json
import os
import re

# 使用 HuggingFace 国内镜像；模型缓存重定向到 D 盘（与训练脚本保持一致）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("HF_HOME", r"D:\hfcache")

# 重型依赖在函数内延迟导入，便于无 torch 环境也能 import 本模块做单元测试


# 本地模型路径（用 ModelScope 下载到 D:\hfcache，离线推理）。
# 默认已对齐到当前训练基座 1.5B；若评测其他基座用 --base 覆盖。
BASE = r"D:\hfcache\Qwen2.5-Coder-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given function. "
    "Respond with ONLY the function body code (no explanations, no markdown, "
    "no test code, no repeated def line)."
)

# Qwen2.5-Coder 的 FIM 特殊 token（已核实词表：151659/151660/151661，无 begin/end）
# 格式：<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>  -> 生成 middle
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"


def _strip_blank_lines(s: str) -> str:
    """只去掉首尾的空行，保留首行内容的缩进（不能用 .strip()，否则会吃掉
    首行前面的缩进空格）。"""
    s = re.sub(r"^\s*\n", "", s)
    s = re.sub(r"\n\s*$", "", s)
    return s


def _func_name(line: str):
    """从 def 行里取出函数名（用于判断是不是外层签名被重写）。"""
    m = re.match(r"(?:async\s+)?def\s+(\w+)", line.strip())
    return m.group(1) if m else None


def extract_body(raw: str, signature: str = None) -> str:
    """把模型原始输出清洗成纯函数体（拼到 HumanEval prompt 后面用）。

    HumanEval 评测器执行时是 `prompt + completion` 直接拼接，因此 completion
    必须是「以换行开头、函数体层级（4 空格）缩进」的纯代码。

    signature: 该题 prompt 的第一行（函数签名）。仅当模型又把「同一个函数」
    的签名重写了一遍时才丢弃该行，避免误删嵌套的辅助函数（如 def is_prime）。
    """
    text = raw

    # 1) 优先提取 ```python ... ``` 代码块
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        text = _strip_blank_lines(m.group(1))
    else:
        # 没有成对栅栏时，去掉残留的单个 ``` 及其之后的内容
        if "```" in text:
            text = _strip_blank_lines(text.split("```")[0])

    # 2) 仅当首行是「与 prompt 同名的函数签名」时才丢掉（prompt 里已有），
    #    嵌套辅助函数（不同名）一律保留。
    #    注意：模型常在开头多输出一个换行，所以要跳过前置空行再判断首行。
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

    # 2.5) 截掉训练数据常见的「可运行脚本」boilerplate：
    #     `if __name__ == '__main__':` 及其之后全部内容，以及孤立的
    #     `doctest.testmod()`。CodeAlpaca 样本常带 main 守卫 / doctest /
    #     示例 print，黏到函数体之后会让 HumanEval 的精确单测失败；评测只
    #     要函数体本身。（见 排错记录.md 问题 17）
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

    # 3) 缩进归一（稳健）：逐行计算最小缩进并减去，再整体缩进 4 空格。
    #    必须用「逐行减最小缩进」而 NOT textwrap.dedent —— dedent 只去掉所有行
    #    共有的最小缩进，当模型输出缩进不一致（如部分 4 格、部分 8 格，FIM 续写
    #    + LoRA 常见）时无法拉平，会留下 4/8 混排 -> IndentationError -> 单测
    #    失败（虚假低分）。逐行减最小缩进可保证相对层级不变且整体一致。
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

    # 4) 前置换行：保证拼到 prompt 后面时函数体另起一行。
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
    ap.add_argument("--debug", action="store_true", help="打印前 3 条清洗后的样本")
    ap.add_argument("--mode", default="fim", choices=["fim", "chat"],
                    help="fim=fill-in-the-middle 纯代码补全（默认，公平）; "
                         "chat=旧的 chat+系统提示（复现用，baseline 会偏低）")
    ap.add_argument("--limit", type=int, default=None,
                    help="只评测前 N 题（冒烟测试用，默认全部 164 题）")
    args = ap.parse_args()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map="auto"
    )
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter)
    else:
        model = base
        print("[baseline] 评测基座模型（无 adapter）")
    model.eval()

    humaneval = load_dataset("openai_humaneval", split="test")
    if args.limit:
        humaneval = humaneval.select(range(args.limit))

    samples = []
    total = len(humaneval)
    for i, prob in enumerate(humaneval, 1):
        if args.mode == "fim":
            # fill-in-the-middle 纯代码补全：前缀=HumanEval prompt（函数签名+docstring），
            # 后缀=空，让模型直接续写函数体。base / SFT 同一协议，公平。
            prompt_text = f"{FIM_PREFIX}{prob['prompt']}{FIM_SUFFIX}{FIM_MIDDLE}"
        else:
            # 旧 chat 模式（复现用）：用 chat template 包裹，避免 instruct 模型退化成只输出换行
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
                repetition_penalty=1.1,     # 打断 4-bit 模型的"换行死循环"
            )
        # skip_special_tokens=True：丢掉 FIM 等所有特殊 token，只留生成的函数体代码
        raw = tokenizer.decode(
            out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        # 把 prompt 首行（函数签名）一并传入，用于判断是否重写了外层签名
        signature = prob["prompt"].split("\n", 1)[0]
        completion = extract_body(raw, signature=signature)
        samples.append({"task_id": prob["task_id"], "completion": completion})
        if args.debug and i <= 3:
            print(f"=== {prob['task_id']} raw ===\n{raw[:300]}\n=== cleaned ===\n{completion[:300]}\n")
        print(f"[{i}/{total}] 已生成 {prob['task_id']}  (mode={args.mode})", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"生成 {len(samples)} 条补全 (mode={args.mode}) -> {args.out}")
    print("运行打分：python src\\eval\\score_code.py " + args.out)


if __name__ == "__main__":
    main()
