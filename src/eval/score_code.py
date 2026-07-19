"""
HumanEval pass@1 打分（Windows 兼容版，替代官方 evaluate-functional-correctness）。

为什么需要它：官方 human-eval 用 signal.setitimer / SIGALRM 做超时，而这两个
机制**在 Windows 上不存在**，会抛 AttributeError 被兜底捕获，导致 164 题每题都
判失败 -> 输出 pass@1=0.0。本脚本改用 subprocess + timeout（跨平台）真实执行
单元测试，得到正确分数。

用法：
  python src/eval/score_code.py outputs/code_samples.jsonl
  python src/eval/score_code.py outputs/code_samples.jsonl --timeout 5
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

from human_eval.data import read_problems


def build_check_program(problem: dict, completion: str) -> str:
    """拼出 human-eval 实际执行的程序：prompt + completion + 测试 + check 调用。"""
    return (
        problem["prompt"]
        + completion
        + "\n"
        + problem["test"]
        + "\n"
        + f"check({problem['entry_point']})"
    )


def run_one(check_program: str, timeout: float) -> bool:
    """用子进程执行，超时即判失败（Windows 安全的超时方式）。"""
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(check_program)
    try:
        r = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            timeout=timeout,
        )
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_file")
    ap.add_argument("--timeout", type=float, default=5.0,
                    help="单题执行超时（秒），默认 5")
    args = ap.parse_args()

    if not os.path.isfile(args.input_file):
        sys.exit(f"✗ 输入文件不存在：{args.input_file}\n"
                 f"  请先运行 eval_code.py 生成该文件（如："
                 f"python src/eval/eval_code.py --mode fim --base <模型> --out {args.input_file}）")

    problems = read_problems()  # 规范 HumanEval（含 prompt/test/entry_point）
    solutions = {}
    with open(args.input_file, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            solutions[s["task_id"]] = s["completion"]

    passed = 0
    total = 0
    statuses = {}  # task_id -> "pass"/"fail"
    for tid, p in problems.items():
        comp = solutions.get(tid)
        if comp is None:
            continue
        total += 1
        ok = run_one(build_check_program(p, comp), args.timeout)
        statuses[tid] = "pass" if ok else "fail"
        if ok:
            passed += 1

    pass1 = passed / total if total else 0.0
    print(f"scored {total} tasks | passed={passed} | pass@1 = {pass1 * 100:.2f}%")
    # 写回带结果的文件，便于后续做 baseline vs 微调后 对比
    out = args.input_file + ".scored.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for tid in statuses:
            f.write(json.dumps({"task_id": tid, "status": statuses[tid]}) + "\n")
    print("per-task output ->", out)


if __name__ == "__main__":
    main()
