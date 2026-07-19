# code_Magicoder.jsonl 微调前后效果对比

> 生成时间：2026-07-19 12:50:31
> 基座模型：/home/ubuntu/model/llm/model/Qwen2.5-Coder-7B-Instruct
> 训练数据：data/code_Magicoder.jsonl（Magicoder-Evol-Instruct-110K）-> FIM 协议（build_fim_dataset.py --local）
> 评测协议：src/eval/eval_code.py --mode fim（HumanEval FIM，与训练协议一致）
> 训练输出：outputs/sft_codeinstr1/lora

## HumanEval pass@1 对比

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（无 LoRA） | 72.56% |
| 训练后 | 基座 + codeinstr1 LoRA | 71.95% |
| 变化 | 训练后 − 训练前 | -0.61 pp |

> 正值为提升；负值为下降（可能过拟合或训练/评测协议错配，参考 排错记录 问题 19/20）。
> 训练前样本若已存在（outputs/code_samples_base.jsonl）会直接复用，不再重跑基座评测。
