# code_Magicoder.jsonl（Chat 协议，非 FIM）微调前后效果对比

> 生成时间：2026-07-19 13:54:43
> 基座模型：/home/ubuntu/model/llm/model/Qwen2.5-Coder-7B-Instruct
> 训练协议：chat（Alpaca 指令格式，src/train/sft_qlora.py --protocol chat）
> 训练数据：data/code_Magicoder.jsonl（Magicoder-Evol-Instruct-110K，instruction/input/output 直读，无 FIM 构建）
> 评测协议：src/eval/eval_code.py --mode chat（HumanEval 指令遵循）
> 训练输出：outputs/sft_codeinstr1_chat/lora

## HumanEval pass@1 对比（--mode chat）

| 阶段 | 说明 | pass@1 |
|------|------|--------|
| 训练前 | 基座（无 LoRA） | 42.68% |
| 训练后 | 基座 + codeinstr1_chat LoRA | 28.66% |
| 变化 | 训练后 − 训练前 | -14.02 pp |

> 正值为提升；负值为下降。chat 评测下基座 baseline 通常偏低（instruct 模型不严格守指令），
> 故「前后同协议」的差值更能反映 chat 训练带来的指令遵循变化。
> 若想看对纯代码补全(FIM)的影响，可把本脚本两处 `--mode chat` 改为 `--mode fim` 重跑。
> 训练前样本若已存在（outputs/code_samples_codeinstr1_chat_base.jsonl）会直接复用，不再重跑基座评测。
