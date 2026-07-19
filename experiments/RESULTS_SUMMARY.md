# 消融实验结果汇总（自动生成，已按 experiments/logs 实际运行补齐 E5/E6/D4）

> 生成时间：2026-07-19 08:37:05（已手动校对，与 experiments/logs 实际运行一致）
> 实验时间戳：20260718_232100
> 运行环境：Ubuntu 22.04, 单卡 RTX 4090 (24GB), bf16 LoRA, Qwen2.5-Coder-7B-Instruct
> FIM 评测协议：src/eval/eval_code.py --mode fim（base/SFT 同协议）
> 打分器：src/eval/score_code.py（跨平台，subprocess+timeout）

## Baseline（预微调）

| 检查项 | 取值 |
|--------|------|
| HumanEval pass@1 | 72.56% |
| 日志 | `experiments/logs/BASELINE_20260718_232100.log` |

## 一、SFT 消融（训练协议=FIM，数据=magicoder_oss_fim.jsonl）

| 实验 | rank | lr | epochs | 数据量(max_samples) | HumanEval pass@1 | 末轮 train_loss | 备注 | 状态 |
|------|------|----|--------|---------------------|------------------|-----------------|------|------|
| E1 | 16 | 2e-4 | 3 | 5000 | 72.56% | 0.554 | 基线 | OK |
| E2 | 32 | 2e-4 | 3 | 5000 | 67.07% | 0.5133 | rank 翻倍 | OK |
| E3 | 64 | 2e-4 | 3 | 5000 | 74.39% | 0.4636 | rank 翻倍（最佳） | OK |
| E4 | 16 | 5e-4 | 3 | 5000 | 73.17% | 0.4724 | 高 lr | OK |
| E5 | 16 | 1e-4 | 3 | 5000 | 64.63% | 0.5955 | 低 lr（欠拟合） | OK |
| E6 | 16 | 2e-4 | 3 | 30000 | 56.10% | 0.544 | 数据扩到 30k（塌方） | OK |

## 二、DPO 消融（beta 温度，基座=merged_E1）

> DPO 基于 E1 SFT merged 模型（outputs/merged_E1）做偏好对齐（rank=32, lora_alpha=64, epochs=1）。
> ⚠️ **四个 DPO 实验末轮 `train_loss` 恒为 0.6931（=ln2），说明 DPO 阶段模型参数几乎未移动，偏好对齐无效**；根因是偏好数据 `code_preferences_sample.jsonl` 规模/区分度不足。

| 实验 | beta | lr | HumanEval pass@1 | 末轮 train_loss | 备注 | 状态 |
|------|------|----|------------------|-----------------|------|------|
| D1 | 0.1 | 5e-5 | 72.56% | 0.6931 | 标准 beta | OK |
| D2 | 0.05 | 5e-5 | 72.56% | 0.6931 | 低 beta（更保守） | OK |
| D3 | 0.5 | 5e-5 | 72.56% | 0.6931 | 高 beta（更激进） | OK |
| D4 | 0.1 | 1e-5 | 72.56% | 0.6931 | 低 lr | OK |

## 三、结果速览

- Baseline pass@1: 72.56%
- SFT: E1:72.56% E2:67.07% E3:74.39% E4:73.17% E5:64.63% E6:56.10%
- DPO: D1:72.56% D2:72.56% D3:72.56% D4:72.56%（均无效）

## 四、对比分析（自动）

### SFT 相对 Baseline 的提升

| 实验 | pass@1 | vs Baseline |
|------|--------|-------------|
| E1 | 72.56% | +0.00% |
| E2 | 67.07% | -5.49% |
| E3 | 74.39% | +1.83% |
| E4 | 73.17% | +0.61% |
| E5 | 64.63% | -7.93% |
| E6 | 56.10% | -16.46% |

### DPO 相对起点 merged_E1（=72.56%）的提升

| 实验 | pass@1 | vs 起点 |
|------|--------|---------|
| D1 | 72.56% | +0.00% |
| D2 | 72.56% | +0.00% |
| D3 | 72.56% | +0.00% |
| D4 | 72.56% | +0.00% |

## 五、日志清单

| 实验 | 日志路径 |
|------|----------|
| BASELINE | `experiments/logs/BASELINE_20260718_232100.log` |
| E1 | `experiments/logs/E1_20260718_232100.log` |
| E2 | `experiments/logs/E2_20260718_232100.log` |
| E3 | `experiments/logs/E3_20260718_232100.log` |
| E4 | `experiments/logs/E4_20260718_232100.log` |
| E5 | `experiments/logs/E5_20260718_232100.log` |
| E6 | `experiments/logs/E6_20260718_232100.log` |
| D1 | `experiments/logs/D1_20260718_232100.log` |
| D2 | `experiments/logs/D2_20260718_232100.log` |
| D3 | `experiments/logs/D3_20260718_232100.log` |
| D4 | `experiments/logs/D4_20260718_232100.log` |

---

> 请将 pass@1 结果手动填入 experiments/EXPERIMENT_LOG.md 对应表格（已完成，见 EXPERIMENT_LOG.md 一~四节）。

## 六、附：默认全量流程与日志标签提醒（来自 `1.log`）

- **默认一键流程 `run.sh`（未消融）**：SFT 用 `magicoder_oss_fim.jsonl` 全部 ~73,183 条、rank32、单 epoch → 微调后 **51.83%（85/164，Δ −20.73pp，塌方）**；DPO 段 `rewards/*` 全 0、仅跑 10.44s。完整训练/评测指标见 `EXPERIMENT_LOG.md` 〇-B 节。
- ⚠️ **`1.log` 末尾自动汇总块的标签 bug**：其把 E3 标成 `rank=16,lr=5e-4`、E4 标成 `rank=16,lr=2e-4`，与上方逐实验块（E3=rank64 lr2e-4、E4=rank16 lr5e-4）**正好对调**；pass@1 数值无误。本文档各表以逐实验配置块为准，不受该 bug 影响。
