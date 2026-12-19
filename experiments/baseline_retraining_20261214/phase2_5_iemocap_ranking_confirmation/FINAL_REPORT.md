# Phase 2.5 IEMOCAP Ranking 完整训练确认

固定自建 D 特征、三个 Seed（20261203、20261205、20261207）。本轮六个 CMERC 条件完成 80 轮训练，共 480 轮。两个 Ranking 条件均从同 Seed 初始化开始，使用同 Seed 历史 M³Net 的 Train-only Difficulty、原始 cuDNN GRU、原 Curriculum 及其他损失配置。六个训练条件的真实 Smoke 和 Checkpoint 恢复检查均通过。同 Seed 的初始权重签名和每轮训练对话顺序签名一致。第 7 轮起 Curriculum 覆盖全部 108 个 Train 对话。保留原有 Validation W-F1 最早最大值选模。

Canonical Train 保留 5163 条上下文、5112 条已知标签监督。Validation 647 条上下文、646 条已知标签计分。本轮 M³Net 直接复用 Phase 2.2 对应 Seed 的选中 Checkpoint 及历史 Validation 聚合指标，含已签名的多类 Brier。原始 CMERC 对照为本轮新训练的同预算求和条件。三份历史选模记录、配置、Checkpoint、Validation prediction cache 字节哈希均与已发布证据相符。

## Validation 主结果

三个 Seed 的均值 ± 样本标准差。Accuracy、W-F1、Macro-F1、ECE15 用百分数表示，NLL 和多类 Brier 按原尺度。三个 Seed 共享同一组话语，以下为描述性配对结果。

| 条件 | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |
|---|---:|---:|---:|---:|---:|---:|
| M³Net Phase 2.2 | 69.285 ± 2.494 | 69.055 ± 2.843 | 69.247 ± 2.656 | 7.210 ± 2.114 | 0.813 ± 0.043 | 0.444 ± 0.020 |
| CMERC Ranking 求和 | 66.781 ± 3.532 | 65.181 ± 3.138 | 66.976 ± 3.497 | 9.276 ± 3.990 | 0.892 ± 0.044 | 0.481 ± 0.016 |
| CMERC Ranking 平均 | 68.644 ± 3.501 | 67.845 ± 3.784 | 68.576 ± 3.547 | 9.343 ± 1.888 | 0.875 ± 0.026 | 0.460 ± 0.032 |

### 逐 Seed 结果

| Seed | 条件 | 最佳 Epoch | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 20261203 | M³Net Phase 2.2 | 26 | 69.8594 | 69.2109 | 69.6594 | 6.8450 | 0.7639 | 0.4232 |
| 20261203 | CMERC Ranking 求和 | 55 | 70.1984 | 68.1855 | 70.2786 | 13.6821 | 0.9422 | 0.4708 |
| 20261203 | CMERC Ranking 平均 | 65 | 71.8198 | 71.4495 | 71.6718 | 11.2113 | 0.8462 | 0.4342 |
| 20261205 | M³Net Phase 2.2 | 20 | 66.5536 | 66.1378 | 66.4087 | 5.3025 | 0.8389 | 0.4634 |
| 20261205 | CMERC Ranking 求和 | 21 | 63.1440 | 61.9247 | 63.3127 | 8.2376 | 0.8752 | 0.5000 |
| 20261205 | CMERC Ranking 平均 | 32 | 64.8904 | 63.9035 | 64.7059 | 9.3817 | 0.8949 | 0.4966 |
| 20261207 | M³Net Phase 2.2 | 38 | 71.4423 | 71.8164 | 71.6718 | 9.4834 | 0.8372 | 0.4450 |
| 20261207 | CMERC Ranking 求和 | 29 | 67.0004 | 65.4313 | 67.3375 | 5.9083 | 0.8596 | 0.4730 |
| 20261207 | CMERC Ranking 平均 | 50 | 69.2216 | 68.1806 | 69.3498 | 7.4359 | 0.8843 | 0.4504 |

### 同 Seed 配对差异

下列差值均为 Ranking 平均减参考条件。W-F1 为正值表示改善，ECE15、NLL、Brier 为负值表示改善。W-F1 和 ECE15 差值单位为百分点。

| Seed | 参考 | Δ W-F1 | Δ ECE15 | Δ NLL | Δ Brier |
|---:|---|---:|---:|---:|---:|
| 20261203 | CMERC Ranking 求和 | +1.6214 | -2.4708 | -0.095944 | -0.036554 |
| 20261205 | CMERC Ranking 求和 | +1.7465 | +1.1440 | +0.019654 | -0.003343 |
| 20261207 | CMERC Ranking 求和 | +2.2212 | +1.5276 | +0.024671 | -0.022598 |
| 20261203 | M³Net Phase 2.2 | +1.9604 | +4.3663 | +0.082334 | +0.011003 |
| 20261205 | M³Net Phase 2.2 | -1.6632 | +4.0791 | +0.056037 | +0.033275 |
| 20261207 | M³Net Phase 2.2 | -2.2207 | -2.0475 | +0.047094 | +0.005378 |

## 预设指标核对

- W-F1 均值不低于原始 CMERC — 达到
- ECE15 均值低于原始 CMERC — 未达到
- ECE15 均值低于同 Seed M³Net — 未达到
- 至少 2/3 Seed 的 ECE15 低于原始 CMERC — 未达到
- 至少 2/3 Seed 的 ECE15 低于同 Seed M³Net — 未达到
- NLL 均值不高于原始 CMERC — 达到
- NLL 均值不高于同 Seed M³Net — 未达到
- 相对 CMERC Ranking 求和，ECE15 有 1/3 Seed 改善，NLL 有 1/3 Seed 改善，W-F1 最小配对差为 +1.621 个百分点。
- 相对 M³Net Phase 2.2，ECE15 有 1/3 Seed 改善，NLL 有 0/3 Seed 改善，W-F1 最小配对差为 -2.221 个百分点。

## 梯度与有效监督对

梯度覆盖所有可训练模型参数。每个 optimizer update 记录各有效损失分项梯度向量的范数、分项余弦和有符号总梯度投影。原求和梯度范数由有效 Ranking 梯度与归一化系数换算；公开 CSV 按 Epoch 汇总。表中统计为三个 Seed 全部训练批次的加权均值，余弦在有效范数非零的批次计算。Ranking 平均在五视图合格监督对总数上归一化，含 hinge 为零的合格对，保留原 Ranking 系数 0.005。MSCL 和 CSCL 系数均为 0.05。

| 条件 | 批次数 | 合格监督对/批 | Ranking 加权梯度 L2 | Ranking/总梯度 L2 | Ranking 投影份额 | 分类与 Ranking 余弦 |
|---|---:|---:|---:|---:|---:|---:|
| CMERC Ranking 求和 | 1623 | 3602.4 | 30.97843 | 0.93429 | 0.90422 | 0.29610 |
| CMERC Ranking 平均 | 1623 | 3602.4 | 0.01627 | 0.00401 | 0.00289 | 0.71568 |

分项加权向量之和对总梯度的最大相对分解残差为 3.990e-07。全部分项梯度和损失有限、未知标签监督对数为零、梯度查询未改变记录的 RNG 状态。Phase 2.4 已观察到原始 cuDNN GRU 与 CUDA 图累加的重放差异，本轮保持这些历史路径和 RNG 策略，以新训练求和对照开展配对比较。

## 末段稳定性与成本

末段预设为 71–80 轮。每个 Seed 先取该区间的均值，再对三个 Seed 汇总。耗时为整个训练阶段测量值，受历史本地 GPU 上最多两个并行任务影响。

| 条件 | 末段 W-F1 (%) | 末段 ECE15 (%) | 末段 NLL | 训练时长中位数 (秒) |
|---|---:|---:|---:|---:|
| M³Net Phase 2.2 | 65.707 ± 2.497 | 18.668 ± 3.924 | 1.251 ± 0.151 | 139.28 |
| CMERC Ranking 求和 | 64.064 ± 3.116 | 18.046 ± 3.553 | 1.125 ± 0.158 | 280.08 |
| CMERC Ranking 平均 | 65.404 ± 4.210 | 18.406 ± 4.884 | 1.174 ± 0.197 | 276.67 |

## 判断

Ranking 平均相对原始求和的 W-F1 提高 +1.863 个百分点（3/3 Seed），相对历史 M³Net 差值为 -0.641 个百分点。ECE15 相对求和的均值变化为 +0.067 个百分点，相对 M³Net 为 +2.133 个百分点。NLL 相对求和的均值变化为 -0.0172，相对 M³Net 为 +0.0618。多类 Brier 相对求和的均值变化为 -0.0208（3/3 Seed）。归一化明显抑制 Ranking 的梯度主导作用，完整训练的分类效果和校准表现据此分别评估。
三个 Seed 的 Ranking 平均均保持了原始 CMERC 的 W-F1。相对历史 M³Net，20261205 和 20261207 仍分别低 1.663 与 2.221 个百分点。末段平均 NLL 从 1.125 升至 1.174，提示所选 Checkpoint 的 NLL 均值收益未持续到训练末段。
Ranking 平均尚未通过完整验收条件，当前不支持将其提升为新的正式训练候选。保留原始 Ranking 求和协议及本次实验结果，便于追踪性能与校准之间的变化。

## 证据与复现

逐 Seed 和逐 Epoch 指标、梯度统计及直接配对差异见以下文件。

- [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)
- [PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)
- [TRAINING_CURVES.svg](TRAINING_CURVES.svg)
- [GRADIENT_DIAGNOSTICS.csv](GRADIENT_DIAGNOSTICS.csv)
- [PAIRED_DIFFERENCES.csv](PAIRED_DIFFERENCES.csv)
- [RANKING_CONFIRMATION.csv](RANKING_CONFIRMATION.csv)
- [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)

历史 M³Net 每轮日志没有多类 Brier，以空字段表示该历史曲线缺测；已选 Checkpoint 的 Brier 来自 Phase 2.2 签名聚合记录。CMERC 两组的 80 轮曲线均包含完整 Brier。训练、选模、比较仅使用 Train 和 Validation。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
env_root=/data2/yb/conda_envs/cmerc-xp-repro
export LD_LIBRARY_PATH="$env_root/lib/python3.10/site-packages/nvidia/cusparse/lib:$env_root/lib"
py="$env_root/bin/python"
task=experiments/baseline_retraining_20261214/phase2_5_iemocap_ranking_confirmation
"$py" -B "$task/pilot.py" --phase freeze --private "$private"
"$py" -B "$task/pilot.py" --phase smoke --schedule --workers 2 --private "$private"
"$py" -B "$task/pilot.py" --phase train --schedule --workers 2 --private "$private"
PYTHONPATH="$PWD" "$py" -B "$task/report.py" --private "$private" --output "$output"
PYTHONPATH="$PWD" python -B "$task/report.py" --plot-only --output "$output"
```

复现时 private 和 output 参数均指向新的工作目录。

## 验证与交付

本轮新增 16 项 CPU 测试通过，历史协议及指标回归 188 项通过。真实 Smoke 和六次完整训练均成功，GPU 已释放。历史运行资产的锁定哈希与 Phase 2.4 一致，发布文件见 [SHA256_MANIFEST.json](SHA256_MANIFEST.json)。保留历史 M³Net 每轮 Brier 缺测状态，不补造指标。
