# Phase 2.6 IEMOCAP 自建特征学习率策略验证

三个 Seed 的 B（固定 2e-4）与 C（Cosine）共十二次训练均完成 80 轮，独立真实 Smoke 和恢复检查均通过。A 固定 1e-4 复用 Phase 2.2 M³Net 与 Phase 2.5 CMERC Ranking MEAN。CMERC SUM 单列为历史参照。使用冻结的 D 自建特征、Canonical Train 5163 条上下文及 5112 条已知标签监督，Validation 647 条上下文及 646 条计分。所有选模遵循 Validation W-F1 最早最大值。

A 组预先核验了历史源码、实际运行配置、已发布指标、Checkpoint、Difficulty、输入签名及训练顺序。新条件初始状态哈希与同 Seed 参考一致，训练对话顺序签名逐轮一致。历史 M³Net Phase 2.2 未直接记录初始状态摘要，对应 Phase 2.4 同源同 Seed 10 轮控制重放提供了已签名的初始状态证据。两阶段前十轮 W-F1 最大绝对差在三个 Seed 分别为 0、0.001517281、0，训练分类损失差分别为 1.19e-06、2.52e-05、1.13e-05，体现已有数值路径的微小重放残差。新条件每个 Seed 的 B/C 与两模型使用同一块 TITAN Xp，20261203、05、07 分别为 GPU 0、1、2。历史 A 均为 GPU0，跨设备的浮点差异和原 cuDNN/图累加不确定性仍是对照解释限制。

Cosine 的第 e 轮实际训练 LR 取 t=e−1 的值，第 80 轮结束后 t=80 达到 1e-6。每轮日志的实际 LR 与理论公式逐项核验，A 的 LR 由历史固定配置及无 Scheduler 的签名入口确定。Train loss 记录真实用于优化的目标，Validation 分类损失采用已有 class-weighted objective 的 batch 均值，NLL 是已知标签的未加权预测对数损失。三个 Seed 共享 Validation 话语，结果按描述性配对统计。

## Validation 选中 Checkpoint

三个 Seed 均值 ± 样本标准差。W-F1、Macro-F1、Accuracy、ECE15 用百分数，NLL 和多类 Brier 保持原尺度。

| 条件 | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | 多类 Brier |
|---|---:|---:|---:|---:|---:|---:|
| M³Net A 1e-4 | 69.285 ± 2.494 | 69.055 ± 2.843 | 69.247 ± 2.656 | 7.210 ± 2.114 | 0.813 ± 0.043 | 0.444 ± 0.020 |
| M³Net B 2e-4 | 69.846 ± 1.646 | 69.536 ± 1.348 | 69.763 ± 1.847 | 11.870 ± 6.371 | 0.940 ± 0.177 | 0.463 ± 0.045 |
| M³Net C Cosine | 69.687 ± 1.868 | 69.665 ± 1.507 | 69.763 ± 2.136 | 8.456 ± 3.240 | 0.811 ± 0.042 | 0.443 ± 0.019 |
| CMERC MEAN A 1e-4 | 68.644 ± 3.501 | 67.845 ± 3.784 | 68.576 ± 3.547 | 9.343 ± 1.888 | 0.875 ± 0.026 | 0.460 ± 0.032 |
| CMERC MEAN B 2e-4 | 67.666 ± 3.841 | 66.882 ± 4.277 | 67.337 ± 4.104 | 13.712 ± 9.108 | 1.071 ± 0.375 | 0.504 ± 0.090 |
| CMERC MEAN C Cosine | 66.280 ± 3.790 | 65.643 ± 3.792 | 66.047 ± 3.805 | 12.110 ± 1.251 | 0.945 ± 0.058 | 0.498 ± 0.040 |
| CMERC SUM 历史 1e-4 | 66.781 ± 3.532 | 65.181 ± 3.138 | 66.976 ± 3.497 | 9.276 ± 3.990 | 0.892 ± 0.044 | 0.481 ± 0.016 |

### 逐 Seed

| Seed | 条件 | 最佳轮 | 该轮 LR | W-F1 (%) | Macro-F1 (%) | Accuracy (%) | ECE15 (%) | NLL | Brier |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261203 | M³Net A 1e-4 | 26 | 1.000e-04 | 69.859 | 69.211 | 69.659 | 6.845 | 0.764 | 0.423 |
| 20261203 | M³Net B 2e-4 | 44 | 2.000e-04 | 70.797 | 70.251 | 70.588 | 13.061 | 0.933 | 0.458 |
| 20261203 | M³Net C Cosine | 31 | 1.386e-04 | 70.764 | 70.549 | 70.588 | 11.956 | 0.851 | 0.457 |
| 20261203 | CMERC MEAN A 1e-4 | 65 | 1.000e-04 | 71.820 | 71.449 | 71.672 | 11.211 | 0.846 | 0.434 |
| 20261203 | CMERC MEAN B 2e-4 | 40 | 2.000e-04 | 71.527 | 71.362 | 71.362 | 11.519 | 0.879 | 0.446 |
| 20261203 | CMERC MEAN C Cosine | 35 | 1.237e-04 | 69.985 | 69.815 | 69.659 | 10.818 | 0.878 | 0.458 |
| 20261203 | CMERC SUM 历史 1e-4 | 55 | 1.000e-04 | 70.198 | 68.186 | 70.279 | 13.682 | 0.942 | 0.471 |
| 20261205 | M³Net A 1e-4 | 20 | 1.000e-04 | 66.554 | 66.138 | 66.409 | 5.303 | 0.839 | 0.463 |
| 20261205 | M³Net B 2e-4 | 62 | 2.000e-04 | 67.945 | 67.982 | 67.647 | 17.562 | 1.120 | 0.510 |
| 20261205 | M³Net C Cosine | 23 | 1.651e-04 | 67.529 | 67.925 | 67.337 | 7.853 | 0.814 | 0.450 |
| 20261205 | CMERC MEAN A 1e-4 | 32 | 1.000e-04 | 64.890 | 63.903 | 64.706 | 9.382 | 0.895 | 0.497 |
| 20261205 | CMERC MEAN B 2e-4 | 75 | 2.000e-04 | 63.845 | 62.843 | 63.158 | 23.716 | 1.503 | 0.608 |
| 20261205 | CMERC MEAN C Cosine | 27 | 1.525e-04 | 62.411 | 62.406 | 62.074 | 12.197 | 0.974 | 0.538 |
| 20261205 | CMERC SUM 历史 1e-4 | 21 | 1.000e-04 | 63.144 | 61.925 | 63.313 | 8.238 | 0.875 | 0.500 |
| 20261207 | M³Net A 1e-4 | 38 | 1.000e-04 | 71.442 | 71.816 | 71.672 | 9.483 | 0.837 | 0.445 |
| 20261207 | M³Net B 2e-4 | 19 | 2.000e-04 | 70.796 | 70.376 | 71.053 | 4.988 | 0.766 | 0.420 |
| 20261207 | M³Net C Cosine | 16 | 1.832e-04 | 70.767 | 70.521 | 71.362 | 5.560 | 0.767 | 0.422 |
| 20261207 | CMERC MEAN A 1e-4 | 50 | 1.000e-04 | 69.222 | 68.181 | 69.350 | 7.436 | 0.884 | 0.450 |
| 20261207 | CMERC MEAN B 2e-4 | 25 | 2.000e-04 | 67.627 | 66.440 | 67.492 | 5.901 | 0.830 | 0.458 |
| 20261207 | CMERC MEAN C Cosine | 41 | 1.005e-04 | 66.444 | 64.709 | 66.409 | 13.316 | 0.982 | 0.498 |
| 20261207 | CMERC SUM 历史 1e-4 | 29 | 1.000e-04 | 67.000 | 65.431 | 67.337 | 5.908 | 0.860 | 0.473 |

## 配对学习率比较

差值为候选减参考，W-F1 和 ECE15 单位为百分点。括号内为三个 Seed 中对应指标改善的次数。W-F1 越高越好，ECE15、NLL、Brier 越低越好。

| 候选 | 参考 | Δ W-F1 | Δ ECE15 | Δ NLL | Δ Brier |
|---|---|---:|---:|---:|---:|
| M³Net B 2e-4 | M³Net A 1e-4 | +0.5608 (2/3) | +4.6599 (1/3) | +0.1264 (1/3) | +0.0190 (1/3) |
| M³Net C Cosine | M³Net A 1e-4 | +0.4016 (2/3) | +1.2459 (1/3) | -0.0026 (2/3) | -0.0008 (2/3) |
| M³Net C Cosine | M³Net B 2e-4 | -0.1593 (0/3) | -3.4140 (2/3) | -0.1290 (2/3) | -0.0198 (2/3) |
| CMERC MEAN B 2e-4 | CMERC MEAN A 1e-4 | -0.9775 (0/3) | +4.3693 (1/3) | +0.1956 (1/3) | +0.0432 (0/3) |
| CMERC MEAN C Cosine | CMERC MEAN A 1e-4 | -2.3637 (0/3) | +2.7674 (1/3) | +0.0696 (0/3) | +0.0376 (0/3) |
| CMERC MEAN C Cosine | CMERC MEAN B 2e-4 | -1.3863 (0/3) | -1.6019 (2/3) | -0.1260 (2/3) | -0.0056 (1/3) |
| CMERC MEAN A 1e-4 | M³Net A 1e-4 | -0.6412 (1/3) | +2.1327 (1/3) | +0.0618 (0/3) | +0.0166 (0/3) |
| CMERC MEAN B 2e-4 | M³Net B 2e-4 | -2.1794 (1/3) | +1.8420 (1/3) | +0.1311 (1/3) | +0.0408 (1/3) |
| CMERC MEAN C Cosine | M³Net C Cosine | -3.4064 (0/3) | +3.6541 (1/3) | +0.1341 (0/3) | +0.0550 (0/3) |
| CMERC MEAN A 1e-4 | CMERC SUM 历史 1e-4 | +1.8630 (3/3) | +0.0670 (1/3) | -0.0172 (1/3) | -0.0208 (3/3) |

## 末十轮表现

每 Seed 独立计算第 71–80 轮平均再汇总三个 Seed。末段 W-F1 减已选 W-F1 描述从峰值到末段的分类下降程度。

| 条件 | 末段 W-F1 (%) | 末段 ECE15 (%) | 末段 NLL | 末段 Brier | 末段 W-F1−最佳 (pp) |
|---|---:|---:|---:|---:|---:|
| M³Net A 1e-4 | 65.707 ± 2.497 | 18.668 ± 3.924 | 1.251 ± 0.151 | 缺测 | -3.578 ± 0.256 |
| M³Net B 2e-4 | 67.176 ± 2.234 | 21.287 ± 1.862 | 1.389 ± 0.092 | 0.532 ± 0.036 | -2.670 ± 1.332 |
| M³Net C Cosine | 66.328 ± 4.292 | 18.857 ± 4.463 | 1.215 ± 0.184 | 0.522 ± 0.059 | -3.359 ± 2.646 |
| CMERC MEAN A 1e-4 | 65.404 ± 4.210 | 18.406 ± 4.884 | 1.174 ± 0.197 | 0.531 ± 0.070 | -3.240 ± 0.974 |
| CMERC MEAN B 2e-4 | 64.570 ± 2.358 | 23.988 ± 2.208 | 1.479 ± 0.085 | 0.577 ± 0.038 | -3.096 ± 1.502 |
| CMERC MEAN C Cosine | 64.316 ± 4.373 | 20.113 ± 4.550 | 1.288 ± 0.235 | 0.563 ± 0.079 | -1.964 ± 0.629 |
| CMERC SUM 历史 1e-4 | 64.064 ± 3.116 | 18.046 ± 3.553 | 1.125 ± 0.158 | 0.544 ± 0.057 | -2.717 ± 0.441 |

## 科研判断

- M³Net 固定 2e-4 对 A 的 W-F1 平均变化为 +0.561 个百分点（2/3 Seed 改善），Cosine 对 A 的对应变化为 +0.402（2/3）。Cosine 相对固定 2e-4 的末段 W-F1 差为 -0.848 个百分点，峰值到末段差值变化为 -0.689 个百分点，末段 ECE15 差为 -2.430 个百分点，末段 NLL 差为 -0.1735。
- CMERC 固定 2e-4 对 A 的 W-F1 平均变化为 -0.977 个百分点（0/3 Seed 改善），Cosine 对 A 的对应变化为 -2.364（0/3）。Cosine 相对固定 2e-4 的末段 W-F1 差为 -0.254 个百分点，峰值到末段差值变化为 +1.132 个百分点，末段 ECE15 差为 -3.876 个百分点，末段 NLL 差为 -0.1916。
- CMERC MEAN A 1e-4 相对同 LR M³Net 的 W-F1 差为 -0.641 个百分点，ECE15 差为 +2.133 （1/3 Seed 改善），NLL 差为 +0.0618 （0/3），Brier 差为 +0.0166（0/3）。
- CMERC MEAN B 2e-4 相对同 LR M³Net 的 W-F1 差为 -2.179 个百分点，ECE15 差为 +1.842 （1/3 Seed 改善），NLL 差为 +0.1311 （1/3），Brier 差为 +0.0408（1/3）。
- CMERC MEAN C Cosine 相对同 LR M³Net 的 W-F1 差为 -3.406 个百分点，ECE15 差为 +3.654 （1/3 Seed 改善），NLL 差为 +0.1341 （0/3），Brier 差为 +0.0550（0/3）。
- CMERC MEAN B 2e-4 未在均值上同时实现 W-F1 保持及三个校准指标改善。相对同学习率 M³Net 的三个校准指标未形成一致方向优势。相对 A 的最小 Seed W-F1 差为 -1.594 个百分点。
- CMERC MEAN C Cosine 未在均值上同时实现 W-F1 保持及三个校准指标改善。相对同学习率 M³Net 的三个校准指标未形成一致方向优势。相对 A 的最小 Seed W-F1 差为 -2.778 个百分点。
- M³Net 的平均 W-F1 最优条件为 M³Net B 2e-4（69.846%），ECE15 最低条件为 M³Net A 1e-4（7.210%），NLL 最低条件为 M³Net C Cosine（0.8107），Brier 最低条件为 M³Net C Cosine（0.4431）。这些均值排序结合上表中的逐 Seed 配对改善次数和最大分类下降共同解释。
- CMERC 的平均 W-F1 最优条件为 CMERC MEAN A 1e-4（68.644%），ECE15 最低条件为 CMERC MEAN A 1e-4（9.343%），NLL 最低条件为 CMERC MEAN A 1e-4（0.8751），Brier 最低条件为 CMERC MEAN A 1e-4（0.4604）。这些均值排序结合上表中的逐 Seed 配对改善次数和最大分类下降共同解释。

## 交付与证据

历史 M³Net 每轮记录缺少 Brier，已选 Checkpoint 的 Brier 来自签名历史聚合并标记来源。其余历史 M³Net 轮次 Brier 保持空值，因此历史 M³Net 末十轮 Brier 统计缺测。新 12 次训练的逐轮指标完整，包括实际训练和轮末更新后 LR、Train 及 Validation 损失。SOURCE manifest 保存数据、源码及运行收据哈希，原始私有产物保留在本地。

- [A_REFERENCE_AUDIT.json](A_REFERENCE_AUDIT.json)
- [PER_SEED_METRICS.csv](PER_SEED_METRICS.csv)
- [PER_EPOCH_METRICS.csv](PER_EPOCH_METRICS.csv)
- [PAIRED_COMPARISON.csv](PAIRED_COMPARISON.csv)
- [COMPARISON_SUMMARY.csv](COMPARISON_SUMMARY.csv)
- [LR_CURVES.csv](LR_CURVES.csv)
- [LR_CURVES.svg](LR_CURVES.svg)
- [DATA_SOURCE_MANIFEST.json](DATA_SOURCE_MANIFEST.json)

本轮实验均在 Train 和 Validation 范围内执行。

### 复现入口

运行入口根据 Seed 自动绑定 GPU。源锁依赖本地签名历史路径，private 与 output 使用新的工作目录。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
env_root=/data2/yb/conda_envs/cmerc-xp-repro
export LD_LIBRARY_PATH="$env_root/lib/python3.10/site-packages/nvidia/cusparse/lib:$env_root/lib"
py="$env_root/bin/python"
task=experiments/baseline_retraining_20261220/phase2_6_iemocap_lr_strategy
"$py" -B "$task/pilot.py" --phase freeze --private "$private"
"$py" -B "$task/pilot.py" --phase smoke --schedule --workers 4 --private "$private"
"$py" -B "$task/pilot.py" --phase train --schedule --workers 6 --private "$private"
PYTHONPATH="$PWD" "$py" -B "$task/report.py" --private "$private" --output "$output"
PYTHONPATH="$PWD" python -B "$task/report.py" --plot-only --output "$output"
```

## 结论与验证

在本轮指定的两个新策略中，提高学习率未修复 CMERC 的分类及校准差距。CMERC Ranking MEAN 保留固定 1e-4 作为当前对照候选。M³Net 的 Cosine 相对固定 2e-4 改善末段 ECE15 和 NLL，其同固定 1e-4 的总体 ECE15 仍较高。当前证据支持保留 1e-4 作为统一对照，较大的学习率和余弦退火不进入本轮正式候选。

12 次新训练共 960 轮、12 个真实 Smoke 与完整恢复检查均通过。逐轮实际学习率及轮末学习率独立复核一致，最终 Adam 与 scheduler Checkpoint 状态核验通过。12 项新增 CPU 测试及 204 项历史回归测试通过，历史资产哈希保持一致。交付文件见 [SHA256_MANIFEST.json](SHA256_MANIFEST.json)。
