# Phase 2.4 IEMOCAP 自建特征训练协议受控 Pilot

沿用 Phase 1 审计登记的自建输入、Phase 2 的 Canonical 已知标签监督、Phase 2.1 的 Validation 选模和 Phase 2.2 的同 Seed Difficulty 来源。Phase 2.3 已定位原 cuDNN GRU 的固定 RNG 重放残差、早期课程差异和首批 Ranking 梯度尺度。本次将三个因素拆开，在 20261203、20261205、20261207 各自对照。每个条件从同 Seed 初始参数训练 10 轮，主表采用 Validation W-F1 最大值的最早轮。完整约束、参考数据和复核方式见 [协议](PROTOCOL.md) 和 [因素来源](FACTOR_REFERENCE.json)。

固定 Checkpoint 的 Train 探针控制了权重、BN buffers、Teacher 与 RNG 起点。仅在文本 GRU 调用内关闭 cuDNN 时，固定 RNG 的最大 logits 差从 1.8809 降为 3.81×10⁻⁶，最大参数梯度差从 0.4116 降为 9.54×10⁻⁷。显式分类头 Dropout 在共同非零输入位置的决策均可重放，连续 RNG 下均会变化。两条前向的图累加仍走原路径，相同操作数的 CUDA `index_add_` 差异分别达 9.16×10⁻⁵ 和 6.10×10⁻⁵。局部改动改善了这次 GRU 路径的重放稳定性，全模型仍有浮点不确定性。包含 Teacher 视图、前向和全部参数梯度的一次固定批诊断，五个交替配对的 GPU 时间中位数为 104.0 和 192.9 毫秒，约 1.86 倍。该成本是单批探针，训练吞吐另见逐 run 结果。原 cuDNN GRU 的 eval backward 受历史运行时限制，原路径只测 eval 前向。见 [实际 GPU 重放](RNG_GPU_EVIDENCE.json)。

## 运行与来源核验

21/21 个条件通过真实 Train/Validation Smoke，21/21 个短程运行完成，共 210 个 epoch。Smoke 验证了模型张量、Adam 状态、可见 Python、NumPy、CPU/CUDA RNG 状态恢复及 Validation 指标重放。cuDNN GRU 的内部 Dropout 状态另由固定批探针诊断。训练前核对源码闭包、原始自建特征、Canonical 划分、Difficulty 收据和同 Seed 同模型初始权重。运行后逐轮复算选模、课程成员顺序与有效监督计数。训练保留 5163 条上下文，5112 条参与监督。Validation 647 条，646 条计分。未知标签参与监督数为 0。没有读取 Test 标签、预测或执行 Test 前向。

## IEMOCAP Validation

以下为三个 Seed 的均值 ± 样本标准差。W-F1、Macro-F1、Accuracy 和 ECE15 用百分数表示，NLL 和多类 Brier 保持原尺度。配对改善方向按同 Seed、同模型、同预算的对照计算。15/21 个条件在第 10 轮选中 Checkpoint，短程结果仍受预算边界影响。

| 模型与条件 | W-F1 % | Macro-F1 % | Accuracy % | ECE15 % | NLL | 多类 Brier |
|---|---:|---:|---:|---:|---:|---:|
| M³Net 原始 | 63.640 ± 0.240 | 63.548 ± 0.649 | 64.087 ± 0.967 | 8.276 ± 3.474 | 0.8916 ± 0.0277 | 0.4982 ± 0.0165 |
| M³Net 局部关闭 cuDNN | 63.612 ± 0.488 | 62.770 ± 1.621 | 64.087 ± 0.675 | 9.259 ± 2.825 | 0.8930 ± 0.0224 | 0.4957 ± 0.0132 |
| CMERC 原始 | 56.145 ± 2.808 | 50.062 ± 3.888 | 58.153 ± 2.656 | 12.366 ± 3.313 | 1.0601 ± 0.1058 | 0.5744 ± 0.0461 |
| CMERC 局部关闭 cuDNN | 57.723 ± 4.032 | 53.245 ± 5.608 | 58.927 ± 3.113 | 13.007 ± 1.426 | 1.0532 ± 0.0875 | 0.5723 ± 0.0327 |
| CMERC Ranking 平均 | 56.385 ± 2.062 | 54.220 ± 3.518 | 59.546 ± 2.596 | 10.585 ± 2.969 | 1.0024 ± 0.0283 | 0.5565 ± 0.0173 |
| CMERC Ranking 平均 × 3733 | 57.458 ± 1.248 | 52.624 ± 2.093 | 59.701 ± 1.172 | 13.645 ± 4.645 | 1.0323 ± 0.0748 | 0.5604 ± 0.0315 |
| CMERC 共享 Difficulty | 56.631 ± 1.212 | 52.365 ± 1.753 | 58.101 ± 0.880 | 12.680 ± 2.387 | 1.0372 ± 0.0352 | 0.5637 ± 0.0096 |

所有 CMERC 条件相对 M³Net 同 Seed 对照的 W-F1、ECE15 和 NLL 均为 0/3 Seed 改善，GRU 后端匹配时也是如此。当前 10 轮预算下，最高的 CMERC W-F1 均值距原始 M³Net 仍有 5.92 个百分点。逐 Seed 指标、最优轮、末轮、8–10 轮均值、耗时和显存见 [逐 Seed 结果](PER_SEED_METRICS.csv) 和 [跨模型配对](MODEL_PAIRED_COMPARISON.csv)。

### A. GRU 与 RNG

CMERC 的逐 Seed W-F1 改变为 +3.306、+0.422、+1.007 个百分点。ECE15 平均上升 0.640 个百分点，NLL 仅 20261207 改善。M³Net W-F1 平均下降 0.029 个百分点，ECE15 三个 Seed 均上升。固定批重放改善明确，适合作为后续受控实验的后端候选。性能门槛未通过，暂不替换两个模型的默认后端。

10 轮训练用时中位数，M³Net 为 15.19 → 26.18 秒，CMERC 为 24.64 → 41.18 秒。三个 Seed 的最高已分配显存分别为 528.5 → 565.4 MiB 和 1053.7 → 1086.7 MiB。训练用时包含诊断和调度环境影响，固定批成本见独立 GPU 探针。[GRU 配对结果](RNG_GRU_COMPARISON.csv)

### B. Ranking 尺度

每个 Ranking 条件记录 153 个有效训练批次，合格监督对数中位数为 3733。原始求和、按对数平均、平均 × 3733 的加权 Ranking 梯度范数中位数依次为 44.32、0.0212、45.27，对总梯度的有符号投影份额中位数依次为 94.32%、0.35%、94.88%。Ranking 与分类的梯度余弦中位数分别为 0.656、0.769、0.648。原始 Ranking 在观察到的批次内主要体现为尺度主导。取平均大幅降低了实际梯度贡献。尺度对照恢复了典型梯度量级。

按对数平均是唯一达到三 Seed 均值门槛的候选，W-F1 +0.240 个百分点，ECE15 −1.782 个百分点，NLL −0.0577。W-F1 的逐 Seed 差为 −2.980、−1.733、+5.432 个百分点。ECE15 三个 Seed 均改善，NLL 两个 Seed 改善，多类 Brier 仅一个 Seed 改善。第 8–10 轮平均 W-F1 由 55.319% 降到 54.562%。适合作为下一轮优先复验的候选，当前证据不足以认定它能在保住 W-F1 的同时改善校准。尺度对照平均 W-F1 +1.313 个百分点，ECE15 升 1.278 个百分点，保留作机制对照。分项梯度加权和对总梯度的最大相对残差为 4.35×10⁻⁷。报告保留全参数范数、六对余弦及投影按轮统计。[Ranking 配对结果](RANKING_ABLATION.csv) · [梯度诊断](GRADIENT_DIAGNOSTICS.csv)

### C. 共享 Difficulty

课程日志证实前六轮存在成员差异，第 7 轮起同 Seed 条件的对话集合和顺序一致。共享课程 W-F1 的跨 Seed 标准差由 2.808 降到 1.212 个百分点，均值增加 0.486 个百分点。20261203 的 W-F1、ECE15、NLL 同时退步，其余两个 Seed 三项均改善，ECE15 的平均值仍升 0.313 个百分点。第 8–10 轮平均 W-F1 由 55.319% 降到 54.747%。早期课程影响了这组三 Seed 的表现，当前不建议替换 Seed-specific Difficulty。[课程配对结果](CURRICULUM_ABLATION.csv)

## MELD 和 XP04 参照

MELD 复用 Legacy 的三个历史 Seed。固定 MinMax B + COSMIC + DenseFace V0 时，CMERC Validation W-F1 为 64.224%，高于 M³Net 的 63.995%。ECE15 为 14.882% 对 21.741%，NLL 为 1.1544 对 1.2321，ECE15 和 NLL 均在三个 Seed 上改善。这是现有 MELD 训练协议的结果。本轮 MELD 只做审计。

XP04 使用真实训练日志中的 Validation 字段。IEMOCAP 五 Seed 的 M³Net/CMERC W-F1，前 10 轮平均最优为 59.578%/49.698%，完整 80 轮为 66.988%/66.192%。MELD 的 40 轮历史值为 65.862%/66.024%。XP04 的 GRU 后端、RNG 策略、输入档案、采样和 Teacher 协议均有差异，历史数值只用于对照量级。XP04 真实 Validation 日志缺少同口径的 ECE15/NLL。[MELD 与 XP04 审计](MELD_XP04_AUDIT.md)

## 结论

局部关闭 cuDNN 修复了固定批探针中直接观察到的 GRU 重放差异。图累加仍存在浮点差异。Ranking 尺度和早期课程都会改变训练表现。下一轮如获授权，优先在原后端、原课程下单独复验 Ranking 平均，并保留原始求和和 ×3733 对照，预先检查逐 Seed W-F1 损失。局部 GRU 路径可继续作为独立的重放与分类候选。没有条件在本阶段同时证明逐 Seed 保住 W-F1 并改善 ECE15、NLL。IEMOCAP 尚无证据表明 CMERC 的 ECE15 稳定优于 M³Net。

188 项协议、统计、指标和回归测试通过。唯一警告来自历史 HypergraphConv.py 的字符串转义。源码及产物校验见 [SHA-256 清单](SHA256_MANIFEST.json)。提交包含公开聚合和复现代码，原始特征、逐样本数据、私有日志和 Checkpoint 留存于原实验服务器。
所有运行在本地历史 TITAN Xp GPU0、PyTorch 1.13.1+cu117 下执行。下面是同服务器复核命令，`private` 必须是一个新的私有目录。固定模型探针使用同一 GPU 独占短跑，随后训练队列最多两个并发进程。训练时间和显存在该调度环境下测得。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
env_root=/data2/yb/conda_envs/cmerc-xp-repro
export LD_LIBRARY_PATH="$env_root/lib/python3.10/site-packages/nvidia/cusparse/lib:$env_root/lib"
py="$env_root/bin/python"
task=experiments/baseline_retraining_20261214/phase2_4_training_repair
"$py" -B "$task/pilot.py" --phase freeze --private "$private"
"$py" -B "$task/pilot.py" --phase smoke --schedule --private "$private" --workers 2
"$py" -B "$task/pilot.py" --phase train --schedule --private "$private" --workers 2
```

GPU 探针复核可在独占同一 GPU 时调用 `"$py" -B "$task/rng_audit.py" --output "$private/RNG_GPU_EVIDENCE.json"`。汇总命令如下，`output` 指向新的结果目录，避免覆盖已发布的 CSV。

```bash
PYTHONPATH="$PWD" "$py" -B "$task/report.py" --private "$private" \
  --output "$output" --rng-evidence "$private/RNG_GPU_EVIDENCE.json"
```
