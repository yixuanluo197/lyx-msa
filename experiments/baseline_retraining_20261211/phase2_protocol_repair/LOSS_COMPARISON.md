# MELD 分类损失 Validation Pilot

VALIDATION_PILOT_SINGLE_SEED_NOT_FINAL_CLAIM

MELD 下一阶段共同候选为 **ce**；预先规定的两模型 Validation Weighted-F1 等权均值分别为 legacy=63.9707%、ce=63.9750%、focal=63.9112%。仅该均值用于选择；Macro-F1、Accuracy、ECE、NLL 不参与选模。精确并列时依次优先 CE、Focal、Legacy。

| Dataset | Model | Loss | Epoch | W-F1 % | Macro-F1 % | Acc % | ECE % | NLL | Δ历史 W-F1 pp | Δ新 Legacy pp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | m3net | weighted_nll | 26 | 69.8594 | 69.2109 | 69.6594 | 6.8450 | 0.763873 | +2.3507 | NA |
| IEMOCAP | cmerc | weighted_nll | 69 | 70.3641 | 68.5552 | 70.4334 | 13.0228 | 0.907240 | -0.4204 | NA |
| MELD | m3net | legacy | 9 | 63.9582 | 50.3179 | 65.1939 | 21.1528 | 1.182155 | -0.1306 | +0.0000 |
| MELD | cmerc | legacy | 9 | 63.9831 | 50.7593 | 65.1037 | 17.1463 | 1.137716 | +0.2325 | +0.0000 |
| MELD | m3net | ce | 40 | 64.5625 | 54.4266 | 65.1939 | 28.2607 | 2.657540 | +0.4737 | +0.6043 |
| MELD | cmerc | ce | 14 | 63.3876 | 47.9555 | 65.1037 | 20.1449 | 1.496180 | -0.3630 | -0.5955 |
| MELD | m3net | focal | 14 | 63.6925 | 52.2614 | 63.8413 | 10.2276 | 1.126875 | -0.3963 | -0.2657 |
| MELD | cmerc | focal | 17 | 64.1298 | 52.1361 | 65.0135 | 16.3870 | 1.232618 | +0.3792 | +0.1467 |

Legacy 保留历史非目标类别调制公式；CE 使用标准目标类别交叉熵；Focal 使用 target-only −(1−p_y)^2.5 log(p_y)。两模型使用相同数据、Seed、分类目标配置，各 CMERC 使用本条件新 M³Net 的冻结 Train-only Difficulty。

Δ新 Legacy 为同模型、本轮单 Seed 的配对差；Δ历史只作为已记录 Validation 的描述性参考，环境恢复和监督修复等变化使其不能作为单因素因果结论。单 Seed 不可估计跨 Seed 方差或稳定性。

## 核心科研判断

CE按预设均值规则成为暂定共同候选，但对Legacy仅高 **0.0043874个百分点**，不能据此宣称有可靠增益。M³Net的CE提高0.6043个百分点，CMERC的CE下降0.5955个百分点，二者几乎抵消；CMERC本轮最好为标准Focal。M³Net CE所选点ECE/NLL明显更差，置信度质量没有随分类分数改善。IEMOCAP仅M³Net相对历史同Seed上升，CMERC下降0.4204个百分点。完整取舍、梯度尺度和后续边界见 [RESEARCH_INTERPRETATION.md](RESEARCH_INTERPRETATION.md)。
