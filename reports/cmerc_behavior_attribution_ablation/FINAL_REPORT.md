# CMERC Behavioral Reliability：四组统一消融实验

`PRIMARY_MODEL=CMERC` · `Validation only` · `PENDING_HUMAN_REVIEW`

本报告预测原始 Clean Top-1 是否正确：`r0 = 1(Clean Top-1 == Ground Truth)`。所有行为量均以该 Clean 正确性为监督，既有 E1 仅为最终评价对照，不进入任何行为模型特征、选择或拟合。

## 研究判断

- **IEMOCAP**：相对同队列 Bias-only 达到预设描述性增益门槛的方案为：无。

  单指标中 Brier 均值最低为 A: JS_text (0.20765)；相对 Bias 的 Δ Brier/Δ NLL 为 0.00091/0.00137，未达到双指标和 4/5 Seed 门槛。

  模态组中 Brier 均值最低为 B: text JS+D (0.20814)；相对 Bias 的 Δ Brier/Δ NLL 为 0.00140/0.00243，未达到双指标和 4/5 Seed 门槛。

  CaliDist 直接组成中 Brier 均值最低为 D: δ-absolute-only (0.20452)；相对 Bias 的 Δ Brier/Δ NLL 为 -0.00223/-0.00451，未达到双指标和 4/5 Seed 门槛。

  两条行为路线均未形成满足预设标准的增量证据；应保留 Bias-only，先研究特征和条件的可识别性。

  在完整五 Seed 的行为候选内，仅按行为方案自身 Brier 均值排序，最低为 D: δ-absolute-only；对最终独立 E1 对照的 Δ Brier=-0.00099、Δ NLL=-0.00612。E1 仅在排序完成后用于评价比较，未参与行为模型选择、参数拟合或特征选择。

  该行为候选在两项损失均低于 E1，构成当前冻结 Validation 上的描述性优势；仍需独立验证，不能据此声称统计显著或数学条件独立信息。

  仅作为预注册复验假设保留的一维候选：D: δ-absolute-only；Brier 改善 3/5 Seed，NLL 改善 3/5 Seed。该候选未通过本轮门槛，不作为已证实改进。

  均值改善主要由 Seed 20261205 的 Δ Brier=-0.010095 拉动，不能把该均值优势解释为跨 Seed 稳定改善。

  在 δ-signed 上加入 μ 后，Brier 均值从 0.206612 变为 0.207906；Δ Brier=0.00129、Δ NLL=0.00304（两项均恶化，未显示 μ 的互补价值）。

  在 δ-absolute 上加入 μ 后，Brier 均值从 0.204517 变为 0.206377；Δ Brier=0.00186、Δ NLL=0.00424（两项均恶化，未显示 μ 的互补价值）。

  JS+D 联合模型的 Brier/NLL 均值均不如 D-only，当前未支持加入 JS 的互补收益。

  全六权重 JS/D 相对 Bias-only 的 Brier/NLL 均值均更差，不保留为已证实的改进方案。

- **MELD**：相对同队列 Bias-only 达到预设描述性增益门槛的方案为：无。

  单指标中 Brier 均值最低为 A: D_audio (0.21430)；相对 Bias 的 Δ Brier/Δ NLL 为 -0.00157/-0.00457，未达到双指标和 4/5 Seed 门槛。

  模态组中 Brier 均值最低为 B: audio JS+D (0.21476)；相对 Bias 的 Δ Brier/Δ NLL 为 -0.00111/-0.00166，未达到双指标和 4/5 Seed 门槛。

  CaliDist 直接组成中 Brier 均值最低为 D: μ-only (0.21676)；相对 Bias 的 Δ Brier/Δ NLL 为 0.00089/0.00238，未达到双指标和 4/5 Seed 门槛。

  两条行为路线均未形成满足预设标准的增量证据；应保留 Bias-only，先研究特征和条件的可识别性。

  在完整五 Seed 的行为候选内，仅按行为方案自身 Brier 均值排序，最低为 A: D_audio；对最终独立 E1 对照的 Δ Brier=0.00065、Δ NLL=0.00150。E1 仅在排序完成后用于评价比较，未参与行为模型选择、参数拟合或特征选择。

  相对 Bias-only 的均值改善仅属候选线索，未达到本轮门槛，亦未超过已有 Clean-only E1，尚不能声称优于已有 Clean-only 校准。

  仅作为预注册复验假设保留的一维候选：A: D_audio；Brier 改善 3/5 Seed，NLL 改善 4/5 Seed。该候选未通过本轮门槛，不作为已证实改进。

  均值改善主要由 Seed 20261205 的 Δ Brier=-0.004525 拉动，不能把该均值优势解释为跨 Seed 稳定改善。

  在 δ-signed 上加入 μ 后，Brier 均值从 0.217096 变为 0.217782；Δ Brier=0.00069、Δ NLL=0.00188（两项均恶化，未显示 μ 的互补价值）。

  在 δ-absolute 上加入 μ 后，Brier 均值从 0.217068 变为 0.217995；Δ Brier=0.00093、Δ NLL=0.00267（两项均恶化，未显示 μ 的互补价值）。

  JS+D 联合模型的 Brier/NLL 均值均不如 D-only，当前未支持加入 JS 的互补收益。

  全六权重 JS/D 相对 Bias-only 的 Brier/NLL 均值均更差，不保留为已证实的改进方案。

  模态次级队列 audio_full 为 1048 条话语/114 个 Dialogue，相对自身 Bias-only 的 Δ Brier=0.00003385、Δ NLL=0.00012189，改善 Seed 为 1/5、1/5；该更广音频覆盖中，B_audio（JS+D）相对自身 Bias-only 的收益未复现。次级队列没有测 A_d_audio-only，不能据此判定 D_A 单指标在完整音频队列失败；该项留待未来预注册验证。不能以两队列绝对指标作比较。

- MELD D_A 在控制 logit(C0) 后的残差相关为正的 Seed 有 5/5，外层系数为正的 Fold 有 345/345；方向稳定不等于 OOF 损失改善稳定。

- 音频 D 的校准系数跨数据集反号：IEMOCAP Seed 均值平均 -0.060，MELD +0.239。因此不能假定“变化越大越不可靠”是两库通用规律。

- IEMOCAP 双向 CaliDist λ-signed 的 λ 系数 Seed 均值正/负数为 1/4，方向跨 Seed 不稳定；该 λ 路线不作为已证实改进保留。

- IEMOCAP 双向 CaliDist λ-absolute 的 λ 系数 Seed 均值正/负数为 3/2，方向跨 Seed 不稳定；该 λ 路线不作为已证实改进保留。

- MELD 双向 CaliDist λ-signed 的 λ 系数 Seed 均值正/负数为 4/1，方向跨 Seed 不稳定；该 λ 路线不作为已证实改进保留。

- MELD 双向 CaliDist λ-absolute 的 λ 系数 Seed 均值正/负数为 3/2，方向跨 Seed 不稳定；该 λ 路线不作为已证实改进保留。

- IEMOCAP D: δ-absolute-only 的系数 Seed 均值平均±SD 为 +0.168±0.151，正/负 Seed 为 5/0。

- IEMOCAP D: δ-signed-only 的系数 Seed 均值平均±SD 为 -0.071±0.120，正/负 Seed 为 1/4。方向跨 Seed 不稳定。

- IEMOCAP D: μ-only 的系数 Seed 均值平均±SD 为 +0.012±0.026，正/负 Seed 为 3/2。方向跨 Seed 不稳定。μ 与 r0 原始 Pearson 相关均值为 -0.133；该原始负相关未转化为通过门槛的 OOF 增量，说明 raw 关联不等于增量预测价值。

- MELD D: δ-absolute-only 的系数 Seed 均值平均±SD 为 -0.052±0.141，正/负 Seed 为 1/4。方向跨 Seed 不稳定。

- MELD D: δ-signed-only 的系数 Seed 均值平均±SD 为 -0.104±0.118，正/负 Seed 为 0/5。

- MELD D: μ-only 的系数 Seed 均值平均±SD 为 -0.137±0.063，正/负 Seed 为 0/5。μ 与 r0 原始 Pearson 相关均值为 -0.169；该原始负相关未转化为通过门槛的 OOF 增量，说明 raw 关联不等于增量预测价值。

- IEMOCAP 六权重留出模态贡献的数值抵消约 39.0%，该描述仅反映有符号贡献相加，不能据此证明抵消有害。

- MELD 六权重留出模态贡献的数值抵消约 33.8%，该描述仅反映有符号贡献相加，不能据此证明抵消有害。

- IEMOCAP 的 λ 极端值至少在一个 Seed/定义中超过典型中位幅度 100 倍，结合下列训练 MinMax 分布可见多数常规分数被极值压缩。直接 μ/δ 分量优先作为可解释的探索对象，不凭本轮结果重新设计 epsilon、绝对值或截断规则。

- MELD 的 λ 极端值至少在一个 Seed/定义中超过典型中位幅度 100 倍，结合下列训练 MinMax 分布可见多数常规分数被极值压缩。直接 μ/δ 分量优先作为可解释的探索对象，不凭本轮结果重新设计 epsilon、绝对值或截断规则。

## 实验设计与冻结协议

- A：C0 分别加入一个 JS_T、D_T、JS_A、D_A、JS_V 或 D_V。
- B：Text、Audio、Visual 各自加入 JS+D；在覆盖允许时另做各模态完整有效队列，逐一比较自身样本上的 Bias-only。
- C：JS-only、D-only、JS+D，与 Bias-only 对照；六权重 JS+D 复用经核验的历史参数和结果。
- D：μ-only、δ-signed-only、δ-absolute-only、μ+δ-signed、μ+δ-absolute，直接行为量均采用 `sigmoid(logit(C0)+b+w·z(X))`。已有双向 λ-signed/λ-absolute 作为独立比值模型直接复用。

外层 Leave-One-Dialogue-Out，内层 3-Fold 按 Dialogue 分组。各数据集 L2 候选沿用冻结实现：IEMOCAP = {0.03, 0.1, 0.3}，MELD = {0.003, 0.01, 0.03}。目标函数为均值 Binary Brier + 0.5×L2×行为权重平方和，偏置不惩罚。标准化和 λ MinMax 均仅训练折拟合。行为缺失不填零。同一队列各模型共享 Dialogue 分组；类别不足的训练折标记不可估计，不改变分组或损失。

## 样本覆盖与比较边界

- IEMOCAP / audio_full：每 Seed 593 条话语 / 12 个 Dialogue。

- IEMOCAP / common：每 Seed 214 条话语 / 12 个 Dialogue。

- IEMOCAP / text_full：每 Seed 240 条话语 / 12 个 Dialogue。

- IEMOCAP / visual_full：每 Seed 600 条话语 / 12 个 Dialogue。

- MELD / audio_full：每 Seed 1048 条话语 / 114 个 Dialogue。

- MELD / common：每 Seed 152 条话语 / 69 个 Dialogue。

- MELD / text_full：每 Seed 329 条话语 / 94 个 Dialogue。

- MELD / visual_full：每 Seed 421 条话语 / 104 个 Dialogue。

主比较冻结共同有效队列应为 IEMOCAP 214/12、MELD 152/69（话语/Dialogue），实际签名与样本摘要以 DATA_SOURCE_MANIFEST.json 为准。次级模态队列的绝对指标受样本选择影响，不得用于跨队列直接判断模态优劣。次级队列的“完整”指该模态自身 JS/D 均有有效观测，仍按冻结规则对可用 primary 条件等权汇总；并非要求所有物理条件均被接受。不同 Seed 共享 Dialogue，不能作为五个独立统计样本宣称显著性。

既有 E1 OOF 沿用完整已知标签 Validation 的 LODO 拟合输出（IEMOCAP 646、MELD 1109 条话语），本轮仅截取共同队列的 214/152 条话语评价；行为模型与 Bias-only 在对应共同队列内拟合。E1 与行为模型共享最终评价样本，但训练队列和校准族不同，因此 E1 差距不是纯特征贡献结论。E1 保持既有输出，未重新拟合。

## 五 Seed 结果

均值 ± 样本标准差（ddof=1）；Δ 为方法减同 Seed、同队列 Bias-only，Brier/NLL/ECE15 越低越好。预设描述性增益要求 Brier、NLL 均值均下降，且各自至少 4/5 Seed 下降。所有五 Seed 必须可估计；缺失不得作为改善。

### IEMOCAP / audio_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.20486 ± 0.01303 | 0.59918 ± 0.03391 | 0.07939 ± 0.02107 | 0.66321 ± 0.02092 | 0.81941 ± 0.02648 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: audio JS+D | 0.20444 ± 0.01270 | 0.60049 ± 0.03124 | 0.07411 ± 0.02348 | 0.66503 ± 0.02083 | 0.81777 ± 0.02436 | -0.00042 | 0.00131 | 1/5 / 1/5 | 未达到 |

### IEMOCAP / common

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0 | 0.20603 ± 0.01636 | 0.60097 ± 0.04493 | 0.11696 ± 0.03280 | 0.68692 ± 0.04222 | 0.83959 ± 0.02147 | -0.00071 | 0.00421 | 4/5 / 3/5 | 未达到 |
| 既有 E1 OOF | 0.20550 ± 0.01231 | 0.59838 ± 0.02790 | 0.05848 ± 0.03329 | 0.64165 ± 0.05529 | 0.78294 ± 0.04365 | -0.00124 | 0.00162 | 4/5 / 2/5 | 未达到 |
| Bias-only | 0.20674 ± 0.01518 | 0.59676 ± 0.02981 | 0.10214 ± 0.02898 | 0.66116 ± 0.04716 | 0.82545 ± 0.02304 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| 原 CaliDist λ-signed | 0.20471 ± 0.01537 | 0.59474 ± 0.03695 | 0.09211 ± 0.01636 | 0.65222 ± 0.05779 | 0.79935 ± 0.04579 | -0.00203 | -0.00202 | 3/5 / 1/5 | 未达到 |
| 原 CaliDist λ-absolute | 0.20516 ± 0.01464 | 0.59507 ± 0.03433 | 0.08703 ± 0.01868 | 0.65056 ± 0.05541 | 0.80089 ± 0.04473 | -0.00159 | -0.00169 | 3/5 / 2/5 | 未达到 |
| 双向 CaliDist λ-signed | 0.20688 ± 0.01513 | 0.59704 ± 0.02979 | 0.10351 ± 0.03059 | 0.66055 ± 0.04778 | 0.82504 ± 0.02359 | 0.00014 | 0.00028 | 0/5 / 0/5 | 未达到 |
| 双向 CaliDist λ-absolute | 0.20697 ± 0.01533 | 0.59721 ± 0.03034 | 0.10515 ± 0.02859 | 0.66033 ± 0.04808 | 0.82513 ± 0.02396 | 0.00023 | 0.00045 | 1/5 / 1/5 | 未达到 |
| C: JS+D（已有六权重） | 0.21041 ± 0.01478 | 0.61249 ± 0.03595 | 0.10840 ± 0.02325 | 0.64917 ± 0.04956 | 0.81477 ± 0.02685 | 0.00367 | 0.01573 | 0/5 / 0/5 | 未达到 |
| C: JS-only | 0.20993 ± 0.01537 | 0.61111 ± 0.03619 | 0.10154 ± 0.03565 | 0.64930 ± 0.05393 | 0.81542 ± 0.02670 | 0.00318 | 0.01435 | 0/5 / 0/5 | 未达到 |
| C: D-only | 0.21020 ± 0.01476 | 0.60542 ± 0.03050 | 0.10878 ± 0.02514 | 0.65409 ± 0.04625 | 0.82253 ± 0.02251 | 0.00345 | 0.00866 | 0/5 / 0/5 | 未达到 |
| D: μ-only | 0.20766 ± 0.01526 | 0.59869 ± 0.03003 | 0.10408 ± 0.03520 | 0.65858 ± 0.04750 | 0.82436 ± 0.02313 | 0.00092 | 0.00193 | 0/5 / 0/5 | 未达到 |
| D: δ-signed-only | 0.20661 ± 0.01596 | 0.59650 ± 0.03017 | 0.10188 ± 0.03057 | 0.66065 ± 0.04445 | 0.82403 ± 0.02204 | -0.00013 | -0.00026 | 1/5 / 1/5 | 未达到 |
| D: δ-absolute-only | 0.20452 ± 0.01053 | 0.59225 ± 0.02154 | 0.10263 ± 0.02404 | 0.66639 ± 0.03968 | 0.82763 ± 0.01786 | -0.00223 | -0.00451 | 3/5 / 3/5 | 未达到 |
| D: μ+δ-signed | 0.20791 ± 0.01528 | 0.59955 ± 0.02844 | 0.10350 ± 0.02727 | 0.65634 ± 0.04548 | 0.82260 ± 0.02068 | 0.00116 | 0.00279 | 1/5 / 1/5 | 未达到 |
| D: μ+δ-absolute | 0.20638 ± 0.01157 | 0.59650 ± 0.02312 | 0.11440 ± 0.03167 | 0.66154 ± 0.04270 | 0.82548 ± 0.01675 | -0.00036 | -0.00026 | 1/5 / 2/5 | 未达到 |
| A: JS_text | 0.20765 ± 0.01419 | 0.59813 ± 0.02829 | 0.10495 ± 0.02747 | 0.65818 ± 0.04580 | 0.82496 ± 0.02387 | 0.00091 | 0.00137 | 1/5 / 2/5 | 未达到 |
| A: D_text | 0.20837 ± 0.01467 | 0.60032 ± 0.02957 | 0.10378 ± 0.03156 | 0.65850 ± 0.04775 | 0.82457 ± 0.02314 | 0.00163 | 0.00356 | 0/5 / 0/5 | 未达到 |
| A: JS_audio | 0.20853 ± 0.01730 | 0.61018 ± 0.04144 | 0.10589 ± 0.03636 | 0.65440 ± 0.05391 | 0.81461 ± 0.02983 | 0.00178 | 0.01342 | 2/5 / 2/5 | 未达到 |
| A: D_audio | 0.20778 ± 0.01520 | 0.59902 ± 0.02991 | 0.09997 ± 0.02848 | 0.66055 ± 0.04420 | 0.82590 ± 0.02225 | 0.00104 | 0.00226 | 0/5 / 0/5 | 未达到 |
| A: JS_visual | 0.20815 ± 0.01446 | 0.60053 ± 0.02772 | 0.10505 ± 0.03172 | 0.65496 ± 0.04883 | 0.82244 ± 0.02243 | 0.00141 | 0.00377 | 1/5 / 1/5 | 未达到 |
| A: D_visual | 0.20805 ± 0.01533 | 0.60024 ± 0.03030 | 0.10604 ± 0.02999 | 0.65792 ± 0.04487 | 0.82361 ± 0.02303 | 0.00131 | 0.00348 | 0/5 / 0/5 | 未达到 |
| B: text JS+D | 0.20814 ± 0.01414 | 0.59919 ± 0.02769 | 0.10228 ± 0.02679 | 0.65750 ± 0.04642 | 0.82476 ± 0.02270 | 0.00140 | 0.00243 | 1/5 / 2/5 | 未达到 |
| B: audio JS+D | 0.20828 ± 0.01588 | 0.60780 ± 0.03681 | 0.10255 ± 0.02719 | 0.65658 ± 0.04838 | 0.81854 ± 0.02419 | 0.00153 | 0.01104 | 0/5 / 0/5 | 未达到 |
| B: visual JS+D | 0.20860 ± 0.01459 | 0.60223 ± 0.02849 | 0.10337 ± 0.02564 | 0.65464 ± 0.04658 | 0.82112 ± 0.02312 | 0.00186 | 0.00547 | 0/5 / 0/5 | 未达到 |

### IEMOCAP / text_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.20971 ± 0.01559 | 0.60526 ± 0.03030 | 0.10304 ± 0.03409 | 0.66134 ± 0.04639 | 0.81741 ± 0.02093 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: text JS+D | 0.21196 ± 0.01462 | 0.61095 ± 0.02896 | 0.10610 ± 0.03618 | 0.65644 ± 0.04474 | 0.81539 ± 0.02082 | 0.00224 | 0.00569 | 0/5 / 0/5 | 未达到 |

### IEMOCAP / visual_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.20655 ± 0.01182 | 0.60424 ± 0.03027 | 0.08272 ± 0.02242 | 0.66025 ± 0.01835 | 0.81704 ± 0.02179 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: visual JS+D | 0.20670 ± 0.01465 | 0.60418 ± 0.03763 | 0.08412 ± 0.02717 | 0.66188 ± 0.03220 | 0.81835 ± 0.02707 | 0.00015 | -0.00006 | 1/5 / 1/5 | 未达到 |

### MELD / audio_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.20756 ± 0.00361 | 0.60404 ± 0.00771 | 0.03644 ± 0.01651 | 0.67494 ± 0.01605 | 0.77536 ± 0.01184 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: audio JS+D | 0.20759 ± 0.00422 | 0.60416 ± 0.00917 | 0.03961 ± 0.01391 | 0.67390 ± 0.01781 | 0.77419 ± 0.01335 | 0.00003 | 0.00012 | 1/5 / 1/5 | 未达到 |

### MELD / common

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E0 | 0.24192 ± 0.00963 | 0.67716 ± 0.01996 | 0.18016 ± 0.02934 | 0.64243 ± 0.02159 | 0.75776 ± 0.02394 | 0.02605 | 0.05273 | 0/5 / 0/5 | 未达到 |
| 既有 E1 OOF | 0.21364 ± 0.00182 | 0.61837 ± 0.00609 | 0.08436 ± 0.02437 | 0.63761 ± 0.02146 | 0.75254 ± 0.02373 | -0.00222 | -0.00606 | 5/5 / 5/5 | 达到 |
| Bias-only | 0.21586 ± 0.00191 | 0.62443 ± 0.00662 | 0.07961 ± 0.01512 | 0.62420 ± 0.02164 | 0.74555 ± 0.02450 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| 原 CaliDist λ-signed | 0.24097 ± 0.01247 | 0.67462 ± 0.02711 | 0.18046 ± 0.02945 | 0.64656 ± 0.02775 | 0.76375 ± 0.03577 | 0.02510 | 0.05019 | 0/5 / 0/5 | 未达到 |
| 原 CaliDist λ-absolute | 0.24192 ± 0.00963 | 0.67716 ± 0.01996 | 0.18016 ± 0.02934 | 0.64243 ± 0.02159 | 0.75776 ± 0.02394 | 0.02605 | 0.05273 | 0/5 / 0/5 | 未达到 |
| 双向 CaliDist λ-signed | 0.21776 ± 0.00172 | 0.63001 ± 0.00588 | 0.08128 ± 0.02236 | 0.61466 ± 0.01321 | 0.73688 ± 0.01442 | 0.00190 | 0.00558 | 1/5 / 1/5 | 未达到 |
| 双向 CaliDist λ-absolute | 0.21471 ± 0.00419 | 0.62105 ± 0.01207 | 0.08482 ± 0.01812 | 0.62769 ± 0.01290 | 0.75104 ± 0.02797 | -0.00115 | -0.00338 | 3/5 / 3/5 | 未达到 |
| C: JS+D（已有六权重） | 0.21853 ± 0.00511 | 0.63105 ± 0.01353 | 0.08153 ± 0.02439 | 0.61620 ± 0.02630 | 0.73889 ± 0.02898 | 0.00267 | 0.00662 | 1/5 / 1/5 | 未达到 |
| C: JS-only | 0.21967 ± 0.00238 | 0.63429 ± 0.00737 | 0.09234 ± 0.00768 | 0.60588 ± 0.02178 | 0.72736 ± 0.02563 | 0.00381 | 0.00986 | 0/5 / 0/5 | 未达到 |
| C: D-only | 0.21594 ± 0.00457 | 0.62380 ± 0.01147 | 0.08262 ± 0.01783 | 0.62826 ± 0.02361 | 0.75137 ± 0.02231 | 0.00008 | -0.00063 | 1/5 / 1/5 | 未达到 |
| D: μ-only | 0.21676 ± 0.00123 | 0.62681 ± 0.00447 | 0.08623 ± 0.01429 | 0.62468 ± 0.01641 | 0.74551 ± 0.01800 | 0.00089 | 0.00238 | 1/5 / 1/5 | 未达到 |
| D: δ-signed-only | 0.21710 ± 0.00280 | 0.62714 ± 0.00752 | 0.07401 ± 0.02234 | 0.62020 ± 0.01365 | 0.73976 ± 0.02112 | 0.00123 | 0.00271 | 1/5 / 1/5 | 未达到 |
| D: δ-absolute-only | 0.21707 ± 0.00100 | 0.62720 ± 0.00473 | 0.07261 ± 0.02305 | 0.61744 ± 0.01970 | 0.74069 ± 0.01800 | 0.00120 | 0.00277 | 1/5 / 1/5 | 未达到 |
| D: μ+δ-signed | 0.21778 ± 0.00241 | 0.62902 ± 0.00570 | 0.08394 ± 0.00876 | 0.61916 ± 0.00926 | 0.73904 ± 0.01491 | 0.00192 | 0.00459 | 2/5 / 2/5 | 未达到 |
| D: μ+δ-absolute | 0.21799 ± 0.00069 | 0.62986 ± 0.00396 | 0.08457 ± 0.00995 | 0.61767 ± 0.01763 | 0.73819 ± 0.01523 | 0.00213 | 0.00543 | 1/5 / 1/5 | 未达到 |
| A: JS_text | 0.21738 ± 0.00178 | 0.62806 ± 0.00613 | 0.08403 ± 0.01449 | 0.61792 ± 0.01980 | 0.73954 ± 0.02280 | 0.00152 | 0.00363 | 0/5 / 0/5 | 未达到 |
| A: D_text | 0.21644 ± 0.00323 | 0.62594 ± 0.00803 | 0.08189 ± 0.00909 | 0.62068 ± 0.01840 | 0.73896 ± 0.02197 | 0.00057 | 0.00151 | 2/5 / 2/5 | 未达到 |
| A: JS_audio | 0.21729 ± 0.00168 | 0.62847 ± 0.00617 | 0.07770 ± 0.01867 | 0.61582 ± 0.02144 | 0.73801 ± 0.02685 | 0.00143 | 0.00404 | 0/5 / 0/5 | 未达到 |
| A: D_audio | 0.21430 ± 0.00420 | 0.61987 ± 0.01173 | 0.07912 ± 0.01831 | 0.63390 ± 0.03058 | 0.76110 ± 0.02644 | -0.00157 | -0.00457 | 3/5 / 4/5 | 未达到 |
| A: JS_visual | 0.21687 ± 0.00255 | 0.62732 ± 0.00740 | 0.08902 ± 0.01349 | 0.62126 ± 0.02168 | 0.74066 ± 0.02201 | 0.00100 | 0.00289 | 1/5 / 0/5 | 未达到 |
| A: D_visual | 0.21706 ± 0.00101 | 0.62689 ± 0.00411 | 0.07483 ± 0.00611 | 0.62304 ± 0.01731 | 0.74464 ± 0.02176 | 0.00120 | 0.00246 | 1/5 / 1/5 | 未达到 |
| B: text JS+D | 0.21717 ± 0.00399 | 0.62737 ± 0.00901 | 0.09164 ± 0.02064 | 0.62047 ± 0.01414 | 0.73961 ± 0.02019 | 0.00130 | 0.00294 | 1/5 / 1/5 | 未达到 |
| B: audio JS+D | 0.21476 ± 0.00321 | 0.62277 ± 0.01040 | 0.08980 ± 0.01892 | 0.63149 ± 0.02906 | 0.75036 ± 0.02970 | -0.00111 | -0.00166 | 3/5 / 3/5 | 未达到 |
| B: visual JS+D | 0.21886 ± 0.00220 | 0.63165 ± 0.00677 | 0.07667 ± 0.01158 | 0.61514 ± 0.01596 | 0.73811 ± 0.02170 | 0.00300 | 0.00722 | 0/5 / 0/5 | 未达到 |

### MELD / text_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.21531 ± 0.00293 | 0.62079 ± 0.00607 | 0.04947 ± 0.02255 | 0.65896 ± 0.02544 | 0.75228 ± 0.01083 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: text JS+D | 0.21574 ± 0.00150 | 0.62204 ± 0.00329 | 0.04728 ± 0.00667 | 0.65747 ± 0.02136 | 0.74732 ± 0.01149 | 0.00044 | 0.00125 | 1/5 / 1/5 | 未达到 |

### MELD / visual_full

| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bias-only | 0.20498 ± 0.00425 | 0.59890 ± 0.00933 | 0.05604 ± 0.01371 | 0.66532 ± 0.01454 | 0.77502 ± 0.01368 | 0.00000 | 0.00000 | 0/5 / 0/5 | 未达到 |
| B: visual JS+D | 0.20534 ± 0.00442 | 0.60027 ± 0.01001 | 0.06152 ± 0.01808 | 0.65971 ± 0.01545 | 0.77068 ± 0.01798 | 0.00036 | 0.00137 | 1/5 / 0/5 | 未达到 |

## 每 Seed 配对改善

完整五指标和差值见 PER_SEED_METRICS.csv；下表列出全部新增消融的 Brier/NLL 差值，负值为改善。

| 数据集 | 队列 | 模型 | Seed | Δ Brier | Δ NLL | 状态 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| IEMOCAP | audio_full | B: audio JS+D | 20261203 | 0.00017 | 0.01038 | OK |
| IEMOCAP | audio_full | B: audio JS+D | 20261204 | 0.00014 | 0.00067 | OK |
| IEMOCAP | audio_full | B: audio JS+D | 20261205 | 0.00009 | 0.00019 | OK |
| IEMOCAP | audio_full | B: audio JS+D | 20261206 | 0.00029 | 0.00060 | OK |
| IEMOCAP | audio_full | B: audio JS+D | 20261207 | -0.00279 | -0.00530 | OK |
| IEMOCAP | common | C: JS-only | 20261203 | 0.00440 | 0.01660 | OK |
| IEMOCAP | common | C: JS-only | 20261204 | 0.00181 | 0.00403 | OK |
| IEMOCAP | common | C: JS-only | 20261205 | 0.00072 | 0.00075 | OK |
| IEMOCAP | common | C: JS-only | 20261206 | 0.00749 | 0.04677 | OK |
| IEMOCAP | common | C: JS-only | 20261207 | 0.00149 | 0.00362 | OK |
| IEMOCAP | common | C: D-only | 20261203 | 0.00828 | 0.02239 | OK |
| IEMOCAP | common | C: D-only | 20261204 | 0.00113 | 0.00228 | OK |
| IEMOCAP | common | C: D-only | 20261205 | 0.00224 | 0.00481 | OK |
| IEMOCAP | common | C: D-only | 20261206 | 0.00188 | 0.00576 | OK |
| IEMOCAP | common | C: D-only | 20261207 | 0.00375 | 0.00807 | OK |
| IEMOCAP | common | D: μ-only | 20261203 | 0.00087 | 0.00117 | OK |
| IEMOCAP | common | D: μ-only | 20261204 | 0.00070 | 0.00148 | OK |
| IEMOCAP | common | D: μ-only | 20261205 | 0.00071 | 0.00167 | OK |
| IEMOCAP | common | D: μ-only | 20261206 | 0.00160 | 0.00366 | OK |
| IEMOCAP | common | D: μ-only | 20261207 | 0.00071 | 0.00169 | OK |
| IEMOCAP | common | D: δ-signed-only | 20261203 | -0.00627 | -0.01317 | OK |
| IEMOCAP | common | D: δ-signed-only | 20261204 | 0.00294 | 0.00621 | OK |
| IEMOCAP | common | D: δ-signed-only | 20261205 | 0.00081 | 0.00149 | OK |
| IEMOCAP | common | D: δ-signed-only | 20261206 | 0.00132 | 0.00294 | OK |
| IEMOCAP | common | D: δ-signed-only | 20261207 | 0.00055 | 0.00124 | OK |
| IEMOCAP | common | D: δ-absolute-only | 20261203 | -0.00150 | -0.00516 | OK |
| IEMOCAP | common | D: δ-absolute-only | 20261204 | 0.00266 | 0.00552 | OK |
| IEMOCAP | common | D: δ-absolute-only | 20261205 | -0.01010 | -0.01708 | OK |
| IEMOCAP | common | D: δ-absolute-only | 20261206 | -0.00265 | -0.00631 | OK |
| IEMOCAP | common | D: δ-absolute-only | 20261207 | 0.00046 | 0.00049 | OK |
| IEMOCAP | common | D: μ+δ-signed | 20261203 | -0.00351 | -0.00691 | OK |
| IEMOCAP | common | D: μ+δ-signed | 20261204 | 0.00541 | 0.01190 | OK |
| IEMOCAP | common | D: μ+δ-signed | 20261205 | 0.00131 | 0.00277 | OK |
| IEMOCAP | common | D: μ+δ-signed | 20261206 | 0.00188 | 0.00433 | OK |
| IEMOCAP | common | D: μ+δ-signed | 20261207 | 0.00072 | 0.00184 | OK |
| IEMOCAP | common | D: μ+δ-absolute | 20261203 | 0.00037 | -0.00081 | OK |
| IEMOCAP | common | D: μ+δ-absolute | 20261204 | 0.00332 | 0.00741 | OK |
| IEMOCAP | common | D: μ+δ-absolute | 20261205 | -0.00803 | -0.01295 | OK |
| IEMOCAP | common | D: μ+δ-absolute | 20261206 | 0.00182 | 0.00398 | OK |
| IEMOCAP | common | D: μ+δ-absolute | 20261207 | 0.00070 | 0.00104 | OK |
| IEMOCAP | common | A: JS_text | 20261203 | 0.00139 | 0.00249 | OK |
| IEMOCAP | common | A: JS_text | 20261204 | 0.00136 | 0.00182 | OK |
| IEMOCAP | common | A: JS_text | 20261205 | -0.00051 | -0.00107 | OK |
| IEMOCAP | common | A: JS_text | 20261206 | 0.00012 | -0.00118 | OK |
| IEMOCAP | common | A: JS_text | 20261207 | 0.00218 | 0.00478 | OK |
| IEMOCAP | common | A: D_text | 20261203 | 0.00568 | 0.01311 | OK |
| IEMOCAP | common | A: D_text | 20261204 | 0.00072 | 0.00136 | OK |
| IEMOCAP | common | A: D_text | 20261205 | 0.00062 | 0.00124 | OK |
| IEMOCAP | common | A: D_text | 20261206 | 0.00016 | 0.00056 | OK |
| IEMOCAP | common | A: D_text | 20261207 | 0.00099 | 0.00153 | OK |
| IEMOCAP | common | A: JS_audio | 20261203 | 0.00299 | 0.01334 | OK |
| IEMOCAP | common | A: JS_audio | 20261204 | -0.00077 | -0.00093 | OK |
| IEMOCAP | common | A: JS_audio | 20261205 | 0.00420 | 0.01814 | OK |
| IEMOCAP | common | A: JS_audio | 20261206 | 0.00366 | 0.03883 | OK |
| IEMOCAP | common | A: JS_audio | 20261207 | -0.00116 | -0.00230 | OK |
| IEMOCAP | common | A: D_audio | 20261203 | 0.00030 | 0.00038 | OK |
| IEMOCAP | common | A: D_audio | 20261204 | 0.00117 | 0.00253 | OK |
| IEMOCAP | common | A: D_audio | 20261205 | 0.00104 | 0.00251 | OK |
| IEMOCAP | common | A: D_audio | 20261206 | 0.00127 | 0.00287 | OK |
| IEMOCAP | common | A: D_audio | 20261207 | 0.00143 | 0.00302 | OK |
| IEMOCAP | common | A: JS_visual | 20261203 | 0.00105 | 0.00320 | OK |
| IEMOCAP | common | A: JS_visual | 20261204 | 0.00288 | 0.00616 | OK |
| IEMOCAP | common | A: JS_visual | 20261205 | -0.00103 | -0.00298 | OK |
| IEMOCAP | common | A: JS_visual | 20261206 | 0.00374 | 0.01146 | OK |
| IEMOCAP | common | A: JS_visual | 20261207 | 0.00039 | 0.00103 | OK |
| IEMOCAP | common | A: D_visual | 20261203 | 0.00050 | 0.00311 | OK |
| IEMOCAP | common | A: D_visual | 20261204 | 0.00081 | 0.00168 | OK |
| IEMOCAP | common | A: D_visual | 20261205 | 0.00170 | 0.00371 | OK |
| IEMOCAP | common | A: D_visual | 20261206 | 0.00103 | 0.00337 | OK |
| IEMOCAP | common | A: D_visual | 20261207 | 0.00248 | 0.00556 | OK |
| IEMOCAP | common | B: text JS+D | 20261203 | 0.00282 | 0.00561 | OK |
| IEMOCAP | common | B: text JS+D | 20261204 | 0.00222 | 0.00425 | OK |
| IEMOCAP | common | B: text JS+D | 20261205 | -0.00017 | -0.00082 | OK |
| IEMOCAP | common | B: text JS+D | 20261206 | 0.00059 | -0.00000 | OK |
| IEMOCAP | common | B: text JS+D | 20261207 | 0.00155 | 0.00312 | OK |
| IEMOCAP | common | B: audio JS+D | 20261203 | 0.00157 | 0.00942 | OK |
| IEMOCAP | common | B: audio JS+D | 20261204 | 0.00013 | 0.00093 | OK |
| IEMOCAP | common | B: audio JS+D | 20261205 | 0.00100 | 0.00238 | OK |
| IEMOCAP | common | B: audio JS+D | 20261206 | 0.00460 | 0.04150 | OK |
| IEMOCAP | common | B: audio JS+D | 20261207 | 0.00037 | 0.00095 | OK |
| IEMOCAP | common | B: visual JS+D | 20261203 | 0.00061 | 0.00308 | OK |
| IEMOCAP | common | B: visual JS+D | 20261204 | 0.00298 | 0.00633 | OK |
| IEMOCAP | common | B: visual JS+D | 20261205 | 0.00018 | 0.00002 | OK |
| IEMOCAP | common | B: visual JS+D | 20261206 | 0.00343 | 0.01294 | OK |
| IEMOCAP | common | B: visual JS+D | 20261207 | 0.00209 | 0.00499 | OK |
| IEMOCAP | text_full | B: text JS+D | 20261203 | 0.00605 | 0.01725 | OK |
| IEMOCAP | text_full | B: text JS+D | 20261204 | 0.00147 | 0.00310 | OK |
| IEMOCAP | text_full | B: text JS+D | 20261205 | 0.00051 | 0.00071 | OK |
| IEMOCAP | text_full | B: text JS+D | 20261206 | 0.00020 | 0.00078 | OK |
| IEMOCAP | text_full | B: text JS+D | 20261207 | 0.00298 | 0.00660 | OK |
| IEMOCAP | visual_full | B: visual JS+D | 20261203 | 0.00081 | 0.00138 | OK |
| IEMOCAP | visual_full | B: visual JS+D | 20261204 | -0.00629 | -0.01493 | OK |
| IEMOCAP | visual_full | B: visual JS+D | 20261205 | 0.00114 | 0.00266 | OK |
| IEMOCAP | visual_full | B: visual JS+D | 20261206 | 0.00323 | 0.00764 | OK |
| IEMOCAP | visual_full | B: visual JS+D | 20261207 | 0.00188 | 0.00293 | OK |
| MELD | audio_full | B: audio JS+D | 20261203 | 0.00060 | 0.00139 | OK |
| MELD | audio_full | B: audio JS+D | 20261204 | 0.00013 | 0.00050 | OK |
| MELD | audio_full | B: audio JS+D | 20261205 | -0.00116 | -0.00259 | OK |
| MELD | audio_full | B: audio JS+D | 20261206 | 0.00010 | 0.00038 | OK |
| MELD | audio_full | B: audio JS+D | 20261207 | 0.00051 | 0.00093 | OK |
| MELD | common | C: JS-only | 20261203 | 0.00346 | 0.00881 | OK |
| MELD | common | C: JS-only | 20261204 | 0.00323 | 0.01073 | OK |
| MELD | common | C: JS-only | 20261205 | 0.00560 | 0.01262 | OK |
| MELD | common | C: JS-only | 20261206 | 0.00275 | 0.00713 | OK |
| MELD | common | C: JS-only | 20261207 | 0.00401 | 0.01000 | OK |
| MELD | common | C: D-only | 20261203 | 0.00134 | 0.00093 | OK |
| MELD | common | C: D-only | 20261204 | 0.00142 | 0.00184 | OK |
| MELD | common | C: D-only | 20261205 | 0.00170 | 0.00399 | OK |
| MELD | common | C: D-only | 20261206 | -0.00543 | -0.01160 | OK |
| MELD | common | C: D-only | 20261207 | 0.00137 | 0.00169 | OK |
| MELD | common | D: μ-only | 20261203 | 0.00112 | 0.00320 | OK |
| MELD | common | D: μ-only | 20261204 | 0.00061 | 0.00135 | OK |
| MELD | common | D: μ-only | 20261205 | 0.00285 | 0.00669 | OK |
| MELD | common | D: μ-only | 20261206 | 0.00119 | 0.00308 | OK |
| MELD | common | D: μ-only | 20261207 | -0.00131 | -0.00243 | OK |
| MELD | common | D: δ-signed-only | 20261203 | 0.00226 | 0.00526 | OK |
| MELD | common | D: δ-signed-only | 20261204 | -0.00233 | -0.00556 | OK |
| MELD | common | D: δ-signed-only | 20261205 | 0.00242 | 0.00549 | OK |
| MELD | common | D: δ-signed-only | 20261206 | 0.00163 | 0.00396 | OK |
| MELD | common | D: δ-signed-only | 20261207 | 0.00218 | 0.00442 | OK |
| MELD | common | D: δ-absolute-only | 20261203 | 0.00203 | 0.00541 | OK |
| MELD | common | D: δ-absolute-only | 20261204 | 0.00149 | 0.00410 | OK |
| MELD | common | D: δ-absolute-only | 20261205 | 0.00106 | 0.00218 | OK |
| MELD | common | D: δ-absolute-only | 20261206 | 0.00226 | 0.00526 | OK |
| MELD | common | D: δ-absolute-only | 20261207 | -0.00082 | -0.00311 | OK |
| MELD | common | D: μ+δ-signed | 20261203 | 0.00319 | 0.00794 | OK |
| MELD | common | D: μ+δ-signed | 20261204 | -0.00131 | -0.00276 | OK |
| MELD | common | D: μ+δ-signed | 20261205 | 0.00548 | 0.01264 | OK |
| MELD | common | D: μ+δ-signed | 20261206 | 0.00231 | 0.00578 | OK |
| MELD | common | D: μ+δ-signed | 20261207 | -0.00008 | -0.00065 | OK |
| MELD | common | D: μ+δ-absolute | 20261203 | 0.00263 | 0.00790 | OK |
| MELD | common | D: μ+δ-absolute | 20261204 | 0.00225 | 0.00596 | OK |
| MELD | common | D: μ+δ-absolute | 20261205 | 0.00315 | 0.00680 | OK |
| MELD | common | D: μ+δ-absolute | 20261206 | 0.00320 | 0.00796 | OK |
| MELD | common | D: μ+δ-absolute | 20261207 | -0.00058 | -0.00145 | OK |
| MELD | common | A: JS_text | 20261203 | 0.00118 | 0.00271 | OK |
| MELD | common | A: JS_text | 20261204 | 0.00130 | 0.00354 | OK |
| MELD | common | A: JS_text | 20261205 | 0.00179 | 0.00423 | OK |
| MELD | common | A: JS_text | 20261206 | 0.00184 | 0.00440 | OK |
| MELD | common | A: JS_text | 20261207 | 0.00146 | 0.00325 | OK |
| MELD | common | A: D_text | 20261203 | 0.00159 | 0.00322 | OK |
| MELD | common | A: D_text | 20261204 | -0.00208 | -0.00381 | OK |
| MELD | common | A: D_text | 20261205 | 0.00303 | 0.00704 | OK |
| MELD | common | A: D_text | 20261206 | -0.00120 | -0.00157 | OK |
| MELD | common | A: D_text | 20261207 | 0.00153 | 0.00268 | OK |
| MELD | common | A: JS_audio | 20261203 | 0.00177 | 0.00406 | OK |
| MELD | common | A: JS_audio | 20261204 | 0.00010 | 0.00353 | OK |
| MELD | common | A: JS_audio | 20261205 | 0.00172 | 0.00406 | OK |
| MELD | common | A: JS_audio | 20261206 | 0.00229 | 0.00494 | OK |
| MELD | common | A: JS_audio | 20261207 | 0.00125 | 0.00364 | OK |
| MELD | common | A: D_audio | 20261203 | 0.00014 | -0.00170 | OK |
| MELD | common | A: D_audio | 20261204 | 0.00133 | 0.00313 | OK |
| MELD | common | A: D_audio | 20261205 | -0.00453 | -0.01026 | OK |
| MELD | common | A: D_audio | 20261206 | -0.00446 | -0.01132 | OK |
| MELD | common | A: D_audio | 20261207 | -0.00032 | -0.00268 | OK |
| MELD | common | A: JS_visual | 20261203 | 0.00079 | 0.00271 | OK |
| MELD | common | A: JS_visual | 20261204 | 0.00100 | 0.00282 | OK |
| MELD | common | A: JS_visual | 20261205 | 0.00208 | 0.00441 | OK |
| MELD | common | A: JS_visual | 20261206 | -0.00040 | 0.00079 | OK |
| MELD | common | A: JS_visual | 20261207 | 0.00154 | 0.00372 | OK |
| MELD | common | A: D_visual | 20261203 | 0.00035 | 0.00069 | OK |
| MELD | common | A: D_visual | 20261204 | 0.00125 | 0.00055 | OK |
| MELD | common | A: D_visual | 20261205 | 0.00287 | 0.00620 | OK |
| MELD | common | A: D_visual | 20261206 | 0.00232 | 0.00542 | OK |
| MELD | common | A: D_visual | 20261207 | -0.00079 | -0.00057 | OK |
| MELD | common | B: text JS+D | 20261203 | 0.00233 | 0.00441 | OK |
| MELD | common | B: text JS+D | 20261204 | -0.00398 | -0.00793 | OK |
| MELD | common | B: text JS+D | 20261205 | 0.00443 | 0.00990 | OK |
| MELD | common | B: text JS+D | 20261206 | 0.00065 | 0.00235 | OK |
| MELD | common | B: text JS+D | 20261207 | 0.00309 | 0.00595 | OK |
| MELD | common | B: audio JS+D | 20261203 | 0.00096 | 0.00172 | OK |
| MELD | common | B: audio JS+D | 20261204 | 0.00118 | 0.00611 | OK |
| MELD | common | B: audio JS+D | 20261205 | -0.00302 | -0.00543 | OK |
| MELD | common | B: audio JS+D | 20261206 | -0.00305 | -0.00756 | OK |
| MELD | common | B: audio JS+D | 20261207 | -0.00160 | -0.00314 | OK |
| MELD | common | B: visual JS+D | 20261203 | 0.00278 | 0.00662 | OK |
| MELD | common | B: visual JS+D | 20261204 | 0.00257 | 0.00462 | OK |
| MELD | common | B: visual JS+D | 20261205 | 0.00526 | 0.01142 | OK |
| MELD | common | B: visual JS+D | 20261206 | 0.00193 | 0.00591 | OK |
| MELD | common | B: visual JS+D | 20261207 | 0.00244 | 0.00752 | OK |
| MELD | text_full | B: text JS+D | 20261203 | 0.00145 | 0.00289 | OK |
| MELD | text_full | B: text JS+D | 20261204 | 0.00018 | 0.00069 | OK |
| MELD | text_full | B: text JS+D | 20261205 | 0.00170 | 0.00408 | OK |
| MELD | text_full | B: text JS+D | 20261206 | -0.00225 | -0.00390 | OK |
| MELD | text_full | B: text JS+D | 20261207 | 0.00111 | 0.00250 | OK |
| MELD | visual_full | B: visual JS+D | 20261203 | -0.00023 | 0.00013 | OK |
| MELD | visual_full | B: visual JS+D | 20261204 | 0.00045 | 0.00202 | OK |
| MELD | visual_full | B: visual JS+D | 20261205 | 0.00043 | 0.00069 | OK |
| MELD | visual_full | B: visual JS+D | 20261206 | 0.00106 | 0.00259 | OK |
| MELD | visual_full | B: visual JS+D | 20261207 | 0.00009 | 0.00140 | OK |

## JS/D 与 μ/δ/λ 的区别

JS 是 Clean 与 Corrupted 全分布的 Jensen–Shannon 差异；D 是 Clean 预测类概率的有符号下降，D<0 表示干扰后该类概率上升。μ 是条件内 `mean(flip × Corrupted top1 confidence)`；δ 是 `C0 − mean(Corrupted top1 confidence)`，δ 与 D 的被比较概率不同，不能替换。先按各固定条件的实际 K 汇总，再按冻结规则汇总模态与三模态。δ-absolute 使用汇总 δ 的绝对值，不改为逐变体绝对变化平均。

原始比值分数严格为 `λ_signed=(1−μ)/(δ+1e−10)` 和 `λ_absolute=(1−μ)/(|δ|+1e−10)`。直接 μ、δ 模型不属于该 λ 公式。原 CaliDist 用训练折 MinMax×10 后的 λ 乘性缩减 C0；双向 CaliDist 以训练标准化 λ 对 Clean logit 作有符号修正。直接 μ+δ 与这两类模型分别报告。

## 关联、冗余、抵消与稳定性

FEATURE_ASSOCIATION.csv 给出各行为量与 Clean 正确性的原始 Pearson/Spearman 方向及控制 logit(C0) 的残差相关。控制 C0 后相关仍然是线性描述，本轮证据限于固定 logit(C0) 系数为 1 的校准族内增量预测价值；行为量可能补偿 C0 校准曲线的失配，不能据相关或配对损失证明数学条件独立或因果贡献。

CONDITION_DIAGNOSTICS.csv 保存 JS/D 成对相关、模态间相关、各条件覆盖与可计算的贡献抵消诊断。高度相关提示冗余；组合相对单项或同模态模型没有稳定改善时，不能自动声称互补。正负贡献同时出现也不等于有害抵消，应结合留出损失与 Fold/Seed 方向。COEFFICIENT_STABILITY.csv 保存系数范围、离散度和符号比例；系数方向针对标准化特征、在固定 Clean logit 之后解释。Fold 之间训练样本重叠，因此不把 Fold 数量当成独立样本。

CALIDIST_COMPONENTS.csv 检查 μ、δ 负值与近零比例、λ 原始极值与分位数、训练 MinMax 前后分布、留出分数超出训练范围和裁剪比例。δ 接近零或 signed δ 接近 −epsilon 时分母可能使 λ 极端；训练极值可压缩多数样本的 MinMax 变化。所有诊断复用既定 epsilon 和 signed/absolute 定义，未为获得好结果改变公式。

### 行为关联方向与控制 C0 后的剩余关联

| 数据集 | 特征 | Pearson vs r0 均值±SD | 控制 logit(C0) 后均值±SD | 控制后正/负 Seed |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | d_audio | -0.071 ± 0.064 | -0.075 ± 0.042 | 0/5 |
| IEMOCAP | d_text | 0.055 ± 0.027 | 0.055 ± 0.014 | 5/0 |
| IEMOCAP | d_visual | 0.030 ± 0.097 | 0.031 ± 0.089 | 4/1 |
| IEMOCAP | delta_absolute | -0.023 ± 0.065 | 0.089 ± 0.049 | 5/0 |
| IEMOCAP | delta_signed | 0.070 ± 0.102 | 0.008 ± 0.096 | 3/2 |
| IEMOCAP | js_audio | -0.093 ± 0.073 | -0.041 ± 0.091 | 1/4 |
| IEMOCAP | js_text | 0.031 ± 0.032 | 0.069 ± 0.020 | 5/0 |
| IEMOCAP | js_visual | -0.108 ± 0.092 | -0.019 ± 0.081 | 2/3 |
| IEMOCAP | mu | -0.133 ± 0.058 | -0.044 ± 0.059 | 2/3 |
| MELD | d_audio | 0.137 ± 0.026 | 0.133 ± 0.037 | 5/0 |
| MELD | d_text | -0.024 ± 0.031 | -0.084 ± 0.046 | 0/5 |
| MELD | d_visual | -0.043 ± 0.067 | -0.061 ± 0.065 | 2/3 |
| MELD | delta_absolute | -0.040 ± 0.052 | -0.047 ± 0.068 | 1/4 |
| MELD | delta_signed | 0.072 ± 0.055 | -0.050 ± 0.055 | 1/4 |
| MELD | js_audio | -0.038 ± 0.049 | -0.013 ± 0.046 | 2/3 |
| MELD | js_text | -0.008 ± 0.025 | -0.026 ± 0.029 | 2/3 |
| MELD | js_visual | -0.044 ± 0.063 | -0.013 ± 0.081 | 2/3 |
| MELD | mu | -0.169 ± 0.030 | -0.107 ± 0.040 | 0/5 |

正相关表示行为量越高、Clean 正确性越高；负相关相反。固定 logit(C0) 的系数是预测残差方向，此线性残差相关不足以证明条件独立信息。本轮估计的是固定 logit(C0) 系数为 1 的校准族内增量预测价值，不能据此证明数学条件独立；行为量也可能补偿 C0 校准曲线的失配。

### JS/D 冗余与组合互补性

| 数据集 | 模态 | JS-D Pearson 均值±SD |
| --- | --- | ---: |
| IEMOCAP | text | 0.590 ± 0.120 |
| IEMOCAP | audio | 0.470 ± 0.431 |
| IEMOCAP | visual | 0.203 ± 0.207 |
| MELD | text | 0.764 ± 0.059 |
| MELD | audio | 0.333 ± 0.074 |
| MELD | visual | 0.233 ± 0.141 |

- IEMOCAP JS+D 相对 C: JS-only：Δ Brier=0.00049，Δ NLL=0.00138。

- IEMOCAP JS+D 相对 C: D-only：Δ Brier=0.00022，Δ NLL=0.00707。

- MELD JS+D 相对 C: JS-only：Δ Brier=-0.00114，Δ NLL=-0.00324。

- MELD JS+D 相对 C: D-only：Δ Brier=0.00259，Δ NLL=0.00725。

同模态 JS-D 的强相关提示可预测成分重叠；联合方案两项损失均低于单族只是互补性的描述性线索，并不构成独立贡献的统计证明。

### 留出折中的模态贡献抵消

| 数据集 | 模型 | 相反符号模态样本比例 | 活跃样本贡献抵消比例 |
| --- | --- | ---: | ---: |
| IEMOCAP | C: JS+D（已有六权重） | 78.88% | 39.03% |
| MELD | C: JS+D（已有六权重） | 73.82% | 33.76% |

抵消比例定义为 `1−|三模态贡献之和|/三模态贡献绝对值之和`，仅在贡献非零样本上平均。数值抵消的存在不意味着预测信息有害，必须结合组合模型的 OOF 损失判断。

### 系数 Fold 与 Seed 稳定性

| 数据集 | 队列 | 模型 | 特征 | Seed 均值±SD | Fold 内 SD 均值 | Seed 主导符号比例 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| IEMOCAP | audio_full | B: audio JS+D | d_audio | -0.076 ± 0.048 | 0.029 | 100% |
| IEMOCAP | audio_full | B: audio JS+D | js_audio | 0.015 ± 0.117 | 0.040 | 60% |
| IEMOCAP | common | 双向 CaliDist λ-signed | lambda | -0.003 ± 0.049 | 0.034 | 80% |
| IEMOCAP | common | 双向 CaliDist λ-absolute | lambda | 0.007 ± 0.050 | 0.030 | 60% |
| IEMOCAP | common | C: JS+D（已有六权重） | d_audio | -0.041 ± 0.021 | 0.017 | 100% |
| IEMOCAP | common | C: JS+D（已有六权重） | d_text | 0.008 ± 0.013 | 0.011 | 80% |
| IEMOCAP | common | C: JS+D（已有六权重） | d_visual | 0.016 ± 0.048 | 0.027 | 80% |
| IEMOCAP | common | C: JS+D（已有六权重） | js_audio | -0.001 ± 0.036 | 0.033 | 60% |
| IEMOCAP | common | C: JS+D（已有六权重） | js_text | 0.034 ± 0.011 | 0.015 | 100% |
| IEMOCAP | common | C: JS+D（已有六权重） | js_visual | 0.020 ± 0.048 | 0.030 | 60% |
| IEMOCAP | common | C: JS-only | js_audio | -0.007 ± 0.046 | 0.047 | 80% |
| IEMOCAP | common | C: JS-only | js_text | 0.041 ± 0.018 | 0.023 | 100% |
| IEMOCAP | common | C: JS-only | js_visual | 0.030 ± 0.062 | 0.045 | 60% |
| IEMOCAP | common | C: D-only | d_audio | -0.051 ± 0.027 | 0.036 | 100% |
| IEMOCAP | common | C: D-only | d_text | 0.014 ± 0.015 | 0.023 | 80% |
| IEMOCAP | common | C: D-only | d_visual | 0.015 ± 0.057 | 0.041 | 80% |
| IEMOCAP | common | D: μ-only | mu | 0.012 ± 0.026 | 0.023 | 60% |
| IEMOCAP | common | D: δ-signed-only | delta_signed | -0.071 ± 0.120 | 0.045 | 80% |
| IEMOCAP | common | D: δ-absolute-only | delta_absolute | 0.168 ± 0.151 | 0.056 | 100% |
| IEMOCAP | common | D: μ+δ-signed | delta_signed | -0.045 ± 0.073 | 0.039 | 80% |
| IEMOCAP | common | D: μ+δ-signed | mu | 0.009 ± 0.019 | 0.023 | 60% |
| IEMOCAP | common | D: μ+δ-absolute | delta_absolute | 0.136 ± 0.146 | 0.065 | 100% |
| IEMOCAP | common | D: μ+δ-absolute | mu | -0.003 ± 0.033 | 0.026 | 60% |
| IEMOCAP | common | A: JS_text | js_text | 0.077 ± 0.051 | 0.047 | 100% |
| IEMOCAP | common | A: D_text | d_text | 0.015 ± 0.023 | 0.031 | 80% |
| IEMOCAP | common | A: JS_audio | js_audio | 0.011 ± 0.085 | 0.101 | 60% |
| IEMOCAP | common | A: D_audio | d_audio | -0.060 ± 0.029 | 0.048 | 100% |
| IEMOCAP | common | A: JS_visual | js_visual | 0.032 ± 0.068 | 0.044 | 60% |
| IEMOCAP | common | A: D_visual | d_visual | 0.036 ± 0.066 | 0.046 | 80% |
| IEMOCAP | common | B: text JS+D | d_text | -0.002 ± 0.026 | 0.021 | 80% |
| IEMOCAP | common | B: text JS+D | js_text | 0.065 ± 0.044 | 0.042 | 100% |
| IEMOCAP | common | B: audio JS+D | d_audio | -0.054 ± 0.048 | 0.037 | 100% |
| IEMOCAP | common | B: audio JS+D | js_audio | 0.003 ± 0.054 | 0.051 | 60% |
| IEMOCAP | common | B: visual JS+D | d_visual | 0.018 ± 0.048 | 0.028 | 80% |
| IEMOCAP | common | B: visual JS+D | js_visual | 0.020 ± 0.049 | 0.031 | 60% |
| IEMOCAP | text_full | B: text JS+D | d_text | -0.025 ± 0.017 | 0.020 | 100% |
| IEMOCAP | text_full | B: text JS+D | js_text | 0.015 ± 0.033 | 0.025 | 60% |
| IEMOCAP | visual_full | B: visual JS+D | d_visual | 0.076 ± 0.127 | 0.032 | 100% |
| IEMOCAP | visual_full | B: visual JS+D | js_visual | 0.027 ± 0.024 | 0.018 | 80% |
| MELD | audio_full | B: audio JS+D | d_audio | 0.090 ± 0.049 | 0.010 | 100% |
| MELD | audio_full | B: audio JS+D | js_audio | -0.045 ± 0.037 | 0.006 | 80% |
| MELD | common | 双向 CaliDist λ-signed | lambda | 0.058 ± 0.130 | 0.034 | 80% |
| MELD | common | 双向 CaliDist λ-absolute | lambda | 0.210 ± 0.561 | 0.046 | 60% |
| MELD | common | C: JS+D（已有六权重） | d_audio | 0.208 ± 0.072 | 0.016 | 100% |
| MELD | common | C: JS+D（已有六权重） | d_text | -0.177 ± 0.077 | 0.021 | 100% |
| MELD | common | C: JS+D（已有六权重） | d_visual | -0.069 ± 0.117 | 0.018 | 60% |
| MELD | common | C: JS+D（已有六权重） | js_audio | -0.103 ± 0.051 | 0.014 | 100% |
| MELD | common | C: JS+D（已有六权重） | js_text | 0.051 ± 0.036 | 0.016 | 100% |
| MELD | common | C: JS+D（已有六权重） | js_visual | 0.026 ± 0.107 | 0.017 | 60% |
| MELD | common | C: JS-only | js_audio | -0.045 ± 0.056 | 0.014 | 100% |
| MELD | common | C: JS-only | js_text | -0.035 ± 0.059 | 0.015 | 60% |
| MELD | common | C: JS-only | js_visual | -0.015 ± 0.136 | 0.017 | 60% |
| MELD | common | C: D-only | d_audio | 0.190 ± 0.081 | 0.016 | 100% |
| MELD | common | C: D-only | d_text | -0.146 ± 0.077 | 0.018 | 100% |
| MELD | common | C: D-only | d_visual | -0.072 ± 0.119 | 0.017 | 60% |
| MELD | common | D: μ-only | mu | -0.137 ± 0.063 | 0.019 | 100% |
| MELD | common | D: δ-signed-only | delta_signed | -0.104 ± 0.118 | 0.021 | 100% |
| MELD | common | D: δ-absolute-only | delta_absolute | -0.052 ± 0.141 | 0.019 | 80% |
| MELD | common | D: μ+δ-signed | delta_signed | -0.113 ± 0.109 | 0.020 | 100% |
| MELD | common | D: μ+δ-signed | mu | -0.144 ± 0.064 | 0.018 | 100% |
| MELD | common | D: μ+δ-absolute | delta_absolute | -0.014 ± 0.142 | 0.020 | 60% |
| MELD | common | D: μ+δ-absolute | mu | -0.138 ± 0.029 | 0.018 | 100% |
| MELD | common | A: JS_text | js_text | -0.041 ± 0.057 | 0.016 | 60% |
| MELD | common | A: D_text | d_text | -0.151 ± 0.092 | 0.022 | 100% |
| MELD | common | A: JS_audio | js_audio | -0.049 ± 0.076 | 0.015 | 80% |
| MELD | common | A: D_audio | d_audio | 0.239 ± 0.103 | 0.030 | 100% |
| MELD | common | A: JS_visual | js_visual | -0.025 ± 0.154 | 0.021 | 60% |
| MELD | common | A: D_visual | d_visual | -0.098 ± 0.117 | 0.020 | 60% |
| MELD | common | B: text JS+D | d_text | -0.229 ± 0.174 | 0.047 | 100% |
| MELD | common | B: text JS+D | js_text | 0.096 ± 0.103 | 0.037 | 100% |
| MELD | common | B: audio JS+D | d_audio | 0.229 ± 0.073 | 0.027 | 100% |
| MELD | common | B: audio JS+D | js_audio | -0.110 ± 0.059 | 0.019 | 100% |
| MELD | common | B: visual JS+D | d_visual | -0.080 ± 0.092 | 0.020 | 60% |
| MELD | common | B: visual JS+D | js_visual | -0.001 ± 0.121 | 0.020 | 60% |
| MELD | text_full | B: text JS+D | d_text | -0.128 ± 0.136 | 0.032 | 80% |
| MELD | text_full | B: text JS+D | js_text | 0.004 ± 0.078 | 0.028 | 60% |
| MELD | visual_full | B: visual JS+D | d_visual | 0.120 ± 0.056 | 0.012 | 100% |
| MELD | visual_full | B: visual JS+D | js_visual | -0.032 ± 0.073 | 0.009 | 60% |

跨 Seed SD 基于每个 Seed 的外层系数均值；Fold 内 SD 基于各 Seed 内重叠训练折。系数接近零时，符号比例的解释应结合幅度，不能凭方向稳定就断定增量。

### μ、signed/absolute δ 与零点数值诊断

| 数据集 | 组成 | 五 Seed 总范围 | 中位数均值 | 负值比例均值 | |值|≤1e−10 比例均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| IEMOCAP | delta_absolute | [4.5693e-06, 0.1433] | 0.010293 | 0.00% | 0.00% |
| IEMOCAP | delta_signed | [-0.1433, 0.12626] | 0.0008183 | 45.42% | 0.00% |
| IEMOCAP | mu | [0, 0.46952] | 0 | 0.00% | 87.48% |
| MELD | delta_absolute | [4.8415e-05, 0.22437] | 0.013337 | 0.00% | 0.00% |
| MELD | delta_signed | [-0.12961, 0.22437] | 0.0025312 | 44.21% | 0.00% |
| MELD | mu | [0, 0.28427] | 0 | 0.00% | 71.18% |

### λ 极端值、MinMax 分布与外推

| 数据集 | λ | 原始总范围 | 中位数均值 | Tukey 3IQR 异常比例均值 | 留出超训练范围比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| IEMOCAP | lambda_absolute | [4.5608, 2.1885e+05] | 97.044 | 9.07% | 1.68% |
| IEMOCAP | lambda_signed | [-2.1886e+05, 1.7356e+05] | 19.299 | 10.84% | 1.40% |
| MELD | lambda_absolute | [4.0378, 20655] | 73.902 | 7.37% | 1.32% |
| MELD | lambda_signed | [-9404.3, 20655] | 14.671 | 8.95% | 1.32% |
| 数据集 | λ | 阶段 | 分布极值范围 | 各折中位数范围 |
| --- | --- | --- | ---: | ---: |
| IEMOCAP | lambda_absolute | held_minmax_after_clip | [0, 10] | [0.00044677, 0.16473] |
| IEMOCAP | lambda_absolute | held_minmax_before_clip | [-0.011226, 54.198] | [0.00044677, 0.16473] |
| IEMOCAP | lambda_absolute | training_minmax | [0, 10] | [0.0039108, 0.1754] |
| IEMOCAP | lambda_signed | held_minmax_after_clip | [0, 10] | [3.064, 9.5089] |
| IEMOCAP | lambda_signed | held_minmax_before_clip | [-22.677, 44.123] | [3.064, 9.5089] |
| IEMOCAP | lambda_signed | training_minmax | [0, 10] | [3.0632, 9.5056] |
| MELD | lambda_absolute | held_minmax_after_clip | [0, 10] | [0.003148, 10] |
| MELD | lambda_absolute | held_minmax_before_clip | [-0.0038383, 145.16] | [0.003148, 145.16] |
| MELD | lambda_absolute | training_minmax | [0, 10] | [0.036355, 0.54099] |
| MELD | lambda_signed | held_minmax_after_clip | [0, 10] | [0.23515, 10] |
| MELD | lambda_signed | held_minmax_before_clip | [-2.4607, 95.468] | [0.23515, 95.468] |
| MELD | lambda_signed | training_minmax | [0, 10] | [0.56163, 8.8301] |

超训练范围比例按留出话语数加权，五 Seed 分别 OOF 后汇总，仅描述外推；归一化范围每折都由训练数据独立确定。完整分位数与局部数值敏感度见 CALIDIST_COMPONENTS.csv。

## 研究建议与限制

优先保留达到双损失与 4/5 Seed 门槛、行为维数少且 Fold/Seed 系数方向稳定的方案。若多维组合未优于对应一维或模态模型，应优先保留简化方案，后续在预先冻结的独立 Validation 方案复核。若 λ 比值明显受极端值与裁剪驱动，先研究直接 μ/δ 组成的信息量和物理含义，再决定是否保留比值；本轮不据结果临时改变公式或协议。

本轮只估计冻结 CMERC 在这两个 Validation 小队列上的 Clean 正确性。未训练 CMERC，未生成干扰或重新提取特征，未访问 Test。小样本、模态覆盖选择、训练折重叠以及多方案描述性筛选限制结论外推。所有结论保留 `PENDING_HUMAN_REVIEW`，不宣称统计显著性或性能因果提升。

## 验证与已知缺项

完整活动代码单元测试：794 passed、0 failed、5 skipped；另有 11 个 subtests 通过。归档实验和报告中的源码副本不重复采集。

- 跳过项：Four CUDA-only tests skipped in CPU verification。

- 跳过项：One audio signal module skipped: existing environments lack parselmouth。

已有代码告警：`Existing HypergraphConv.py:97 invalid escape sequence \m`。

CPU 验证未覆盖 CUDA 专属测试；音频信号模块因既有环境缺少 parselmouth 未执行。这些跳过项未记作通过，也不影响本轮只使用签名行为档案的 CPU 校准实验。

最终聚焦回归：66 passed、0 failed。

实验产物核验：300 条模型/Seed 指标、11580 条匿名折参数；不可估计指标 0 条；历史基线重放最大绝对指标差 0.0。输入签名、冻结样本队列、报告与代码哈希的核验记录见 [VERIFICATION.json](VERIFICATION.json)。

## 可追溯产物

[模型汇总](MODEL_ABLATIONS.csv) · [逐 Seed](PER_SEED_METRICS.csv) · [特征关联](FEATURE_ASSOCIATION.csv) · [条件诊断](CONDITION_DIAGNOSTICS.csv) · [系数稳定性](COEFFICIENT_STABILITY.csv) · [CaliDist 组成](CALIDIST_COMPONENTS.csv) · [匿名折参数](FOLD_PARAMETERS.json) · [数据来源](DATA_SOURCE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)
