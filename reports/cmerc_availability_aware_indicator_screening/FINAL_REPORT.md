# CMERC 部分模态可用指标复算与正式筛选准入审计

状态：**BLOCKED_PENDING_HUMAN_REVIEW**；`PENDING_HUMAN_REVIEW`。视觉固定为 **V0**。

已完成既有签名 Validation 预测的描述性指标复算、逐话语可用性清单和 E0/E1 独立评价。正式监督拟合、单指标筛选、组合选择及系数稳定性实验均未运行。

## 停止正式监督实验的原因

实际审核档案中通过双人标签保持性审核的版本为 **0**。原正式协议也声明 `e2_training_allowed=false`。这项限制同样适用于用行为预测 Clean 正确性；旧报告的临时拟合不能作为本轮正式准入。

Text 已有的是 ADJ 干扰预测和另一分支的 POS 覆盖率统计，后者没有生成新 POS 干扰。Audio 复用现有签名版本。MELD 视觉阈值扩展的新增 55 条是未审核技术探针；用户指定 V0，本轮不使用 V2/V3 重建特征或它们的覆盖率。不存在可直接声称三路扩展全部完成并已正式审核的来源。

## 定义与冻结聚合

对固定条件的 K 个物理版本，p 是 Clean 回放分布，q 是该版本分布，c 是原始 Clean Top-1：

- JS = mean JS(p,q)，使用完整概率分布和自然对数。
- D_pred = 原始 C0 − mean q[c]；未翻转也可非零。
- μ = mean[1(argmax q ≠ argmax p) · max(q)]，严格保留原翻转加权定义。
- δ_signed = 原始 C0 − mean max(q)；δ_absolute = abs(δ_signed)。

先在同条件内平均不同物理版本，再等权平均该模态实际存在的主条件摘要。主条件：Text mild；Audio pitch_p1、pitch_m1、timbre_mild；Visual occlusion_20、blur_sigma2。辅助强度在 CSV 独立保留，不混入主条件。模态级 absolute 在有符号 δ 模态聚合之后取绝对值，不改成对每个版本绝对值求平均。条件级统计也单独报告，便于发现相互抵消。

原始 C0 直接来自冻结 CMERC Validation 导出，监督目标 r0=1(Clean Top-1==原标签)。E1 在行为构建完成后单独打开，只做已有 OOF 指标对照。没有把 E1 输入行为矩阵或用于筛选。

## 实际样本覆盖

下表是**冻结主条件的技术可用并集**，不是正式人审覆盖；不同 Audio 强度的全集并集不能替代它。

| 数据集 | Canonical | Text | Audio | V0 Visual | 至少一路 | 全部无效 | 三路共同 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 647 | 240 | 593 | 600 | 640 | 7 | 214 |
| MELD | 1109 | 329 | 1048 | 421 | 1064 | 45 | 152 |

逐话语 Manifest 和 NaN+显式 mask 的数值矩阵仅存本地；公开文件只含聚合统计和来源哈希。五个 Seed 的技术可用键及模式一致。正式 reviewed mask 全 false，因此目前所有 Canonical 话语均应直接返回原始 C0；未把这种回退冒充训练后的 E2 成绩。

IEMOCAP Canonical 有 647 条，其中 1 条原标签未知；完整可评价集合为 646 条，该话语保留在可用性 Manifest，不能虚构正确性标签。MELD 为 1109 条完整可评价话语。

## 完整 Validation 既有基线

以下均值 ± Seed 样本标准差只描述已有 E0/E1，不构成 E2 筛选；AUPRC 的正类是 Clean 预测正确。

| 数据集 | 基线 | n/Seed | Brier | NLL | ECE15 | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP | E0 | 646 | 0.209340 ± 0.016097 | 0.619545 ± 0.050121 | 0.091702 ± 0.037539 | 0.670687 ± 0.019209 | 0.819275 ± 0.021740 |
| IEMOCAP | E1_existing_OOF | 646 | 0.205804 ± 0.010270 | 0.599225 ± 0.023433 | 0.031033 ± 0.010224 | 0.639458 ± 0.028114 | 0.777269 ± 0.040283 |
| MELD | E0 | 1109 | 0.227445 ± 0.010303 | 0.646970 ± 0.021523 | 0.151764 ± 0.018817 | 0.688154 ± 0.016750 | 0.785668 ± 0.011857 |
| MELD | E1_existing_OOF | 1109 | 0.205724 ± 0.004210 | 0.599537 ± 0.009264 | 0.042205 ± 0.013973 | 0.684151 ± 0.017059 | 0.781354 ± 0.011694 |

各技术有效子集上的 E0/E1 配对基线和每个 Seed 见 PER_SEED_METRICS.csv。Bias-only 和所有 E2 的值留空并显式记录 BLOCKED，空白不表示零误差。

## 共享 E2 协议与后续筛选边界

P=sigmoid(logit(C0)+b+Σ m_j w_j z_j)。缺失原始指标是 NaN+mask；标准化仅拟合训练折有效观测。训练折完全无观测的特征不能借用留出折统计量。路由以当前方案选中指标的实际有效性判定；Bias-only 以任一路正式有效为路由依据；全部无效精确回退 C0。可用性 mask 只控制路由，不作为额外输入，不训练 Availability-only 或各组合单独校准器。

五个 Seed 20261203–20261207。外层 Leave-One-Dialogue-Out；内层 3-Fold Dialogue。原 L2 候选 IEMOCAP 0.03/0.1/0.3，MELD 0.003/0.01/0.03；Binary Brier+0.5×L2×||w||²，截距不惩罚。所有方案共享完整 Canonical Dialogue 分组。缺正确性类别应标记不可估计，不改变协议。本轮未拟合，故没有折参数或可报告的系数稳定性。

正式准入后应先筛单指标，再在训练折内进行数据依赖的组合筛选，避免把同一外层留出标签用于选择 Full。现有五 Seed 共享 Dialogue，只作描述性重复，不当作独立统计样本。Brier/NLL 均值同时下降且各至少4/5 Seed 改善的标准，须在相同方案有效子集上与同路由 Bias-only 配对核验；全 Validation 也须报告。

## 科研判断

目前**无法判定**哪些指标具有独立增量信息、哪个模态贡献稳定，或统一 E2 是否值得保留。D 在 μ=0 时仍有非零观测，证明定义和信息内容不同，但不是控制 C0 后预测收益的证据。δ 的负值与近零比例已记录，signed/absolute 不可互换。本轮不根据未审核描述性行为选择特征。

**不具备进入 Test 的条件。** 下一步先补齐逐版本的来源绑定和标签保持性审核，再依冻结协议执行共享 E2 和 Bias-only 对照。视觉继续锁定 V0；升级视觉需作为独立数据版本另行验证。

## 验证与交付

{
  "source_signature_checks": "PASS",
  "cross_seed_condition_roster": "PASS",
  "formal_gate": "CLOSED",
  "unit_tests": {
    "tests": 55,
    "failures": 0,
    "errors": 0,
    "skipped": 0
  },
  "unit_tests_junit_sha256": "d07ed6722e04d7b97f0b32e08a6807f729f5e5be9664bb9a093f8af735bfbd35",
  "unit_tests_log_sha256": "622f4d80b5c11c5fb18232e52fedea6c259f45285746268505bbe84d3c639b25",
  "real_data_readback": {
    "all_checks_passed": true,
    "independent_physical_pairs_recomputed": 78115,
    "independent_fixed_condition_records": 77090,
    "max_absolute_formula_error": 7.999243628598052e-16,
    "utterance_availability_rows": 8780,
    "private_masked_archives_checked": 10,
    "formal_true_observations": 0,
    "test_data_opened": false,
    "new_model_runs": 0
  },
  "real_data_readback_sha256": "411b62e1933dc9cb67952332bf1fa095a1509d4803a5238729aaf4a28c6ff02c",
  "python310_syntax": "PASS",
  "independent_review": "PASS; zero-formal-fit scope and V0/E1/definitions checked"
}

已生成全部约定 CSV。FEATURE_ABLATIONS、MODEL_COMPARISON、PER_SEED_METRICS 和COEFFICIENT_STABILITY 对未运行项保留显式状态。源媒体、文本、逐样本标签、Softmax、特征和权重不公开。本轮没有模型训练/前向、新干扰、特征提取或 Test 数据访问。
