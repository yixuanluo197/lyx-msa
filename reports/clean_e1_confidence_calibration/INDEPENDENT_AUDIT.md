# Clean-E1 指标复算与数据来源审计

**PASS。** 20 个参数文件记录均来自题定的 Clean Validation。五 Seed、两模型、两数据集的 Test E0/E1 评价均已完成。复用了已归档的冻结预测，新增下游前向评价次数、基础模型训练次数和原始特征提取次数均为 0。

## 来源与评价队列

| 数据集 | 签名模型组 | Validation Dialogue / 已知话语 | Test Dialogue / 已知话语 |
| --- | --- | ---: | ---: |
| IEMOCAP | 82cc74a D 全重建 | 12 / 646 | 31 / 1,622 |
| MELD | d38b868 MinMax B，Test 归档 d0c3c40 | 114 / 1,109 | 280 / 2,610 |

- 以任务 A/B 的 `f5c182d` 为基线，核对 20 个冻结权重、Validation Weighted-F1 选模收据、生效配置、特征发布记录和逐话语预测哈希。对 CMERC 核对了同 Seed M³Net 教师、原始 Train Difficulty 和对应训练特征的 SHA-256。Test-selected 诊断权重未作为任何输入。 [任务 A 来源凭据](../baseline_metrics_tables/SOURCE_HASHES.json) · [分组完整来源哈希](INDEPENDENT_AUDIT.json)
- 用 Dialogue ID、Utterance ID、原始话语索引核对全部预测行的唯一性及顺序，以各角色的冻结标签掩码筛出评价队列。IEMOCAP Validation 和 Test 各有一条未知标签话语，两种状态对这两条话语使用相同的排除口径。MELD 的两个角色全部话语均有已知标签。
- 参数于 2026-12-05 12:51:58 UTC 封存。Test 评价于 12:52:08 UTC 开始。封存前对 Test 只读取锁定收据、文件哈希及无标签特征分片的身份索引。完整 Test 概率和标签在哈希锁检查后才解码。 [冻结系数](../../confidence_calibration/clean_e1/E1_PARAMETERS.json) · [锁定时间与 SHA-256](INDEPENDENT_AUDIT.json)

## 独立复算结果

| 核验项目 | 结果 |
| --- | --- |
| Top-1、最大置信度、正确性和固定 E1 映射 | 20 组全部一致 |
| Validation 全集拟合与独立 Newton 解的最大每话语 L2 目标差 | 1.46 × 10⁻¹² |
| OOF 对话隔离与独立 L2 最优值 | 1,260/1,260 折通过，最大每话语目标差 4.86 × 10⁻¹² |
| Test 40 个 E0/E1 状态及 OOF 的指标最大复算差 | 2.22 × 10⁻¹⁶（比例量纲） |
| 逐 Seed E0 15-bin ECE 与任务 A 最大差 | 5.01 × 10⁻¹³ 个百分点 |
| Emotion Accuracy、Weighted-F1、Macro-F1 | E0 和 E1 完全一致，并与任务 A 对齐 |

独立校验以布尔条件枚举各 bin、用标量求和计算校准误差与二分类损失、按并列分数分组计算 AUROC 和 Average Precision、从混淆矩阵计算分类指标。冻结 Logistic 结果由 sklearn 1.3.2 的 L-BFGS 生成。独立 Newton 解只用于核对在 Validation 范围内的 L2 目标，参数文件仍采用原 L-BFGS 结果。逐话语概率、目标标签以及 OOF 逐折系数保留在忽略的本地目录。 [独立复算代码](../../confidence_calibration/clean_e1/audit_metrics.py) · [结果哈希](SHA256_MANIFEST.json)
