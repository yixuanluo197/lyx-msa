# E2 正确性估计与 Validation 协议

**目标 B 是估计当前 Corrupted Top-1 预测正确的概率。** 每个有效物理编辑产生一个估计对象。对同一话语、模型和 Seed，用冻结输出取得 Clean 概率向量 $p_0$、干扰后概率向量 $p_j$、原预测类 $\hat y_0$ 和干扰后预测类 $\hat y_j$。监督标签为 $r_j=\mathbf{1}[\hat y_j=y]$，其中情绪标签 $y$ 经过该编辑的标签保持审核。联合条件以完成全部预定编辑后的同一目标话语为估计对象。当前仅设计协议，所有待审编辑保留 `PENDING_HUMAN_REVIEW`。 [跨模态分析](../cross_modal_pilot_consolidation/FINAL_REPORT.md) · [两类研究目标](../cross_modal_pilot_consolidation/E2_DESIGN_RECOMMENDATION.md)

## 输入与比较候选

- $c_j=\max p_j$ 为干扰后 Top-1 的原始置信度。完整向量按冻结的类别顺序对齐，平局处理沿用冻结推理器。
- $JS(p_0,p_j)=\tfrac12 KL(p_0\Vert m)+\tfrac12 KL(p_j\Vert m)$，其中 $m=(p_0+p_j)/2$。使用自然对数，零概率项按极限为零。复算时处理 Softmax 的舍入偏差，沿用已核验的完整向量。
- $D=p_0[\hat y_0]-p_j[\hat y_0]$ 始终追踪原预测类。$D>0$ 表示其概率下降，$D<0$ 表示其概率增加。保留方向和原始数值。 [指标依据](../cross_modal_pilot_consolidation/BEHAVIOR_INDICATOR_ANALYSIS.md)

| 候选 | 输入 | 正确概率输出 |
| --- | --- | --- |
| Raw Corrupted Confidence | $c_j$ | 原始 $c_j$ |
| Confidence-only Logistic | $c_j$ | Logistic |
| Confidence + JS | $c_j,JS$ | Logistic |
| Confidence + Original-class Probability Drop | $c_j,D$ | Logistic |
| Confidence + JS + Original-class Probability Drop | $c_j,JS,D$ | Logistic |

四个 Logistic 候选使用二元 L2 Logistic，含截距，无类别再加权。沿用 Clean-E1 的 L-BFGS、最多 2,000 次迭代及 1e−10 收敛容差。连续特征按训练折样本权重估计均值和标准差，零方差列用单位尺度，评估折直接沿用训练折变换。主协议按同一话语在同一固定条件下的合格版本数 $K$ 赋权 $1/K$，使每条话语总权重为一。拟合权重在各训练折统一缩放至平均一，避免版本数改变正则化强度。所有候选先锁定同一完整案例集合，四个拟合方法共用训练和评价行，Raw Corrupted Confidence 共用评价行。一次编辑产生一个目标，保留情绪 Top-1，重新估计该预测的可靠性。

## Dialogue 分组与选型

1. 按 Dataset × Dialogue ID 建立固定外层五折。对每个 Dialogue 计算 UTF-8 字符串 <code>lyx-formal-e2-v1|outer|Dataset|Dialogue ID</code> 的 SHA-256。按哈希排序并对折号 0–4 轮转分配，先生成 Dataset 级映射，再供所有模型、Seed、实验条件和队列复用。所有 Clean、编辑版本、上下文相关行和 Seed 记录均跟随原 Dialogue 进入同一折。相同 Dialogue 标识在不同数据集分别管理。
2. 每个 Dataset × Model × Seed 在当前注册条件和队列上独立拟合。联合条件使用与对应单模态共同队列相同的外折和样本键。各候选均以原始置信度为起点。若要比较横跨不同队列的结果，先锁定可共同评价的键集合，再为该队列按同一规则拟合及评价。
3. 选型与变换估计均在外层训练 Dialogue 内进行。内层三折将 SHA-256 字符串中的 <code>outer</code> 改为 <code>inner|外折号</code>，仅对外层训练 Dialogue 排序和轮转。各内折由训练子集分别估计尺度。L2 正则强度使用固定候选 $C\in\{0.1,1,10\}$，以同一批内折持出行的加权二元对数损失选择，分数相同取较小 $C$。如进行行为特征组合选择，也只能用内层持出结果，并保留五个预登记候选的外层对照。随后用整个外层训练折重拟合该候选，再对外折生成一次 OOF 预测。
4. 外层训练折缺少任一正确性类别时，各 Logistic 候选在该折共同记为不可估计并记录样本覆盖。若外层有两类，内层因 Dialogue 或某类样本不足无法完成公平比较，可对所有 Logistic 候选统一使用预登记 $C=1$，标记该折为固定正则。不同方法的正式比较使用共同可估计行。分组、缺失、权重和参数选择记录到折级审计。
5. 外折仅用于报告持出表现。分折规则与评估协议在正式运行前固定。Test 继续封存，禁止用于生成取舍、缩放、调参或审核策略。

## 校准及行为报告

主指标为正确性概率的**加权二元 Brier** $\mathbb{E}_w[(q-r)^2]$ 和**加权二元 NLL** $\mathbb{E}_w[-r\log(q)-(1-r)\log(1-q)]$。NLL 在对数运算前按冻结 Clean-E1 口径裁剪至 $[10^{-15},1-10^{-15}]$，其他指标保留概率值。辅助报告 15 个等宽区间的 ECE、可靠性图、AUROC/AUPRC 和风险–覆盖曲线。ECE 区间右闭，首箱包含 0。AUROC/AUPRC 的事件是 Corrupted Top-1 正确，分数取该候选概率。对应集合缺少两类时报告不可估计。风险–覆盖曲线按正确概率从高到低接受样本，相同分数同时纳入。冻结分类指标单列。 [Clean-E1 度量口径](../../confidence_calibration/clean_e1/protocol.json)

先合并每 Seed 共用的外折 OOF 样本再计算指标，同时报告各折有效 Dialogue 和话语数。加报对 Confidence-only Logistic 的同样本差值、五 Seed 均值与样本标准差。相同话语和 Dialogue 在不同 Seed 之间共享，若给置信区间，以 Dialogue 为重采样簇，并在抽到的 Dialogue 内保留各版本、候选及全部 Seed 的配对关系。

- **冻结 E1** 独立报告 Clean E1 $f_{E1}(c_0)$ 和 E1-Corrupted $f_{E1}(c_j)$。前者按 $r_0=\mathbf{1}[\hat y_0=y]$ 评价，后者按 $r_j$ 评价，两路结果分表。使用该 Dataset、Model、Seed 的同一签名参数。E1 两路输出均排除于 E2 输入。Clean E1 曾在完整 Clean Validation 拟合，其在当前 Validation 的结果是历史基线及迁移诊断。目标 B 的增量比较以同外折的 Confidence-only Logistic 为准。 [冻结 E1 参数](../../confidence_calibration/clean_e1/E1_PARAMETERS.json)
- **Flip Rate** 按话语等权汇总预测类变化。**CaliDist 对照**保留 $\mu=K^{-1}\sum_j \mathbf1[\hat y_j\ne\hat y_0]c_j$、$\delta=|c_0-K^{-1}\sum_j c_j|$，先用同个固定条件的独立合格版本在话语内聚合，再按实际 $K$ 分层。$K=1$ 的单次统计作为描述性结果。CaliDist 式 Clean 预测可靠性使用原预测正确性作为单独目标，Flip Rate、μ、δ 不加入目标 B 的共同输入。 [现有 CaliDist 对照](../cross_modal_pilot_consolidation/BEHAVIOR_INDICATOR_ANALYSIS.md)
- **Entropy 与 Margin** 作辅助诊断。报告 Corrupted 减 Clean 的熵和 Top-1 与次高类别概率差变化，分开观察未翻转但完整分布变化、以及翻转后置信度上升的案例。

监督拟合前需通过输入与推理 QC，核对身份、标签与冻结资产，并让该物理编辑通过双人标签保持审核。联合编辑须以实际组合重新审核。未审核或未通过的编辑可以保留技术记录，其参考标签不进入正式监督训练、校准评估或标记为标签已保持的队列。
