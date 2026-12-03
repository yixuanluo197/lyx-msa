# M³Net 与 CMERC 的来源及评价口径

## 配置来源

| 配置 | IEMOCAP | MELD |
|---|---:|---:|
| M³Net 论文的 Adam 学习率／batch size | 0.0001／16 | 0.0001／16 |
| M³Net 论文的 $D_h$／$L$／$K$ | 512／3／4 | 512／3／3 |
| M³Net 和 CMERC 发布代码的图输入 $D_g$／说话人数上限 | 512／2 | 1024／9 |
| M³Net 论文的 dropout | 0.5 | 0.4 |
| M³Net 上游 README 的训练轮数 | 80 | 15 |
| CMERC README 的 M³Net 基线／CMERC 轮数 | 80／80 | 40／40 |
| CMERC 发布训练的 CC 系数 | 0.005 | 0.002 |
| CMERC 发布训练的模态／情境 HSCL 系数 | 0.05／0.05 | 0.15／0.15 |
| CMERC 发布训练的首轮课程比例／递增周期 | 0.15／1 轮 | 0.4／1 轮 |

两份公开命令采用 GRU、BN、`hyper/direct` 和 `concat_DHT`，共同用三模态。Adam 的代码默认 L2 权重为 $3\times10^{-5}$。IEMOCAP 采用发布训练脚本的逆频权重 NLL。MELD 发布实现的 `FocalLoss` 使用 $\gamma=2.5$、$\alpha=1$。令 $\ell=\log\operatorname{softmax}(z)$，MELD 计算 $-\operatorname{mean}_{i,c}[(1-\mathbf{1}[y_i=c]\ell_{ic})^{2.5}\ell_{ic}]$，平均覆盖有监督话语的全部类列。这个实现的数值尺度由发表的源码确定。V2 固定话语以及未知监督掩码优先于上游加载和选模习惯。 [M³Net 论文 §4.4](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf#page=6) · [M³Net 发布命令](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md) · [M³Net 损失](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/model.py#L15-L51) · [CMERC 发布命令](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md)

CMERC §4.2 说明调参采用留出验证集，论文报告五个随机运行的结果。代码历史训练入口还会在循环中访问 Test 并依据 Test W-F1 记录结果。本轮的 Train／Validation／Test 均按 V2 Canonical 处理，选模依据 Validation W-F1。纸面 MELD Train 的 1,039 个对话与可核验 V2 清单的 1,038 个有差异，两者都报告 9,989 条 Train 话语。配对复现实验采用 CMERC README 的轮数，固定 3 个 Seed（20261203、20261204、20261205）。Validation W-F1 同分时选最早轮次。 [CMERC §4.1–4.2](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=4) · [CMERC 发布训练入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L734-L790)

## 困难度、原始五路和缺失掩码

论文 Eq. (1) 将每个对话的难度定义为 $(dF_c+dF_m+N_s)/(N_u+N_s)$，其中 $N_u$ 是话语数、$N_s$ 是参与说话人数。Eq. (2–4) 在文本、音频、视觉、同说话人及跨说话人五路上求真实类的正向置信度差。发布的 `cal_diff.py` 累加真实类 **log-softmax** 增益，在单对话批处理里用 `max(speaker_index)+1` 取平滑项。对稀疏说话人索引，这个值可能高于实际人数。V2 课程沿用这一发布尺度和说话人口径，每个 Seed 以新训练的配对 M³Net Validation 最佳权重重算 Train 难度，逐对话存盘。课程按难度由易至难排序，每轮增加同样比例直至使用完整 Train。Validation 和 Test 不参与重新估计或更新难度。 [CMERC §3.4](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=3) · [作者难度生成实现](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/caldiff/cal_diff.py#L229-L289) · [作者平滑项](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/caldiff/cal_diff.py#L351-L361)

原始实现的三种模态移除分别以该对话的时序均值替换对应输入。两种情境移除调用共享权重的独立情境路径，省略同说话人或跨说话人图边。原始情境路径仍有时序编码与其他图路径。适配 V2 后，均值只用该模态本来有效的话语，真实缺失槽继续屏蔽。某模态原本无效的话语在该模态的难度、对比学习和 CEL 中不计贡献，仍能参加其他有效模态与情境路径。五路对照是 CMERC 训练、难度和 CEL 定义所需的同模型内部运算，在报告中与外部干扰实验区分。 [作者移除路径](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L217-L257) · [作者同／跨说话人图实现](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_hyper.py)

论文 Eq. (5–7) 用五路对照产生监督对比类别。论文算法依置信度增加给二值伪标签，发布代码另外对跨过正确／错误边界的预测使用显式分支，并将两次都分类错误的行留在默认类。Eq. (8–9) 用五路正向增益和 HSCL 与分类损失联合训练。发布代码在每轮开始时将主网络复制到五路使用的三个辅助评估模型，辅助输出不回传。每个小批的 HSCL 使用主网络隐藏向量、余弦相似度、0.07 温度和当前批次的逆频伪类别权重。发布训练代码的 CC 直接对当前批次正向 log-softmax 增益求和。V2 使用新 M³Net best checkpoint 生成配对难度。CMERC 主网络沿用作者第三步命令的随机初始化，按新难度训练。 [论文 §3.5–3.7](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=4) · [发布训练实现](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L165-L356) · [发布 HSCL 实现](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/clloss.py#L163-L361)

## 指标口径

- 分类指标为 Accuracy、按真实类支持数加权的 F1、Macro-F1 和分类别 Precision、Recall、F1。未出现或未预测的类别对应未定义的比率按 0，类别顺序固定。仅用监督掩码为真的行计算。
- `cel` 采用论文 Eq. (10) 的概率口径。用真实类 $y_i$ 对 $\max[0,p_i^{(v)}(y_i)-p_i^{(\mathrm{full})}(y_i)]$ 在五路及有效监督话语上求和。`cel_reference_logp` 同时保留作者实现用 log-softmax 差得到的尺度。两列均给出五路分量，无跨 Split 样本数归一化。两列数值单位不同。 [论文 §3.4 与 §4.2](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5) · [发布难度实现](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/caldiff/cal_diff.py#L270-L288)
- 多分类概率评价使用未温标的完整 softmax。NLL 是真实类负自然对数的样本均值。多分类 Brier 是每条话语各类概率与 one-hot 真值的平方误差和，再按话语平均。NLL 和 Brier 保留原尺度。
- 置信校准使用顶类概率 $c_i=\max_j p_{ij}$ 对预测正确指标 $z_i$。ECE、MCE、RMSCE 以 15 个等宽区间为本轮固定评价协议。区间右闭，空区间不计。ECE 是按区间频率加权的绝对置信差，MCE 取最大区间差，RMSCE 是平方区间差的加权均方根。逐话语的正确性 RMSE 另算为 $\sqrt{\operatorname{mean}_i[(c_i-z_i)^2]}$。正确性 Brier 是该平方误差的均值。
- AUROC 与 AUPRC 以 $z_i=1$ 为正例、$c_i$ 为排序分数。AUPRC 使用 average precision 汇总。缺少正或负例时，两个排序指标登记为空。分类率、分箱校准误差、正确性 RMSE 和排序指标按百分数输出。 [CMERC 指标清单](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf#page=5) · [实现](metrics.py)
