# IEMOCAP 发布批次、Padding 与遍历复现

Canonical 清单中的 `trainIds`、`validIds`、`testIds` 与 RoBERTa 发布槽位的三个有序列表逐项相同。保留 108／12／31 成员。运行时 Train 按 raw `trainVid` 过滤 Canonical Train，Validation 直接用 `validIds`，Test 按 raw `testVid`。原始 IEMOCAP loader 按 raw `trainVid` 和 `testVid` 构造数据集，逐对话保留缓存的原始话语顺序。此轮两套前向分支和两套监督分支共用这些索引。 [发布数据集代码](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L8-L50) · [对齐收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

| 角色 | 对话遍历与 Canonical 清单位置不同 | 与 V2 时间排序不同的对话 | 改变位置的话语 | 原缓存顺序时间负向跳步 |
| --- | ---: | ---: | ---: | ---: |
| Train | 106／108 | 46 | 176 | 84 |
| Validation | 0／12 | 5 | 28 | 13 |
| Test | 30／31 | 6 | 14 | 7 |

话语 ID 及说话人对齐不变。时间负向跳步按原始转录起始时间比较，复现前向仍保留原始缓存序列。图中的序号按这个句序连续编号。 [三模态审计](OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md)

## 发布批次与课程

官方命令每批最多 16 个对话。IEMOCAP 的 Train 和 Test DataLoader 未设置 `shuffle`，Train 也未安装函数内部构造的 train sampler。发布入口给 `valid=0.0`。本轮训练只用 108 个冻结 Train 对话，单独用 12 个 `validIds` 选模。每个角色以连续对话划批，填充到该批最长对话。所有正式条件每轮保持相同的基本遍历，模型按发布图入口在训练和验证前重设该 Seed。 [官方 M³Net DataLoader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train.py#L65-L89) · [官方 CMERC DataLoader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L84-L108) · [本轮训练入口](train.py)

| 角色 | 每批对话 | 实际话语数 | 右填充槽 |
| --- | --- | --- | --- |
| Train 完整课程 | 16／16／16／16／16／16／12 | 755／750／786／871／761／644／596 | 509／306／398／633／567／508／328 |
| Validation | 12 | 647 | 673 |
| Test | 16／15 | 861／762 | 595／483 |

完整 Train 每轮 3,249 个填充槽，模型读取 5,163 个真实话语。CMERC 前六轮由同组同 Seed M³Net 的新难度挑选 16、32、48、64、81、97 个对话，挑选后恢复 Train 原顺序，第七轮起 108 个对话。不同组学出的难度不同，因而早期课程批次可以不同。批次按实际话语总数复核图槽位上限。 [官方课程 loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L22-L36) · [正式日志校验](report.py)

## 前向张量与监督

发布 M³Net 将四层 `[T,B,1024]` 分别转成 `[B×T,1024]` 做四组 `BatchNorm1d`，含右填充，再平均、投影和普通双向 GRU。平均前保留四份归一化。原始头部只在送入图前用真实长度裁去 Padding。由于反向 GRU 先经过尾部，实际话语表示可以受 Padding 影响。此前 V2 M³Net 在 BN 前只取有效行，使用 packed GRU，当前 Mask-aware 对照保留这个行为。V2 CMERC 在所有真实文本有效时本来就使用发布版填充路径。两种 CMERC 前向仍区分视觉无效节点及移除均值分母。 [官方模型归一化与 GRU](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model.py#L720-L800) · [V2 M³Net](../downstream_v2/m3net_adapter.py) · [V2 CMERC](../downstream_v2/cmerc_adapter.py) · [兼容前向与数值验证](OFFICIAL_M3NET_FORWARD_RECONSTRUCTION.md)

官方前向保留缓存视觉全零输入并照常投影及传图。Mask-aware 只对无效视觉屏蔽观察边、聚合和融合，对话中的文本、音频和话语位置仍保留。`qmask` 是实际说话人 one-hot，`umask` 标识真实话语，监督标签有效位另存。两条前向都以相同 646 条已知 Validation 标签比较选模。 [三模态与缺失审计](OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md)

## 冻结权重的 Validation Padding 检查

使用 Seed `20261203` 已确定的四个 `cache` 条件最佳权重，冻结参数和 BN 推理统计。对同一批 12 个对话，只在右端追加 16 个全零时间步，将 `[B,T]` 从 `[12,110]` 扩成 `[12,126]`。647 条真实话语、原有顺序、图位置、视觉和监督掩码逐位保留，仍在同一 646 条已知话语评分。没有训练、重选 checkpoint 或访问 Test。 [实测代码](padding_probe.py) · [验证收据](PADDING_DIAGNOSTIC.json)

| 模型 | 前向 | 最大绝对 logit 变化 | 已知话语预测变化 | Validation W-F1 前 → 后 |
| --- | --- | ---: | ---: | ---: |
| M³Net | 官方兼容 | 0.223233 | 1／646 | 68.908 → 68.741 |
| M³Net | Mask-aware | 0.000000 | 0／646 | 68.405 → 68.405 |
| CMERC | 官方兼容 | 0.429791 | 4／646 | 72.761 → 72.727 |
| CMERC | Mask-aware | 0.536645 | 0／646 | 71.638 → 71.638 |

在未追加 Padding 的原始 Validation 批上，四层文本的通道均值平均绝对差为 0.186525／0.198634／0.154589／0.118550，通道总体方差平均绝对差为 0.345484／0.245756／0.232061／0.221163。比较两侧分别以全部 `B×T` 行和仅真实话语行计算。公式是在原始特征上的统计诊断，权重和 BN 状态没有更新。冻结推理中，M³Net 的 packed 路径对追加全零位不变。CMERC 因真实文本完整，两套变体都保留普通双向 GRU，追加 Padding 可以改变 logits。分类波动属于这批、这一个 Seed 和固定模型，不能从中推算历史训练期间的整体影响。

## 复核入口

正式工件按 `biggpu` 的 `~/lyx_official_iemocap_20261203` 分组保存，实验解释器为 Python 3.10.13、PyTorch 1.13.1+cu117、PyG 2.4.0，与 CMERC README 主依赖一致。当前环境的 `torch-sparse` 扩展因缺少 `libcusparse.so.11` 未启用，图前向采用通过发布实现等价核验的张量聚合。在隔离代码目录先运行 `pilot_m3net`、`pilot_difficulty`、`pilot_cmerc`，核验首个 Seed 后运行 `m3net`、`difficulty`、`cmerc`、`pretest`。统一锁定全部 40 个选择与共同 Validation 预测后，评分入口才读取 Test 标注。 [调度入口](schedule.py) · [唯一 Test 入口](evaluate.py) · [官方环境](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#requirements)
