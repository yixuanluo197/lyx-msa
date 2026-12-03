# IEMOCAP 官方三模态特征审计

**三条特征链已从 CMERC 官方发布包恢复。** 本轮直接使用缓存，不重新训练或调用任何提取器。全部 7,433 条话语通过身份字段对齐。派生 NPZ 保留原始 dtype，回读数值按位一致。运行时按官方 loader 转为 float32，所有已发布数值均可精确表示。 [官方下载说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

| 官方档案 | SHA-256 | 字节数 |
|---|---|---:|
| `iemocap_features_roberta.pkl` | `4bd60c581a5b7c70e217e18439f741b191605fbd6f2cf4dc1a6dcb7fcaa18f06` | 124,438,886 |
| `IEMOCAP_features.pkl` | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` | 72,216,498 |

| 模态 | 官方槽位，零基 | 每话语形状 | 档案 dtype | 处理 |
|---|---|---:|---|---|
| 四层文本 | RoBERTa 2、3、4、5 | 4 × 1,024 | float32 | 保留四层发布顺序，归一化与平均留在模型内 |
| 音频 | IEMOCAP 4 | 1,582 | float32 | 保留列顺序和绝对数值 |
| DenseFace 视觉 | IEMOCAP 5 | 342 | float64 | 档案回读按位核验，运行时和官方一样用 FloatTensor |

官方 loader 读取上表槽位，将整个对话的每个模态编码为 float32。它以原缓存 `videoIDs` 和 `videoSpeakers` 定义每行身份，填充阶段不读模型外的视觉有效位。 [官方 IEMOCAPDataset](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L56) · [上轮 DenseFace 审计](../iemocap_denseface_reproduction/OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md)

## 角色与身份对齐

RoBERTa 槽位 7、9、8 中的 Train、Validation、Test ID 列表分别逐项等于冻结 Canonical，含全部 12 个 `validIds` 的原列表顺序。角色之间无交集，覆盖原缓存全部 151 个 Dialogue。原始档案的 120 个训练池 Dialogue 正好为 Canonical Train 与 Validation 的并集。实际迭代时，Train 用原始 `trainVid` 逐项过滤到固定 108 个 ID，Validation 用 `validIds`，Test 用原始 `testVid` 的 31 项顺序。固定成员与遍历顺序同时记录于收据。 [Canonical 清单](../canonical_split/canonical_split_manifest.json) · [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

先用 `(dialogue_id, utterance_id)` 将原档案身份连接至已签名的转录索引，再核对每条源序号、说话人、真实时间及转录文件 SHA-256。RoBERTa 档案没有独立 Utterance ID。它和原档案的说话人及句子序列逐位置相等，Train／Validation 的缓存标签序列也吻合，因此沿用官方 loader 由原始 ID 字典提供该序列身份的契约。部分对话含同一说话人重复的相同句子，不能仅用句子内容反推它们的身份。 [恢复代码](data.py)

| 角色 | 对话／话语 | 原始顺序与 V2 时间排序不同的话语位置 | 视觉全零行 | 文本／音频全零行 |
|---|---:|---:|---:|---:|
| Train | 108／5,163 | 176 | 19 | 0／0 |
| Validation | 12／647 | 28 | 2 | 0／0 |
| Test | 31／1,623 | 14 | 58 | 0／0 |

三角色的官方视觉全零行均为有限的原始 342 维全零向量。缓存没有更具体的缺失原因。官方兼容臂保留这些位置的 zero-as-observed 行为。Mask-aware 臂的输入仍使用同一零向量和同一话语位置，并从视觉投影、视觉图传播和融合中排除缺失位置。两臂共享文本、音频、Dialogue 顺序、说话人、目标 ID 与实际 Utterance 槽位。 [官方加载路径](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L38-L51)

## 标签与保护

Train／Validation 的缓存标签与原档案和 RoBERTa 槽位逐话语一致。5,758 条六类已知标签与 LYX 原始监督一致。其余 Train 51 条及 Validation 1 条原始 `xxx` 在发布缓存中均为类 0（`hap`）。两个训练口径共享相同身份字段，分别采用缓存类 0 或屏蔽监督。报告可用全部 647 个缓存标签复核发布口径，并用共用的 646 个已知标签提供可比评分。Test NPZ 仅包含输入字段，准备接口返回全关闭的监督掩码。发布 pickle 是包含多个角色与字段的整体封装，恢复期间只索引 Train／Validation 标签。Test 目标读取通过独立最终锁回调。 [前序原始标注核验](../audits/iemocap_paper_performance_gap_20261203/IEMOCAP_PAPER_PERFORMANCE_GAP.md#划分标签和时序) · [加载与 Test 接口](data.py)

在仓库根目录可用下列入口恢复到新的运行目录。目标目录必须不存在。已归档回执与独立运行的三个 NPZ 及摘要可用于逐字节核验。 [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

~~~bash
python -B -m official_iemocap_reproduction.data \
  --feature-dir data \
  --output /path/to/new_run/aligned
~~~
