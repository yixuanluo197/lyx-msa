# MELD 缺失模态适配修复

LYX V2 的改动独立保存在 `downstream_v2/`。未经适配的 [M³Net `model.py`](../model.py) 和 [CMERC `model_cm.py`](../model_cm.py) 仍保留用于对照。

| 位置 | 适配内容及依据 |
| --- | --- |
| [数据加载与批处理](data.py) | 从已签名分片恢复 `valid` 和 `missing_reason`。比对 NumPy `MaskedArray` 的逐元素广播掩码后显式填零，再将模态有效性独立保存为布尔 Tensor。`qmask` 表示说话人，`umask` 表示真实话语，`label_mask` 表示可监督目标。各类掩码独立，元数据保留原始话语 ID、索引、时间及缺失原因。 |
| [M³Net 适配](m3net_adapter.py) | 投影只作用于观察到的输入。文本按有效项进行 BN 和时序编码，恢复到原话语位置。低、高频分支沿用原始可训练参数和分类头。 |
| [CMERC 适配](cmerc_adapter.py) | 对音频及视觉在仿射前屏蔽无效输入，仿射后抑制 bias 生成的无效行。真实文本完备时沿用发布实现的文本 BN 和 BiGRU padding 语义。原方法的均值替换视图只对已观察值计算均值并应用。按模态对比时排除对应未观察位置，依赖类别的项单独排除未知目标。 |
| [共用超图与高频图](cmerc_graph.py) | 过滤缺失节点参与的超图成员关系和高频边，度数只基于有效关系。在线性、图层输出及融合阶段维持零占位。仍采用原低频超图、高频成对门、按模态拼接与同一分类头。 |

MELD 全部 Canonical 话语照常进入对话。缺失时剩余可用模态继续参与计算，及格与否由 `valid` 决定，即便一条有效向量自身恰为零。模型适配没有增加可训练门控模块。正式报告将模型标为使用 LYX V2 掩码适配的 M³Net 和原方法 CMERC。[缺失视觉逐层审计](MELD_MISSING_MODALITY_CODE_AUDIT.md) · [适配融合验证](MELD_FUSION_BEHAVIOR_TEST.md)
