# LYX 三模态重建方案

本次目标是生成可用于后续新 M³Net 与 CMERC 的固定特征。官方 pickle 用于确认身份、次序、维度和数值参照。重建后的模型、选择器与特征各有独立记录。 [Canonical Split](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [来源证据](../audits/cmerc_feature_extractor_20261129/FEATURE_EXTRACTOR_SOURCE_AUDIT.md) · [原始资产恢复结论](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)

CMERC 论文第 3.2 节描述 RoBERTa 最后四层归一化平均、OpenSMILE 和预训练 DenseNet。M³Net 论文第 4.2 节区分 MELD 的 DenseNet 和 IEMOCAP 的 3D-CNN。这里的 342 维验收以 CMERC 实际发布缓存和模型输入接口为参照，两库采用共同的 FER+ 替代编码器。四路文本在输入存储中独立保留，下游仍可用原模型逻辑归一化和聚合。 [CMERC 论文](https://doi.org/10.1145/3664647.3681515) · [M³Net 论文](https://openaccess.thecvf.com/content/CVPR2023/html/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.html) · [CMERC 官方数据加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py)

| 数据集 / 流 | 生产方案 | 输出 |
| --- | --- | --- |
| IEMOCAP、MELD 文本 | Meta 官方 Fairseq RoBERTa-Large 作初始化，使用 COSMIC 字典和 BPE。各库在 Canonical Train 独立拟合，Validation 选模，冻结后逐句取 BOS | 四路 1024 维，按 24、23、22、21 层排列 |
| IEMOCAP 音频 | audEERING OpenSMILE IS10。静态和小样本对照 standard / compatibility，固定实际生产的版本、递归配置、字段头和输入 WAV 规则 | 1582 维 |
| MELD 音频 | OpenSMILE ComParE 6373，Train 拟合新的选择器及标准化，再训练新的上下文 BiGRU，按 Validation 选模并冻结 | 1611 维为新 BiGRU 输入，300 维为话语特征 |
| IEMOCAP、MELD 视觉 | 以 FER+ 八类任务训练的公开模型作优先替代，使用 logits 前嵌入并固定 342 维映射。独立锁定逐帧检测、跟踪、说话人匹配、缺失与聚合 | 两库同接口 342 维 |

现有 MELD BiGRU 的权重能复跑经原始选择器转换后的缓存。新选择器对应另一坐标系，训练和推理统一使用新的 BiGRU。视觉任务的原 DenseNet-BC 100/12 权重仍未恢复，选用的公开 FER+ 模型和维度映射在视觉实现文档中单列。 [上一轮干净特征实验](../audits/cmerc_feature_extractor_20261129/CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)

## 身份、标签与时间

按 Canonical Dialogue 列表读取发布的 Utterance ID，再以原始开始时间稳定排序。相同时间沿用发布顺序，原行号保存在 `source_utterance_index`，和官方特征比较须按 ID 对齐。MELD 同时保留全局 ID 和 CSV 局部 ID。IEMOCAP 原始转录提供 AVI 上的话语时间窗，sentence WAV 本身已经按话语切分。MELD 每个 MP4 已经按话语提供，CSV 的节目时间作为元数据保存。音视频路径失效时记录原身份和原因，特征缺失占位同步保存有效位。

IEMOCAP 的监督标签取原始情感标注。无法映射到六类的话语保留身份和特征行，训练时掩蔽其标签。MELD 用发布 CSV 的七类。训练用标签投影只覆盖 Train 和 Validation，Test 清单只有身份、时间、内容和来源字段。Train 上拟合的任何坐标、归一化和缺失处理均在 Validation/Test 推理前冻结。

## 数据接口与运行边界

`prepare_inputs.py` 先调用项目的 Canonical 校验器，再构建逐话语来源和文件 SHA-256。生成全角色输入清单、仅 Train/Validation 的拟合清单，以及双方共享的干净 smoke 清单。各提取器分别写 NumPy NPZ，通过安全加载和相同 ID、位置、dtype、维度及缺失理由校验后可按 Dialogue 合并。 [统一接口](FEATURE_INTERFACE_SPEC.json) · [读取和验证](feature_store.py)

正式全量导出以三条链的资产冻结、Train/Validation 真样本、重复运行、对齐和资源测试为门槛。新产物保存在 `features_reconstructed/`，weights、媒体路径和样本原文保留在本地或已分配实验节点。可用模型与执行边界见最终就绪报告。 [最终就绪决定](FINAL_EXTRACTOR_READINESS.md)
