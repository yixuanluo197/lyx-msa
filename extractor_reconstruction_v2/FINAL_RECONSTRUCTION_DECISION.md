# V2 正式生成决定

**方法恢复与小样本验证完成，V2 六链全量生成尚未放行。** 两条文本可冻结复用。音频验证了相互冲突的公开配方和 MELD 旧模型的真实输入接口。两个视觉网络的原生实现和原始视频小样本已通过工程验证，任务权重还需获取或拟合。 [方法总览](ORIGINAL_METHOD_RECONSTRUCTION.md) · [六链表](V1_VS_V2_COMPARISON.csv)

| 链路 | 已恢复 | 当前决定 |
| --- | --- | --- |
| IEMOCAP 文本 | COSMIC 式微调、四层 BOS 与官方下游融合 | 复用已冻结 LYX 权重，正式提取不需重训 |
| MELD 文本 | 同一套方法，使用该库独立任务权重、ASCII 处理 | 复用已冻结 LYX 权重，正式提取不需重训 |
| IEMOCAP 音频 | openSMILE 标准与兼容 IS10、IS13-ComParE 均完成原始 WAV 小样本 | 决定实验目标是论文配方还是发布接口，再锁定版本和时序。该链无需训练声学网络 |
| MELD 音频 | 6373 维 ComParE，旧 1611→300 全链回放，Train-only 新归一化和选列候选 | 历史选择器若能追溯，才可使用旧 HDF5 从原始媒体生成。采用新坐标时需要单独训练相同结构的 BiGRU |
| IEMOCAP 视觉 | 128 个 5 立方核的原生 3D-CNN、双栏裁片和话语时间采样 | 100 维 CMN 式为当前主要方法候选，512 维作为存档接口假设。还需符合任务的验证权重或 Canonical Train 上的独立拟合 |
| MELD 视觉 | 原生 FER+ DenseNet-BC100 k12 三块、342 维池化、历史 checkpoint 转换接口 | 需要核验可下载的同架构同任务权重，或用 FER+ 训练相同架构 |

可直接获取的资产包括 Meta 的 Fairseq RoBERTa-Large 基础包、audEERING openSMILE 工具与配置、MELD 公开的旧音频 HDF5 和对应选择后缓存、OpenCV YuNet。M³Net 与 CMERC 可下载的是发布特征和下游模型。COSMIC 两套原任务权重、IEMOCAP 3D-CNN 和 FER+ DenseFace 尚缺已核验的原始编码器权重。公开 CIFAR DenseNet 与 FER+ VGG 属于各自的参考资产。 [文本资产](TEXT_PIPELINE_REVIEW.md) · [音频资产](AUDIO_PIPELINE_V2.md) · [视觉资产](MELD_DENSENET_RECONSTRUCTION.md)

说话人报告使用独立 Train／Validation 参考，记录规则的覆盖率以及可判定匹配的准确性。IEMOCAP 双栏的微型审计提供了几何核验，MELD 仍有接受错误镜头的实测情形。初始化模型通过 smoke 只能用于确认原生网络、数据和掩码接口。 [匹配审计](SPEAKER_MATCHING_V2.md)

正式生成所需的证据是各链最终方法和输入配方、任务权重、Validation 选模收据与固定输入校验。V2 正式提案所引用的小样本运行及独立资产登记在校验清单中，V1 和官方缓存的版本继续可单独复验。 [V2 资产 SHA-256](V2_ASSET_MANIFEST.json)
