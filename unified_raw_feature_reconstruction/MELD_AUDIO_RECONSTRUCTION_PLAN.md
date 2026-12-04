# MELD 音频重建路线

从原始媒体生成 300 维音频，沿用已冻结的 V2 **IS13-ComParE → StandardScaler＋L2 选列 → 配套上下文 BiGRU**。本轮复核现有字节及配置。若工具、输入坐标变换和权重保持冻结版本，现有资产可以直接复用。 [V2 最终配方](../extractor_reconstruction_v2/formal/AUDIO_FINAL_RECIPE_DECISION.md)

## 论文、发布资产及原始选择器

- MELD arXiv v5 §4.1 写 IS13-ComParE 6,373 维，使用 L2 特征选择并举 SVM 为例。ACL 版保留 6,373 维及 L2 思路。arXiv v1 的 30 Hz、100 ms 滑窗、语音强度阈值和 Z 标准化属于早期描述。M³Net 附录中的 MELD IS10 与 MELD 原文冲突，CMERC 实际入口只接收 300 维。当前没有证据把这些早期参数全部绑定到历史缓存。 [arXiv v5](https://arxiv.org/pdf/1810.02508v5#page=6) · [ACL 终稿](https://aclanthology.org/P19-1050.pdf#page=6) · [早期 arXiv v1](https://arxiv.org/pdf/1810.02508v1#page=8) · [CMERC 输入配置](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498)
- 官方归档有 1,611 维 emotion 选后缓存和 1,422 维 sentiment 选后缓存。README 描述 L2/SVM，作者在 Issue #4 对情绪缓存另称 PCA。既有审计发现 1,611 维缓存列多有非零均值和相关性，范围接近 `[0,1]`，不能据此确定发布时用的算法或拟合域。尚无历史 6,373→1,611 的字段、选列顺序、投影矩阵或 scaler。恢复优先对照作者发布索引和相关 Issue；若未来找到候选，必须先验证按 ID 的 Train／Validation 1,611 维坐标及最终 300 维输出。仅同宽或具备拟合后的列索引不足以替换。 [MELD 官方文件说明](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [作者 PCA 说明](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097) · [选择器询问](https://github.com/declare-lab/MELD/issues/11) · [定向恢复报告](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)
- 作者公开 `audio_weights_emotion.hdf5`，其 `utter`层来自 Keras 2.2.0 的单层双向 GRU，每向 150 单元，采用 `tanh`、`hard_sigmoid`、`reset_after=False`。历史输入用 `Masking(0)` 并把整段对话右填充到 33 步。官方 `baseline.py` 可以从已有配套缓存输出 `utter`，不能从原始 WAV 恢复坐标。原布局加上 Keras 2.2.0 掩码语义后，既有 CPU 审计在完整 Canonical Validation 1,109 行全部通过 `atol=rtol=1e-5`，最大差 `1.535e-6`。目前的仓库模型工厂和裸现代 Keras wrapper 都无法原样替代该历史语义。历史 HDF5 与原选后缓存一同保留作参考；当前 L2 选出的 1,611 个坐标使用配套新权重。 [官方归档](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [原导出入口](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L232-L248) · [原缓存配对复核](../audits/cmerc_feature_extractor_20261129/AUDIO_EXTRACTOR_AUDIT.md)

## 原始媒体 → 冻结特征

1. 从原始 MELD 话语 clip 或配对清单中同一话语的 WAV 读取，经冻结 FFmpeg 采用首音轨、16 kHz、单声道 PCM16、bitexact 转换。clip 已切到话语，在 Canonical 元数据中保留时间和 ID，不再对 clip 使用绝对剧集时间切段。
2. 原始音轨与修改后的 WAV 共用官方 openSMILE v3.0.2 包的 `IS13_ComParE.conf` 及递归 include，逐话语输出有序 6,373 维 `float32` functionals 并验证字段摘要。该公开配置可直接执行。CMERC 和 MELD 作者的历史原始生产命令尚未找回。 [原始索引](../extractor_reconstruction/prepare_inputs.py) · [共享预处理源码](../extractor_reconstruction/audio/pipeline.py) · [openSMILE 官方配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS13_ComParE.conf)
3. 应用已经冻结的 Train-only `StandardScaler` 参数和 1,611 个原列索引。V2 将七类 one-vs-rest 的 L2 squared-hinge 线性 SVM 系数按每列的跨类别 L2 范数降序取前 1,611，`C=0.01`，偏置同样正则化，并列时取较小字段索引。最终按原列索引升序输出。具体 scaler、`C` 和打破并列的规则属于重建参数。
4. 将所有话语按 Canonical 对话和原话语序组成上下文序列，右填充并传入独立布尔观测掩码。`make_gru` 使用两个各 150 单元 GRU，按旧版 `hard_sigmoid = clip(0.2*x+0.5,0,1)`、`reset_after=False` 和扫描方向状态传播计算，反转后向时间轴，再拼接产生每话语 300 维。V2 按有效音频布尔掩码跳过缺失输入，并在导出时把无效行置零且保留原因。V2 动态补齐到当前批对话最长的步数，历史导出固定为 33；两侧对照需保持相同对话分组、槽位和 padding 策略。 [拟合源码](../extractor_reconstruction_v2/formal/audio/fit_selector.py) · [旧门函数及模型实现](../extractor_reconstruction/audio/pipeline.py) · [冻结上下文推理](../extractor_reconstruction_v2/formal/audio/verify_frozen.py)

现有重建权重用 Canonical Train 1,038 个对话、9,988 条有效音频拟合，在 114 个 Validation 对话的 1,108 条有效音频选择最佳轮。Standard 方案最佳 Epoch 4，Validation 加权 F1 `0.387413`；在相同协议下 MinMax 对照为 `0.366045`。这两个分数来自声学分类头。训练记录为固定 Seed `67137`、Adam `lr=0.001`、batch 16、上限 10 轮，同分取最早轮。若以后修改缩放、特征坐标、输入对齐或 BiGRU 门／掩码，原部署签名需更新。对改变坐标的方案须以 Canonical Train 重新拟合 selector、训练其配套 BiGRU，再由 Validation 选择，Test 仅在整链冻结后用于前向。 [配方协议](../extractor_reconstruction_v2/formal/audio/RECIPE_PROTOCOL.json) · [训练收据](../extractor_reconstruction_v2/formal/audio/receipts/standard_training.json)

## 下载、当前冻结资产与复核

| 对象 | SHA-256 |
| --- | --- |
| 官方 `MELD.Features.Models.tar.gz` | `59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3` |
| 原始 `audio_weights_emotion.hdf5` | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |
| 原 emotion 1,611 维缓存 | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| 原 300 维 `audio_emotion.pkl` | `1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73` |
| CMERC `MELD_features_raw1.pkl` 音频位于零基槽 4 | `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` |
| `IS13_ComParE.conf` | `c3550ca81e7d7c32194e05b61c9a36427b302832e29cc894cc24706c44de51f2` |
| 6,373 个字段名按顺序用换行连接，UTF-8 | `a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb` |
| V2 `standard_selector/selector_1611.npz` | `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9` |
| 配套 V2 `standard/encoder.npz` | `1d24ac319a6e4408dc1e9bc030ec51028a02ece442fd6c99e513bfb5b4e11311` |
| 配套 V2 `standard/encoder.json` | `ed0d5a976b33c117b204f38448258548d2baf12f23a7d0cf8aad33c7ac72347a` |

本轮以本地 `multimodalerc310` 的 TensorFlow CPU 2.14.0 环境运行 `extractor_reconstruction_v2/full_generation/audio/generate.py --runtime features_reconstructed_v2/full_generation --verify-assets-only`，其余环境设置见冻结收据。入口成功校验共享前端文件、Standard 选择器、训练收据、配套 BiGRU 哈希并装载冻结权重；另按实际文件重算 HDF5、原 1,611 维和原 300 维缓存摘要。该验证未读取训练样本或执行网络前向。已归档的冻结复测在 Canonical Train 21 条和 Validation 18 条上重复原媒体解码与整个上下文前向，所有行逐位一致。全量 V2 原始输入的有效音频数为 9,988／1,108／2,610。 [冻结收据](../extractor_reconstruction_v2/formal/audio/receipts/AUDIO_FREEZE_RECEIPT.json) · [全量历史记录](../extractor_reconstruction_v2/full_generation/V2_FEATURE_GENERATION_REPORT.md) · [工具公共 SHA-256](IEMOCAP_AUDIO_RECONSTRUCTION_PLAN.md)

## 同一入口及上下文的影响范围

在统一入口中走同一解码和 ComParE 配方，逻辑按话语路径与 SHA-256 查找实际 WAV。Clean 和 Corrupted 应从相同音频输入阶段开始，避免一侧额外经过不同的编码、响度调整或坐标转换。受影响话语用修改后 WAV 重新计算原始 6,373 维，与同对话其他话语通过同入口产生的干净原始描述符合并；然后用同一个 Standard 选择器和 BiGRU **整段对话重算所有 300 维输出**。前、后向都会因某次改动变化。两侧仍保留原始对话成员、说话人、话语时间和观测掩码，缺失状态按实际解码结果记录。输出报告保留直接修改 ID 和重新计算的完整对话范围。上线前在 Train／Validation 复核同字节空操作两侧最终序列逐位一致，覆盖缺失和长对话。官方 300 维缓存与旧权重只用于验收参考。 [统一入口约定](UNIFIED_RAW_FEATURE_PIPELINE.md)
