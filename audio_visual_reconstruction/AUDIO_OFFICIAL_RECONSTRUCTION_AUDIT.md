# IEMOCAP 官方音频接口与原始 WAV 重建审计

保留标准 IS10、1,582 维字段和冻结 PCM 前端，正式重建采用原始 Canonical Train 数据拟合的逐列 z-score。主要差异出现在发布缓存的列尺度。配对仿射仅用于诊断历史尺度。 [本轮实现](iemocap_audio.py)

## IS10 与 IS13 的证据

| 来源 | 支持的结论 |
| --- | --- |
| CMERC 发布训练入口 | IEMOCAP 选 `IS10:1582`。发布加载器在 `IEMOCAP_features.pkl` 的零基槽位 4 读取声学特征。 |
| MMGCN §4.2 | 声学特征使用 openSMILE IS10。 |
| M³Net 补充材料 §A | IEMOCAP 写 IS13。发布的 M³Net 与 CMERC 代码仍按 1,582 维读取 IEMOCAP。 |
| 本轮受控抽取 | 同一 WAV 走 IS13 输出 6,373 维。该项核实附录的接口差异。 |

CMERC 当前发布特征的主路线为 IS10。作者未提供生成旧缓存的 openSMILE 生产版本、完整 PCM 命令或历史归一化参数。 [CMERC 入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [CMERC 加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L56) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf#page=5) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [M³Net 发布入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L345)

## WAV、版本和字段

对 Canonical 的 5,163 条 Train 和 647 条 Validation 读取 WAV 头。**全部已是 16 kHz、单声道、未压缩 PCM16**。原始 WAV 已按话语切段。保留 V2 的 FFmpeg 7.0.2 确定位流、PCM16 输出及 bitexact 选项，并记录源 WAV 哈希。

按已登记的话语时长排序，在每个角色的等秩间隔选 128 条。候选共享 WAV、`Dialogue ID`、`Utterance ID` 和原缓存行索引。256 条中，经 FFmpeg 转换前后的 PCM payload 全部逐字节相同，零值计数和首末非零帧位置全部相同。样本中无全静音话语。直接输入原生 PCM 与先转码的标准 IS10 提取结果也全部一致。当前链无独立的静音裁剪，标准配置的内建话语统计随固定 include 保留。 [openSMILE 原生 WAV 与部署说明](https://audeering.github.io/opensmile/about.html)

| 同 128 条 Validation 候选 | 1582 字段同位置 | 相对冻结 V2 MAE | 相对官方缓存 MAE |
| --- | ---: | ---: | ---: |
| v3.0.2 标准 IS10，冻结 FFmpeg | 1,582 | 0 | 29.74211 |
| v3.0.2 标准 IS10，原生 WAV | 1,582 | 0 | 29.74211 |
| v3.0.2 兼容 IS10，冻结 FFmpeg | 1,581 | 5.18607 | 32.53634 |
| v3.0.0 标准 IS10，冻结 FFmpeg | 1,582 | 0.05347 | 29.73309 |
| v3.0.0 兼容 IS10，冻结 FFmpeg | 1,581 | 5.18564 | 32.53733 |

两批各 128 条的新提取均复现冻结 V2 标准 IS10 的每个数值。上游兼容配置与标准配置在零基字段 1580 分别给出 `F0final__Turn_numOnsets` 与 `F0final__Turn_onsetRate`。两者的差异同时涉及数值行为。v3.0.0 标准版保留字段指纹，但在当前样本中只有有限的原始幅值差异。继续使用已核验 v3.0.2，包内二进制自报 3.0.1。 [audEERING 标准配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling.conf) · [audEERING v3.0.0 历史发布](https://github.com/audeering/opensmile/releases/tag/v3.0.0)

## 列尺度与 Train-only 归一化

按照源话语 ID 和原缓存话语索引逐行核对全部 Train／Validation。官方缓存和冻结原始 IS10 的 dtype 都为 `float32`。只用 Train 相关矩阵求一一列对应，1,582 列全回到原位置。原位置 Pearson 中位数为 Train 0.999972 和 Validation 0.995828。官方 Train 每列均值的 5%／50%／95% 分位是 −0.02142／−0.00303／0.01495，每列标准差是 0.97786／1.00096／1.01534。该分布支持缓存已经过逐列标准化的推断。

另对发布缓存的旧 120 对话训练池做分布测量，逐个验证其成员等于 Canonical Train 与 Validation 的并集。5,810 条旧缓存的最大绝对列均值为 `2.46e-6`，标准差相对 1 的最大偏差为 `3.09e-5`。这些矩强烈支持旧缓存按该训练池标准化。作者的 scaler 实体及原始提取参数仍未知。这些统计只用于解释历史缓存。

正式逐列 z-score 的均值和标准差只来自原始 Canonical Train。配对仿射诊断使用同一 Train 话语的原始 IS10 与官方缓存来拟合斜率和截距，可能继承旧训练池中现有 Validation 对话的尺度信息，因此只用于数值诊断。两者均先以 `float64` 计算，再写 `float32` 特征。Validation 只测量数值相似度。

| 647 条 Validation、相对发布缓存 | MAE | RMSE | 逐话语余弦中位数 |
| --- | ---: | ---: | ---: |
| 原始标准 IS10 | 29.50931 | 216.59688 | 0.06036 |
| Train-only z-score | 0.02543 | 0.18030 | 0.99770 |
| 仅供诊断的 Train 配对仿射 | 0.01609 | 0.16073 | 0.99795 |

原始尺度的官方与 V2 逐话语 L2 范数中位数分别为 36.26 和 6,024.95。仿射到缓存的 Validation 仍有残差，全部列映射和高相似度只能支持接近的尺度。仿射权重属于 LYX 重建参数。本轮特征候选选择与回归估计均未访问 Test 媒体或标签。官方 pickle 只索引 Train／Validation 的话语 ID 和音频槽位。

## 冻结与复跑

- 原始 IEMOCAP 缓存 SHA-256 为 `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3`。
- 标准字段的 SHA-256 为 `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c`。V2 原始 Train／Validation 分片 SHA-256 为 `7f8f5ae1cec5fb5c61d0dfbc7967aa1bea952e3ecdfec69d02ec3eafad4d4b81` 和 `10909b23ad8cee6de75ea706bb15ba2d5bb6ea5e98914266c6fb4cf272affc04`。
- audEERING v3.0.2 包的 SHA-256 为 `416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9`，程序为 `17518da14793554b3a524f06340d4d7b79914d60d6aac261ea0d7175fe862b4e`。v3.0.0 历史发布包为 `3bcf2cf063f2e9ebc5abd95c013424df968f3c57e2680275fac69ace8ef53591`，程序为 `c62113aa7b35f974673227a3da930b2aeac6340562d69f4646ab54d36458ae01`。
- 旧 120 对话训练池矩统计的 SHA-256 为 `604238d487f97509b4cb03466522d768e79ce3a3b47383d6fd53f2d8f16ce09e`。
- `IS10_TRAIN_NORMALIZATION.npz` 的 SHA-256 为 `53ae09a9bb6db01ca7e705eb364449b3fa619358050dbb29eadde17974c32028`，含原始 Train 矩与离线诊断的仿射参数。正式推理仅用 Train 矩。归一化收据 SHA-256 为 `21a7ead8eda1f0caf86e752a08595ed37f4c5e25a71df22ad2c3660a773ae1ca`。
- 独立原始 WAV 验收使用 Train／Validation 各 3 条。经 FFmpeg、IS10 及指定归一化后，z-score 和仿射两组各 6 次输出都与完整分片同位置逐位相等。验收收据 SHA-256 为 `20519dfaa4bd4188be855f08468f7b896f2dc9a013605b33f12095b9fc618bf5`，包含缺少完整选模记录时拒绝 Test 的检查。

本地运行目录为 `features_reconstructed_v2/av_rebuild_20261204/iemocap_audio/`。审计目录 `audit_final/` 保存同话语的 WAV、PCM 和各方法输出 SHA-256，`normalization/` 保存拟合参数、完整 Train／Validation 分片和独立收据。`--mode fit` 生成拟合参数。`--mode wav --method zscore` 对给定 WAV 运行冻结 FFmpeg、标准 IS10 和已签名的 Train 矩。干净和修改后的 WAV 使用同一个入口。无效输入保持零占位及缺失原因。受锁允许的 Test 分片只应用已经冻结的参数。 [执行入口](iemocap_audio.py)

单 Seed 受控 M³Net 对照保持文本及发布视觉不变，三条路线分别获得 68.51%（发布音频）、55.51%（未标准化 IS10）和 68.10%（Train z-score）。可复查各分段的源码、权重与日志摘要。 [生产审计](evidence/iemocap_audio/PRODUCTION_AUDIT.json) · [Train 标准化收据](evidence/iemocap_audio/TRAIN_NORMALIZATION.json) · [单 Seed Validation](evidence/iemocap_audio/VALIDATION_M3NET_SCREEN.json)

另从原始 WAV 完整重跑 5,163 条 Train 和 647 条 Validation。IS10 特征、键、掩码、每条话语的输入 SHA-256 和 NPZ 文件摘要均与签名 V2 原始分片一致。归一化仍使用已签名的 Canonical Train 参数。 [原始 WAV 全量重跑](evidence/iemocap_audio/FULL_RAW_TRAIN_VALIDATION_PARITY.json)
