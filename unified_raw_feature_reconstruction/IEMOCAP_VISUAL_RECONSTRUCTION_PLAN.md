# IEMOCAP 视觉重建路线

统一 Raw 流程采用已冻结的 **C100 原生时空 Conv3D**，输出每话语 `float32[100]`。这条链使用 M³Net 文献描述的 3D-CNN 家族和 CMN 的 100 维读出，由 LYX 训练并在 Canonical Validation 选定。CMERC 发布的 342 维 DenseFace 保留用于按 ID 审计与复现参照。Raw 下游的视觉输入宽度固定为 100。 [C100 冻结决策](../extractor_reconstruction_v2/iemocap_face_crop/IEMOCAP_VISUAL_FINAL_READINESS.md) · [CMERC 官方特征审计](../official_iemocap_reproduction/OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md)

## 上游证据和代码状态

| 来源 | 可复用内容与边界 |
|---|---|
| M³Net 论文 §4.2 与补充 A | IEMOCAP 使用原生三维卷积，128 个尺寸为 5 的三维滤波器，后接最大池化和激活。帧率、输入尺寸、窗口、聚合、具体权重和预训练任务仍未公开。 [M³Net 补充](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) |
| CMN 与 DialogueRNN | CMN 给出 RGB、128 个 `5³` 核、`3³` 池化、100 神经元全连接及该层激活。DialogueRNN 引用这条线索。其历史发布包另含 512 维缓存，缓存宽度与 CMN 描述应分别记录。 [CMN §4.1.3](https://aclanthology.org/N18-1193.pdf) · [原始证据汇总](../extractor_reconstruction_v2/IEMOCAP_3DCNN_RECONSTRUCTION.md) |
| M³Net 与 CMERC 发布训练入口、MMGCN | 实际入口消费 `denseface:342`，字典还列出 `3DCNN:512`。可下载的 `IEMOCAP_features.pkl` 视觉位于零基槽 5，与已审计的 MMGCN 发布缓存共享字节。该文件可供下游模型加载，原始视频到缓存的生产代码、权重、目标裁剪和池化仍未定位。 [M³Net 参数](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L345) · [CMERC 缓存入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) |

发布的 M³Net/CMERC 下游训练入口可在匹配环境和缓存准备好后运行；公开树未提供可直接从 AVI 生成原版 Conv3D 或 DenseFace 的命令。可下载的 FFmpeg 与 OpenCV Zoo YuNet 是解码与裁剪依赖。C100 权重由 LYX 从 Canonical Train 的已知六类标签训练，Validation 选模；当前已取得并通过 SHA-256，本轮无需补训。没有可证明生成历史 DenseFace 或历史 512 维缓存的原始权重。 [YuNet 模型](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [权重来源审计](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)

## 冻结的原视频路径

1. 以 Canonical `(Dialogue ID, Utterance ID, Utterance Index)` 为键，使用转录起止秒切分原始双栏 AVI。以正式配置的 FFmpeg 7.0.2 读取首视频流，按 8 FPS 取样，保持纵横比缩放并补齐到 512×288。对话 ID 的动捕角色及 Utterance ID 的 `F/M` 指向目标栏。中缝至少在 75% 样本帧通过亮度和对比判定；栏结构不明时登记失败。 [解码、选栏和窗口代码](../extractor_reconstruction_v2/iemocap/native_3dcnn.py) · [时空参数表](../extractor_reconstruction_v2/formal/iemocap/reference_48px.json)
2. 只在目标栏做 YuNet 检测，使用人脸框、五点及轨迹连续性过滤。置信度阈值 0.60、NMS 0.30，轨迹覆盖至少 55%，只在符合几何和唯一性约束的观测之间插值，最多补两帧。按面部及头肩上下文作仿射裁剪，边长系数 2.55，中心向下 0.38 个面部高度，只从目标栏取样。输出 48×48 RGB，除以 255。该组参数来自 LYX Train／Validation 冻结方案。 [轨迹与裁剪实现](../extractor_reconstruction_v2/iemocap_face_crop/face_pipeline.py) · [人工质量审计](../extractor_reconstruction_v2/iemocap_face_crop/FACE_CROP_QUALITY_AUDIT.md)
3. 固定 16 帧原生窗口和 8 帧步长，末窗对齐话语尾部，短窗重复最后一帧。窗口保留完整的帧有效标志，只有全部窗口位置可用时进入推理。执行 `Conv3d(3,128,5)`、`MaxPool3d(3,3)`、ReLU、全连接和 ReLU，提取分类头前的 100 维表示，以 float64 对有效窗口累积平均，再保存 float32。缺媒体、无可靠轨迹、无法对齐、无有效窗口及异常全零激活依现有代码记录；无效行保留原位置和零占位。 [真实媒体入口 `raw_row`](../extractor_reconstruction_v2/full_generation/iemocap_visual/generate.py) · [冻结权重与聚合](../extractor_reconstruction_v2/iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json)

下一阶段在现有 `raw_row` 外接统一媒体绑定层。Clean 与 Corrupted 都从媒体走上面的相同入口，各自使用经签名的实际视频 SHA-256，来源 ID、话语键和原始音视频坐标一致。保时修改复用时间轴；裁切、变速或移帧须给出冻结的原始到实际时间映射及被删区间，无法映射时记录显式缺失。检测、跟踪、裁剪与窗口根据各自媒体重算。缓存仅可使用实际输入及时间映射、提取器和配置的完整联合哈希命中，避免把 Clean 像素裁剪写进变化后的媒体路径。 [V2 批量入口和原视频校验](../extractor_reconstruction_v2/full_generation/iemocap_visual/generate.py)

## 本轮只读核验和后续启动条件

| 资产 | 本轮实际 SHA-256 |
|---|---|
| C100 `features_reconstructed_v2/iemocap_face_crop/runs/confirmation_C100_20261201/selected_weights.npz`，seed `20261201` 第 39 轮 | `de147c2c8f3fd095500f6b0037cbcee859122d5eded78257b471330d4f4ce472` |
| 相邻 `training_receipt.json` | `8ccfe8d47b190b15a57f6749e4fae2c677ff1b72ab268e624559a23bf4cd971e` |
| C100 配置 | `90b18fbc36ce43af8247e0a19b3026cc35a814f9161983dd29b03aaa551f8b71` |
| 原视频参考配置 | `9fdf939cf0096f1a37ba34789c55bc7da46d89b09697be6b7edc980ada30cd01` |
| `face_pipeline.py`、`native_3dcnn.py` | `4e62b1f3166a77ec6927c859dd2a3e57682b9ae0dcc9885b9d013f51b85ae6be`、`afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1` |
| `replay_face.py`、全量 `generate.py` | `6b6a0ba21e4ea24543fa578612cadef14ac1f4f166501ea8fe7621edbc62de55`、`3441104ed86a1e9e576fdfe422328bea0c1db0a505508a20298e244acdd2405b` |
| FFmpeg 二进制 | `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` |
| YuNet ONNX | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `data/IEMOCAP_features.pkl`，发布参考缓存 | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` |

历史 V2 Train／Validation 原视频小样本冻结复跑逐字节一致。完整发布有效话语分别为 Train 4,845/5,163、Validation 592/647、Test 1,441/1,623；批产时 Train／Validation 复用了已签名的 Clean 像素裁剪缓存，Test 实际走原视频。旧入口强制原始文件哈希，不能直接传入改动媒体。下一阶段启用统一原媒体绑定后，在固定 Train／Validation 复查双次推理、原文件的等价路径解析、时间映射和无效理由，再冻结代码与环境。Test 只在全链冻结后推理，Train 既有权重和历史分片保持归档。 [复跑收据](../extractor_reconstruction_v2/iemocap_face_crop/REPLAY_FACE_RECEIPT.json) · [V2 生成实况](../extractor_reconstruction_v2/full_generation/V2_FEATURE_GENERATION_REPORT.md)
