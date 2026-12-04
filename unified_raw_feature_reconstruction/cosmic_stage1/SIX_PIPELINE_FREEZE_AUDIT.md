# 统一原始特征重建第一阶段的六链冻结复核

以 `df2272d` 的统一路线为基准，四条非文本链的现有正式资产均已通过只读复核。两条文本的目标是使用 COSMIC 官方入口重新微调的 LYX 任务权重，当前验收以本阶段独立训练收据为准。V2 旧文本权重留作历史参考。 [统一路线](../FINAL_UNIFIED_RECONSTRUCTION_DECISION.md)

| 数据集 | 模态 | 冻结配方与逐话语接口 | 本阶段证据 |
|---|---|---|---|
| IEMOCAP | 文本 | COSMIC RoBERTa-Large，`[4,1024] float32` | 以本阶段训练报告和 checkpoint 清单为准 |
| IEMOCAP | 音频 | 标准 openSMILE IS10，`[1582] float32` | 冻结工具与配置通过，核对已登记字段顺序 |
| IEMOCAP | 视觉 | C100 目标说话人人脸和头肩上下文，`[100] float32` | `207c8c4` 冻结配置、训练收据、正式权重和运行环境通过 |
| MELD | 文本 | COSMIC RoBERTa-Large，`[4,1024] float32` | 以本阶段训练报告和 checkpoint 清单为准 |
| MELD | 音频 | IS13 ComParE、StandardScaler、L2 选列和配套新 BiGRU，`[300] float32` | 冻结工具、选择器和检查点通过，TensorFlow CPU 装载成功 |
| MELD | 视觉 | FER+ DenseNet-BC100 k12、冻结说话人匹配，`[342] float32` | 匹配器和 DenseFace 在各自原运行环境装载成功 |

## 冻结清单及音频

`verify_freeze.py --require-ready` 返回 85 项资产通过。该脚本的六链状态属于 V2 历史清单。本阶段另核验更新后的 C100 和四条复用链的实际运行环境。Canonical 清单的 SHA-256 为 `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2`。V2 基础冻结清单的 SHA-256 为 `6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e`。 [冻结校验入口](../../extractor_reconstruction_v2/formal/verify_freeze.py) · [V2 冻结清单](../../extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json) · [Canonical 清单](../../canonical_split/canonical_split_manifest.json)

在 `multimodalerc310` 中通过音频 `--verify-assets-only`。入口重哈希工具收据中的 107 个文件，包括 openSMILE 发布压缩包、实际 CLI、配置与 include、FFmpeg 7.0.2。发布包标为 v3.0.2，打包二进制 `SMILExtract -h` 报告 v3.0.1，复跑以已签名文件内容为准。两套配置沿用 16 kHz、单声道、PCM signed 16-bit little-endian 解码，生产入口核对字段顺序。TensorFlow CPU 2.14.0 成功重建配套 BiGRU、装载全部权重，并确认无可训练权重。 [资产专用入口](../../extractor_reconstruction_v2/full_generation/audio/generate.py) · [PCM、配置和 GRU 实现](../../extractor_reconstruction/audio/pipeline.py) · [音频冻结收据](../../extractor_reconstruction_v2/formal/audio/receipts/AUDIO_FREEZE_RECEIPT.json)

| 音频关键资产或字段表 | SHA-256 |
|---|---|
| openSMILE v3.0.2 发布压缩包 | `416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9` |
| `SMILExtract` 可执行文件 | `17518da14793554b3a524f06340d4d7b79914d60d6aac261ea0d7175fe862b4e` |
| FFmpeg 7.0.2 可执行文件 | `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` |
| `IS10_paraling.conf` | `797eb7c3b912540cb5f8f8d5963151a706a60c00b50de5706a77f1976b96e0f5` |
| IEMOCAP IS10 1582 维字段顺序 | `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c` |
| `IS13_ComParE.conf` | `c3550ca81e7d7c32194e05b61c9a36427b302832e29cc894cc24706c44de51f2` |
| MELD ComParE 6373 维字段顺序 | `a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb` |
| MELD Train-only StandardScaler 和 1611 维 L2 选择器 `selector_1611.npz` | `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9` |
| MELD 配套 BiGRU `encoder.npz` | `1d24ac319a6e4408dc1e9bc030ec51028a02ece442fd6c99e513bfb5b4e11311` |

IEMOCAP 选定标准 IS10；compatibility IS10 属于历史候选。MELD 配套权重遵循原始话语序列，两个 GRU 各读出 150 维并保留旧 Keras 掩码兼容语义。上游旧 HDF5 仅属于旧的 1611 维输入坐标。 [IEMOCAP 音频配方](../IEMOCAP_AUDIO_RECONSTRUCTION_PLAN.md) · [MELD 音频配方](../MELD_AUDIO_RECONSTRUCTION_PLAN.md)

## 视觉两条链

- **IEMOCAP C100。** 以原生产 `load_assets()` 核对正式配置、参考裁剪、训练收据、重放代码、原生 Conv3D、FFmpeg 与 YuNet，并重哈希配置列出的 18 项源码和审计文件。使用 `cmerc-xp-repro` 的 Python 3.10.13、PyTorch 1.13.1+cu117、NumPy 1.26.4，按正式入口从原视觉 venv 加载 OpenCV 4.12.0。CPU 装载选定种子 `20261201` 第 39 轮 C100，模型处于 eval，全部参数冻结，YuNet 构造成功。入模为 48×48 RGB、8 FPS、16 帧窗、8 帧步长，使用原生 100 维全连接读出，目标说话人无可靠轨迹时保留结构化缺失状态。公开的 CMERC 342 维 DenseFace 属另一特征空间。 [C100 正式配置](../../extractor_reconstruction_v2/iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json) · [生产入口](../../extractor_reconstruction_v2/full_generation/iemocap_visual/generate.py)
- **MELD FER+ DenseFace。** 以视觉原始输入和编码两个生产入口复核冻结权重、配置、匹配协议、YuNet、SFace、身份模板及源码。前端视觉 venv 的 Python 3.10.13、OpenCV 4.12.0、NumPy 2.2.6、imageio-ffmpeg 0.6.0 可装载冻结匹配器和相同 FFmpeg 7.0.2。编码端沿用 `cmerc-xp-repro` 的 PyTorch 1.13.1+cu117、NumPy 1.26.4，在 CPU 严格载入 768,044 参数的冻结 FER+ 网络，确认 eval、无可训练参数以及八分类头前的原生 342 维池化读出。说话人证据不足时继续记录 `valid=false` 和原因。 [原始视频入口](../../extractor_reconstruction_v2/full_generation/meld_visual/raw.py) · [编码入口](../../extractor_reconstruction_v2/full_generation/meld_visual/embeddings.py) · [说话人匹配配置](../../extractor_reconstruction_v2/formal/speaker/frozen_matching.json)

| 视觉关键资产 | SHA-256 |
|---|---|
| IEMOCAP C100 正式配置 | `90b18fbc36ce43af8247e0a19b3026cc35a814f9161983dd29b03aaa551f8b71` |
| IEMOCAP C100 `selected_weights.npz` | `de147c2c8f3fd095500f6b0037cbcee859122d5eded78257b471330d4f4ce472` |
| IEMOCAP C100 `training_receipt.json` | `8ccfe8d47b190b15a57f6749e4fae2c677ff1b72ab268e624559a23bf4cd971e` |
| IEMOCAP C100 `face_pipeline.py` | `4e62b1f3166a77ec6927c859dd2a3e57682b9ae0dcc9885b9d013f51b85ae6be` |
| IEMOCAP `native_3dcnn.py` | `afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1` |
| MELD `denseface_ferplus_frozen.npz` | `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39` |
| MELD DenseFace 配置 | `fa0dfcbdacbce3e9f04b402e4d1636c8ac70e4ae295dbc5a23a2d16752e452e6` |
| MELD 冻结说话人匹配配置 | `a41995247051d5ac5c9fe0a56ba891d3e81c5f0525fc8b06b4212933684728e8` |
| MELD `identity_templates.npz` | `c37a4651d545b1d1680e8f8c57f89d896d0d14a16412eb4ae29ffe17dce4988b` |
| MELD SFace ONNX | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |
| 共享 YuNet ONNX | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

## 历史特征与本阶段验收边界

复核了两数据集四条复用链的 12 个历史音频／视觉分片和 12 份对应收据的文件哈希。历史清单的 SHA-256 为 `bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78`，其中各分片的历史抽样复跑均登记为逐字节一致。下面的数字是历史有效行／总行数。本阶段的四条链复核没有生成新音视频特征，也没有读取 Test 标签。 [V2 历史清单与逐分片收据哈希](../../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json) · [V2 缺失模态审计](../../extractor_reconstruction_v2/full_generation/V2_MISSING_MODALITY_AUDIT.md)

| 复用链 | Train | Validation | Test |
|---|---:|---:|---:|
| IEMOCAP IS10 | 5163/5163 | 647/647 | 1623/1623 |
| IEMOCAP C100 | 4845/5163 | 592/647 | 1441/1623 |
| MELD ComParE + BiGRU | 9988/9989 | 1108/1109 | 2610/2610 |
| MELD FER+ DenseFace | 4012/9989 | 445/1109 | 1034/2610 |

统一冻结还需两套新文本各自提供 Validation Accuracy 选模记录、`checkpoint_best.pt` 和 `checkpoint_last.pt` 的 SHA-256、固定 tokenizer/BPE 和环境、冻结后四层 BOS 输出的行序、形状、有效性和重复性检查。六条资产链的验收与最终 18 份统一 Clean 分片验收是两个阶段。 [IEMOCAP 文本训练报告](IEMOCAP_COSMIC_ROBERTA_TRAINING.md) · [MELD 文本训练报告](MELD_COSMIC_ROBERTA_TRAINING.md) · [文本 checkpoint 清单](COSMIC_CHECKPOINT_SHA256.json) · [统一冻结决定](FINAL_UNIFIED_EXTRACTOR_READINESS.md)
