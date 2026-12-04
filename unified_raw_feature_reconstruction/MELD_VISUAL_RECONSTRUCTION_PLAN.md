# MELD 视觉重建路线

统一 Raw 流程复用已经训练并冻结的 **FER+ DenseNet-BC100、k12 原生 342 维模型**和演员匹配器。正式权重在 FER+ 图像预训练阶段已生成，MELD 媒体仅用于冻结编码输入及身份匹配校准。该 342 维表示与 CMERC 发布缓存同宽；提取器的权重、说话人筛选、帧处理和缺失判定仍有来源差异，须使用统一生成的 Clean 特征训练相应下游。 [训练与冻结报告](../extractor_reconstruction_v2/formal/MELD_DENSENET_TRAINING_REPORT.md) · [全量生成收据](../extractor_reconstruction_v2/full_generation/meld_visual/MELD_VISUAL_GENERATION_RECEIPT.json)

## 上游与已恢复资产

| 来源 | 可运行性及依据 |
|---|---|
| CMERC、M³Net、MMGCN | 文献和缓存明确指向 FER+ 预训练 DenseNet 视觉路线。已下载的 `MELD_features_raw1.pkl` 零基槽 5 提供逐话语 DenseFace 342，已审计与 MMGCN 版本字节相同。公开的 CMERC／M³Net 训练入口读取固定缓存，尚无可运行的原始 MELD 视频生产链及检查点。 [CMERC 原文](https://openreview.net/attachment?id=9KJsCWEJVe&name=pdf) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf) |
| MMIN 固定提交 `69a45fe` | 提供逐帧 `denseface_extractor.py` 和确切网络，使用灰度 64×64、均值 131.0754、标准差 47.858177 和原生 342 维池化向量。默认恢复路径指向作者机器上的 `epoch-200`，缺少可核验 `.index/.data` 发布。源码可下载，尚不能用原 checkpoint 直接推理；它本来也从裁剪后人脸开始。 [提取器](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py) · [发布网络](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface/vision_network/models/dense_net.py) · [作者权重请求](https://github.com/AIM3-RUC/MMIN/issues/13) |
| FER+ 及辅助工具 | Microsoft 提供八类投票标注和数据整理参考脚本，基础 FER2013 图像另行取得。YuNet 与 SFace 的公开冻结模型可下载，作为检测及角色匹配的辅助模块。V2 的 FER+ 权重、身份模板和校验收据均已在工作区。 [Microsoft FER+](https://github.com/microsoft/FERPlus/tree/ae2128abf776409c93e50cf7c9d87180673314e6) · [YuNet 模型](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [SFace 模型](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) |

V2 的八类 DenseFace checkpoint 已从 FER+ `Training` 拟合，按发布约定在 `PublicTest`（FER2013Valid）选模。先去除从 Validation 可找到同像素的 Train 样本对应验证行，再以 Macro-F1 选取最佳轮；数据划分成员保持官方身份。FER+ `PrivateTest` 与 MELD Test 没有用于拟合或选模。既有训练使用 seed 42，24 轮预算，最终选第 24 轮。本轮可复用这份权重；原 MMIN checkpoint 仍未知。若需重建丢失资产，只允许从带关联证据的 FER+ Training／Validation、`train_ferplus.py` 和固定配置重建同架构，并用新的版本哈希登记。 [FER+ 角色定义](https://github.com/microsoft/FERPlus/blob/ae2128abf776409c93e50cf7c9d87180673314e6/README.md) · [V2 训练策略](../extractor_reconstruction_v2/formal/MELD_DENSENET_TRAINING_REPORT.md) · [训练入口](../extractor_reconstruction_v2/formal/meld/train_ferplus.py)

## 原始媒体到表示

1. 按 Canonical Dialogue/Utterance 键打开话语 MP4，使用 clip 本地媒体区间。以 8 FPS 解码视频，并在同一时间轴提取同步音频包络。按亮度与帧差切分镜头，各镜头独立检测和跟踪。使用 YuNet 五点做人脸对齐，冻结 SFace 与 Train 登记角色模板验证人物身份，再联合口部运动与同期音频相关性筛选轨迹。 [原始媒体入口](../extractor_reconstruction_v2/full_generation/meld_visual/raw.py) · [角色匹配源码](../extractor_reconstruction_v2/formal/speaker/matcher.py)
2. 复用固定角色和匹配配置。角色模板来自 Canonical Train 的 33 个 Dialogue、84 个原型；仅用独立 Validation 选择阈值。冻结阈值包括目标角色余弦 0.45、与其它角色余量 0.12、60% 的采样帧一致性及音画最小相关 0.15。同镜头只保留可辨认的获胜轨迹，竞争差不足则拒绝；跨通过的镜头合并接受帧。缺少登记角色、音轨不可用、运动不足、同步不足或检测失败，保留话语及拒绝理由。 [实际配置](../extractor_reconstruction_v2/formal/speaker/frozen_matching.json) · [角色盲审](../extractor_reconstruction_v2/formal/MELD_SPEAKER_MATCHING_CORRECTION.md)
3. 对灰度对齐脸执行 `(gray−131.0754)/47.858177`。DenseNet-BC100 有 3 个 block，各 16 个瓶颈，`growth_rate=12`、两次 0.5 压缩，复用 MMIN TensorFlow SAME 的底／右 padding 和 `eps=0.001`。取第三块末后的 BN、ReLU、空间全局均值，得到每帧原生 342 维表示，舍去 FER+ 分类头。所有获准帧等权均值为话语的 `float32[342]`。V2 已核验帧前向批大小 16 和确定性下游输出。 [DenseFace 实现](../extractor_reconstruction_v2/meld/denseface.py) · [全量推理入口](../extractor_reconstruction_v2/full_generation/meld_visual/embeddings.py)

## 统一变体绑定与启动条件

现有 `raw.py`、`embeddings.py` 可用配置与媒体哈希固定的原始 Clean 路径。下一阶段只新增统一签名媒体绑定接口，同一原始推理函数读取 Clean 和 Corrupted 的实际媒体路径、摘要、局部时间与原始对齐映射。角色键保持 Canonical，同一检测、镜头、匹配和编码机制重新计算两份媒体。仅改视频且不移位时，两边音画匹配使用同一未改音轨。若实验改变音轨或音画相位，匹配输入默认跟随变体媒资，视觉有效率变化也须记录。若实验预先定义固定原始音频为匹配依据，则两边均使用同一来源摘要和明确的时间对齐规则。两种输入干预的语义写入清单，视觉匹配模型始终相同。媒体或时间发生变化后，不能沿用仅以话语 ID 命中的 Clean 灰度、镜头或轨迹缓存。 [对齐和一致性约定](UNIFIED_RAW_FEATURE_PIPELINE.md)

现有实现按角色打包后固定全局 16 帧批边界。新配对接口须使用同一帧排序和批策略，并防止某话语帧数变化导致未修改的后续行产生批数值漂移。可在投用前于 Train／Validation 验证一个固定的话语内帧批边界及容差，再锁定该策略给两种媒体。逐次运行固定同一批策略。重复输入需覆盖有效和无效两类话语，核对索引、原因与输出数值。Test 只在资产和代码冻结后无标签推理。现有原始前端锁定 OpenCV 4.12.0、NumPy 2.2.6、imageio_ffmpeg 0.6.0；编码前端锁定 PyTorch 1.13.1+cu117、NumPy 1.26.4 和 CPU 推理。 [现有帧批与重复性检查](../extractor_reconstruction_v2/full_generation/meld_visual/embeddings.py)

## 本轮字节核验及剩余限制

| 资产 | 本轮实际 SHA-256 |
|---|---|
| `features_reconstructed_v2/formal/meld/run_seed42/denseface_ferplus_frozen.npz` | `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39` |
| FER+ 训练及灰度配置 | `fa0dfcbdacbce3e9f04b402e4d1636c8ac70e4ae295dbc5a23a2d16752e452e6` |
| 冻结角色匹配配置 | `a41995247051d5ac5c9fe0a56ba891d3e81c5f0525fc8b06b4212933684728e8` |
| Train 身份模板 NPZ | `c37a4651d545b1d1680e8f8c57f89d896d0d14a16412eb4ae29ffe17dce4988b` |
| SFace、YuNet ONNX | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`、`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `denseface.py`、`matcher.py` | `ce1127abb2d58d26e3b7966d0b8b14e5cbc6e9652525d48c309424cf89a1b54f`、`14a16e7b016967cd396a1e030c217429c41e60b267ecd8d9b03ee85f6df4839f` |
| 全量 `raw.py`、`embeddings.py` | `560d46739a032351d44aa1355490c49345e24b31b1ea66dc68a85ab054282a3b`、`3720341e8a69de2620324820a4de128f98027465bfe7db9f3410d2ee3555eb62` |
| `data/MELD_features_raw1.pkl`，发布参考缓存 | `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` |

历史盲审 24 条中通过 11 条，已接受、可评分的 30 个锚点中 30 个匹配正确。历史 V2 全量有效话语为 Train 4,012/9,989、Validation 445/1,109、Test 1,034/2,610；这些是视觉覆盖率，匹配精度以人工标注子集衡量。背景音乐、笑声、多人重叠和配角限制是明确的观察边界。冻结的镜头检测、身份模板、同步阈值、聚合和缺失逻辑是 LYX 的可执行重建。与 CMERC 原始逐帧产生过程一致的证据目前不足，已发布的缓存仅用于独立参考比较。 [匹配复核](../extractor_reconstruction_v2/formal/MELD_SPEAKER_MATCHING_CORRECTION.md) · [全量视觉覆盖](../extractor_reconstruction_v2/full_generation/V2_SIX_PIPELINE_FINAL_MATRIX.csv)
