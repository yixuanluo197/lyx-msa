# MELD V2 说话人匹配修正

## 结论

固定的 V2 匹配器拒绝了旧审计里两条已知误匹配。复用该审计独立的 24 条 MELD 片段时，V2 接受 11 条，拒绝 13 条，接受结果的 30 个可评分锚点均与人工参考一致。旧策略接受 18 条，其中 2 条含错误匹配。V2 以覆盖率下降换取更少错配。以下结果只说明该批独立片段的说话人匹配质量，整体视觉有效率还取决于检测、跟踪、实际编码输出和角色覆盖。 [旧盲审](../speaker/matching_audit_evidence.json) · [本轮逐话语证据](speaker/matching_audit.json)

## 实现和数据控制

旧匹配器的单轨迹分支在嘴部活动超过门槛时直接通过，缺少角色校验和音画同步门槛。新匹配器从每条 Canonical 话语的原始 MP4 解码同一媒体区间，以 8 FPS 采样视频并从同一时间区间取音频包络。镜头边界由缩小图像的 BGR 帧差和亮度直方图半 L1 距离判定，切换后重建轨迹。轨迹关联复用已校验的 YuNet 五点关键点、框重叠和外观匹配。剪辑全程只有一张活动人脸时，同样检查角色、嘴部活动及音画同步。 [旧分支](../../extractor_reconstruction/visual/extract_visual.py) · [新匹配器](speaker/matcher.py) · [冻结协议](speaker/protocol.json)

每条轨迹均匀取最多 7 帧，使用公开 SFace FP32 模型将五点对齐的人脸映射到冻结身份空间。用目标角色最相似的两个 Train 原型计算分数，与其他已登记角色的最高分比较。至少 60% 的采样帧同时满足目标余弦分数 ≥0.45、角色余量 ≥0.12。嘴部运动用对齐后口部像素变化折减上半脸变化计算，运动门槛为 1.4。同步检查至少使用 4 对相邻帧运动和对数音频包络，搜索 ±1 帧并对非零滞后扣 0.04，最低相关为 0.15。同一镜头内两个通过验证的轨迹相差不足 0.08 时拒绝该镜头。SFace 用于选轨，传给 DenseFace 的是相应轨迹上输出的对齐灰度脸。 [OpenCV SFace 来源](https://raw.githubusercontent.com/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/README.md) · [阈值收据](speaker/frozen_matching.json)

从 Canonical Train 确定性采样 36 条独立话语，每个主要角色 6 条。人工在预测无关的原始图板上标点，只有标点唯一落入一个检测框时才录入该 Anchor。实际登记 33 个 Train Dialogue 的 84 个原型。余弦、角色余量、同步阈值的 18 个组合仅在另外 18 条 Canonical Validation 片段挑选。选择条件依次为没有可评分误接受、尽量多接受匹配正确的片段和锚点、尽量少接受不可评分片段、同分选更严格阈值。角色模板、开发阈值及历史复核片段之间无共享 Dialogue 或原视频哈希。参考点由单人标注，未执行第二位标注者盲审。 [抽样和校验代码](speaker/audit.py) · [抽样清单](speaker/reference_roster.json) · [坐标参考](speaker/reference_points.json)

第一版规则在开发集上使最宽组合接受 8/18 条，正确 18/19 个已评分锚点，所有组合均未达到无误匹配且非空的门槛；镜头检测也未报告切换。核查开发集 `validation-Rachel-02` 的原始第 88 采样帧后，发现人工记录的 x=.534 在脸中心左侧约 26 像素。原始图板第三格左缘 x=704、宽 352，脸中心约 x=918，修正为 x=.608。角色、可见性和 y=.328 一致。镜头门槛亦根据开发集的可见切换区间和连续画面修正。UTC 17:05 写入失败结果，17:08 写入冻结配置，17:09 写入旧盲审复跑结果。旧盲审参考点始终沿用其发布版本。 [首轮开发集候选](speaker/attempt_01_validation_grid.json) · [单点改正依据](speaker/reference_correction.json) · [切换区间](speaker/shot_intervals.json)

## 独立复核和可重复性

覆盖率为通过话语数除以全部话语数。拒绝率为未通过话语数除以全部话语数。严格正确率以至少一个可评分参考锚点的通过话语为分母，每条的全部可评分锚点正确才算正确。已匹配且参考显示目标不可见的锚点计错。通过但没有可评分锚点的话语单列。口型相关受背景音乐、笑声、交叠语音和采样长度影响，此测量只核对身份和位置参考。

| 检查集 | 规则 | 覆盖率 | 拒绝率 | 接受后严格正确 | 接受后锚点正确 | 通过但不可评分 |
|---|---|---:|---:|---:|---:|---:|
| 旧独立 MELD Train | V1 | 10/12 | 2/12 | 8/9 | 24/27 | 1 |
| 旧独立 MELD Train | V2 | 7/12 | 5/12 | 7/7 | 19/19 | 0 |
| 旧独立 MELD Validation | V1 | 8/12 | 4/12 | 6/7 | 16/19 | 1 |
| 旧独立 MELD Validation | V2 | 4/12 | 8/12 | 4/4 | 11/11 | 0 |
| 旧独立 MELD 合计 | V1 | 18/24（75.0%） | 6/24（25.0%） | 14/16 | 40/46 | 2 |
| 旧独立 MELD 合计 | V2 | 11/24（45.8%） | 13/24（54.2%） | 11/11 | 30/30 | 0 |
| 独立于登记的 Validation 开发片段 | V2 | 10/18 | 8/18 | 10/10 | 22/22 | 0 |

被拒绝的 V2 话语中，人工仍看到目标角色的有 Train 4/5 条和 Validation 3/8 条。两条旧误接受都触发 V2 身份拒绝。Train `(713, 0)` 的 Canonical 角色为 Ross，唯一稳定轨迹最近角色为 Rachel，目标减最强竞争者中位余量为 −0.535。Validation `(1076, 9)` 的 Canonical 角色为 Ross，反应镜头中的稳定轨迹最近角色为 Monica，目标余量为 −0.170。冻结匹配所使用的开发集镜头区间命中 6/6 个明确切换，连续画面 6/6 处无错误切换。这 12 个粗区间用于开发验证，统计范围限于上述区间。 [逐话语审计](speaker/matching_audit.json) · [镜头和重复性收据](speaker/raw_repeat_receipt.json)

使用 OpenCV 4.12.0、NumPy 2.2.6，以同一冻结权重和配置两次解码独立的 24 条原始片段。接受/拒绝、镜头边界、轨迹证据及 177 个入选灰度裁剪逐字节一致。独立合成检查覆盖错误角色、有角色但嘴不动、嘴动但音画不同步三个单轨迹拒绝条件，以及黑白切换、连续画面和输入角色键不匹配。 [复现入口](speaker/verify_frozen.py) · [重复验证收据](speaker/raw_repeat_receipt.json)

## 接入状态和缺失原因

冻结匹配器可为 DenseFace 提供有角色、嘴部运动、同步依据的灰度帧。输出同一 `split`、`dialogue_id`、`utterance_id`、`utterance_index` 和输入视频哈希，以及帧索引、轨迹原因和 `missing_reason`。拒绝时返回空帧列表及非空原因。使用模型训练兼容格式前，应统一保留每条话语的 `valid` 与 `missing_reason`；如果适配器需要存放零占位，需将 `valid` 置为 false，并在加载器继续保留这一标志。 `valid=false` 对应视觉观测缺失。当前 CMERC 的 `qmask/umask` 表达说话人和话语位置，`U_v` 接收视觉特征张量。这套输入没有独立的视觉有效掩码，因此训练接入仍需明确消费 `valid` 的策略，并将该修改记录为 LYX 实现。 [CMERC 前向实现](../../model.py) · [匹配 API](speaker/matcher.py) · [既有 V1 对齐存储约定](../../extractor_reconstruction/feature_store.py)

目前登记的六个角色对应 MELD Train 8306/9989 条及 Validation 953/1109 条话语。这是人物登记上限，实际视觉有效率还会低于该上限。其他角色统一返回 `CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES`。建议整批应用以前在新增的独立盲审中估计配角及短话语覆盖率，并事先确定缺失视觉的加载语义。本轮复核使用固定 Train/Validation 清单。独立的 Test 推理入口要求调用方提供全局冻结清单的已知 SHA-256、全部六条链的冻结校验、原始输入清单哈希以及相符的无标签 Canonical Test 话语。本轮用合成行校验入口门槛，实际 Test 输入和标签未读取。 [匹配协议](speaker/protocol.json) · [冻结后推理入口](speaker/inference.py) · [原始清单核验](../../canonical_split/canonical_split_manifest.json)

冻结结果保存在 `features_reconstructed_v2/formal/speaker/run_02/`，SFace 模型在同层 `assets/`。Git 记录代码、固定标注、独立视频哈希、收据和模型摘要。原始视频、原始图板及由 MELD 帧产生的身份模板保留在实验环境。 [文件 SHA-256](speaker/EVIDENCE_SHA256.json)
