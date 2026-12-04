# 说话人匹配与视觉覆盖审计

## MELD 匹配流程

冻结流程从 Canonical 的 `Speaker`、话语键和 MP4 读取每条话语。使用 8 FPS、512×288 等比补边解码，先划分镜头，再由 YuNet 检测人脸及五点。最小脸框为 15 像素、检测置信 0.60、NMS 0.30。DenseFace 使用五点得到的 64×64 灰度对齐图，SFace 独立对齐并计算身份特征。跟踪和嘴部活动在镜头内计算，身份模板来自 Canonical Train 的六个主要角色。16 kHz 音轨能量与嘴部运动在 8 Hz 网格对齐，允许 ±1 个采样帧，要求至少 4 个相关计算点。保留的三项阈值分别为目标身份余弦 ≥0.45、与第二候选的余弦差 ≥0.12、音画相关 ≥0.15。同镜头多条轨迹仍需通过相对同步分数边距。无身份模板、无稳定轨迹、同步或身份无法验证的行保留拒绝原因。镜头检测、六角色模板、阈值及接受帧聚合都是 LYX 前端的工程选择，CMERC 缓存的生成程序未说明这些细节。 [冻结匹配器](../extractor_reconstruction_v2/formal/speaker/matcher.py) · [镜头及轨迹协议](../extractor_reconstruction_v2/formal/speaker/protocol.json) · [前端及 SHA-256](evidence/meld_visual/VALIDATION_RAW_RECEIPT.json)

## MELD 全量覆盖与拒绝原因

| 分母 | Canonical Train | Canonical Validation |
| --- | ---: | ---: |
| 话语数 | 9,989 | 1,109 |
| 检测输入有效且至少一帧出现 YuNet 检测 | 9,951 / 9,988（99.63%） | 1,105 / 1,108（99.73%） |
| 冻结 V2 话语级匹配接受率及有效特征率 | 4,012 / 9,989（40.16%） | 445 / 1,109（40.13%） |
| 冻结 V2 话语级拒绝率 | 5,977 / 9,989（59.84%） | 664 / 1,109（59.87%） |
| CMERC 缓存非零行比例 | 6,582 / 9,989（65.89%） | 1,014 / 1,109（91.43%） |
| 冻结 V2 与官方缓存共同有效行 | 2,786 | 421 |

Train 整体重新运行，共解码 250,216 帧，246,076 帧有检测（98.35%），242,954 帧有完成对齐的人脸（97.10%），共得到 2,933 个镜头切换与 20,991 条稳定轨迹。Validation 解码 27,569 帧，其中 27,103 帧有检测（98.31%），26,716 帧有完成对齐的人脸（96.91%），共得到 307 个镜头切换和 2,325 条稳定轨迹。冻结方案中，Train 和 Validation 的轨迹级目标角色未验证分别为 10,624 次和 1,194 次，音画同步不足分别为 2,403 次和 310 次。官方缓存的非零只说明有存入的浮点向量，官方身份标注与实际轨迹的对应证据未知。 [全量 Train 原视频收据](evidence/meld_visual/TRAIN_RAW_RECEIPT.json) · [全量 Validation 原视频收据](evidence/meld_visual/VALIDATION_RAW_RECEIPT.json) · [原 V2 完整清单](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json) · [同键核验](evidence/meld_visual/SAME_COHORT_RIDGE_DIAGNOSTIC.json)

| 无效原因 | Train 现场重跑 | Validation 现场重跑 |
| --- | ---: | ---: |
| `NO_VERIFIED_SPEAKER_SHOT` | 3,899 | 452 |
| `CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES` | 1,683 | 156 |
| `NO_STABLE_FACE` | 394 | 55 |
| `MISSING_OR_EMPTY_VIDEO` | 1 | 1 |

缺失率以全部话语为分母。没有 Train 身份模板的角色占 Train 16.85%、Validation 14.07%。这 156 条 Validation 中，145 条在官方缓存中非零，仅放宽已知角色阈值无法使其重新进入匹配。452 条未通过说话人镜头验证的话语中，官方缓存非零的有 408 条。已拟合身份模板的六角色中，有效比例从 Monica 的 48/137（35.04%）到 Joey 的 78/149（52.35%）。身份模板覆盖和说话人镜头审核都影响两套特征的覆盖差距。多人场景中的可见性、目标角色和同步仍需分别验证。 [冻结 V2 缺失原因](../extractor_reconstruction_v2/full_generation/V2_MISSING_MODALITY_AUDIT.md) · [Validation 按角色及官方缓存交叉统计](evidence/meld_visual/VALIDATION_COVERAGE_BY_ROLE.json) · [Validation 现场输出](evidence/meld_visual/VALIDATION_EMBEDDING_RECEIPT.json)

## 预测盲审与单因素候选

新一轮初筛按角色、时长分层预选 Train 和 Validation 各 12 条，排除历史 MELD 审查中出现的对话。审查者 Codex 在查看接受状态、分数、轨迹框之前查看等时间间隔的原视频帧联系表，标注可由角色辨识的肉眼可见目标脸中心。判定以可评分接受样本中的所有标注点均落入被接受框为准。审查为单名助手直接目视。未聘请独立人类标注员、未做音轨盲听或全帧标注。点位规则是脸定位的代理验证，结果不能外推成全量匹配准确率。独立历史样本使用既有项目标注，作者身份和双人一致性未独立核实。 [初筛名单](MELD_BLIND_ROSTER.json) · [初筛原始标注](MELD_BLIND_ANNOTATIONS.json) · [历史守门记录](evidence/meld_visual/HISTORICAL_GUARD_RECEIPT.json)

| 目视队列及规则 | 见到 YuNet 检测 | 接受 / 审查 | 通过点位的可评分接受样本 | 命中点位 | 拒绝但至少一处目标可见 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 新 Train，冻结 V2 | 12 / 12 | 6 / 12 | 6 / 6 | 16 / 16 | 5 |
| 新 Validation，冻结 V2 | 12 / 12 | 4 / 12 | 4 / 4 | 9 / 9 | 8 |
| 新 Validation，音画阈值 0.10 | 12 / 12 | 5 / 12 | 5 / 5 | 12 / 12 | 7 |
| 历史 MELD Train/Validation，冻结 V2 | 未汇总 | 11 / 24 | 11 / 11 | 30 / 30 | 未汇总 |
| 历史 MELD Train/Validation，音画阈值 0.10 | 未汇总 | 12 / 24 | 12 / 12 | 33 / 33 | 未汇总 |

对比身份差阈值 0.12→0.05 与有限音画相关阈值 0.15→0.10。其余模板、裁剪、阈值、权重及 Canonical 样本保持一致。两条候选全量 Validation 各接受 451/1,109（40.67%）与 500/1,109（45.09%）。仅作覆盖审计的 Train 分别为 4,057/9,989（40.61%）与 4,428/9,989（44.33%）。身份差候选在新旧可视锚点初筛中均没有增加通过样本。音画候选的新增接受涵盖六个角色，在初筛中有一条新增正确定位，进入新增样本确认审查。 [候选和指标逐条收据](evidence/meld_visual/MATCHER_SELECTION_RECEIPT.json) · [全量 Validation 候选接受率](evidence/meld_visual/VALIDATION_COVERAGE_BY_ROLE.json)

确认审查另取 18 条 Validation，其中 12 条为音画候选新增接受、6 条由双方共同接受。审查联系表仅显示同一角色的匿名序号和原视频帧，隐去所属分层与候选状态，首次标注固定后才按实际接受框评分。原有接受组 6/6、16/16 点位命中，新增组 11/12、30/31 点位命中。新增组 `1067/5` 的 Monica 有一个中心点落在框左边约 6 像素。审查者评分后查看覆盖框发现框覆盖 Monica 的同一张脸，画面右侧是 Chandler，属于点位定位不一致，未证实错用演员。预设门槛要求至少六条可评分新增接受样本且无点位失败，故保留 V2 0.15。这次确认也无法评价全部 55 条候选新增接受。 [确认审查名单](MELD_BLIND_CONFIRMATION_ROSTER.json) · [确认原始标注](MELD_BLIND_CONFIRMATION_ANNOTATIONS.json) · [逐例得分](evidence/meld_visual/BLIND_CONFIRMATION_RESULT.json) · [差异坐标](evidence/meld_visual/REVIEWED_ANCHOR_DISAGREEMENT.json)

Train 和 Validation 全量重跑，与历史缓存逐条核对 9,989 和 1,109 个键、原视频摘要、监督掩码、视觉有效性和拒绝原因，全部一致。正式对照继续使用已冻结的原视频生成产物。当前选择及上述审查均未使用 Test。 [Train 等价性](evidence/meld_visual/TRAIN_HISTORICAL_PARITY.json) · [Validation 等价性](evidence/meld_visual/VALIDATION_HISTORICAL_PARITY.json) · [正式原始视频复现](MELD_DENSEFACE_342_RECONSTRUCTION.md)

## IEMOCAP 双栏目标演员

原始 AVI 的时间窗和 8 FPS 帧网格保持固定。根据话语角色和中心接缝选栏，YuNet 跟踪仅接收同一目标栏的五点几何候选。新 DenseFace 对通过对齐的直接检测帧编码，插值帧单独留证。Validation 的 22,155 个采样帧中，22,076 帧有检测，19,608 帧被接受为直接目标观察。647 条话语中 602 条产生有效视觉向量（93.04%），23 条因目标轨迹证据不足拒绝，22 条因同栏多脸轨迹难以可靠归属拒绝。对应官方非零特征为 645/647。 [原始 AVI 和 Validation 核验](IEMOCAP_DENSEFACE_342_RECONSTRUCTION.md)

Train 的 191,324 个采样帧中，191,146 帧有检测，175,345 帧获直接接受。5,163 条话语中 4,887 条视觉有效（94.65%），197 条目标轨迹证据不足，76 条候选轨迹歧义，3 条没有合格目标脸。官方缓存 5,144 条非零。覆盖差异对应的主要拒绝类是目标轨迹可靠性。 [完整 Train 证据](evidence/iemocap_visual/TRAIN_RAW_RECEIPT.json)

用原 AVI 和固定帧摘要重新连接历史冻结的独立盲审坐标，实际运行新 64×64 前端。84 个目标可见帧中直接接受 81 个（Train 47/48，Validation 34/36），81 个接受帧均命中参考人物。65 个裁剪保留完整近似脸框，81 个均保留额头、眼睛和嘴部参考点。接受率与接受样本匹配准确度使用各自分母。该组参考由既有目标可见锚点组成，目标不可见时的误接受率未知。 [封存参考](../extractor_reconstruction_v2/iemocap_face_crop/blind_face_reference.json) · [老方案盲审取样](../extractor_reconstruction_v2/iemocap_face_crop/FACE_CROP_QUALITY_AUDIT.md) · [本轮 64 像素复跑证据](IEMOCAP_DENSEFACE_342_RECONSTRUCTION.md)
