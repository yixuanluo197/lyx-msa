# MELD 说话人模板扩展审计

**PRIMARY_MODEL=CMERC · PENDING_HUMAN_REVIEW**

将冻结的 MELD Validation 视觉分片与已签名的 Canonical Train/Validation 输入清单按 Dialogue ID、Utterance ID 和话语索引核对。1,109 条 Validation 话语中，156 条因缺少角色模板被拒绝，涉及 41 个说话人标签。缺模原因来自冻结视觉分片。

## 候选来源与准入

- Validation 只用于确定优先审核的角色。所有参考片段来自 Canonical Train。每个角色按固定哈希顺序抽取最多 8 个 Train Dialogue，每个 Dialogue 最多检查 2 条至少 2 秒的片段。
- 候选沿用冻结的 YuNet、SFace、FFmpeg、镜头切分、跟踪、嘴部运动阈值和 0.15 音画同步阈值。排除同镜头有多个无法区分的发声候选，以及被原六角色规则高置信接受的人脸。每个角色最多提交 4 个不同 Dialogue、不同原始视频 SHA-256 的候选。
- `All`、`Ross and Rachel` 等群体标签及 `Woman`、`Guy` 等泛称缺少唯一且稳定的角色身份，因此不进入模板候选。相同角色在不同片段可能由不同演员扮演，角色标签和自动筛选分数仅用于提名。
- 两名独立审核者须一致确认角色身份、目标演员实际发声及轨迹质量。同一演员至少要有两个不同 Train Dialogue 的一致证据。历史两套 MELD 点位参考仅覆盖原六角色。较早的 V2 40 条审查由助手逐帧处理，缺少第二位标注员。

## 执行结果

共扫描 110 段 Train 视频。56 段具有可送审的单一候选轨迹，14 段与原有六角色模板发生冲突，40 段未找到可消歧的音画同步轨迹。按不同 Dialogue 和媒体 SHA-256 去重后，备审 39 段，涉及 16 个角色。其中 13 个角色有至少两个不同 Dialogue 的候选，对应 77 条 Validation 缺模板话语。

| 角色 | Validation 缺模板话语 | 备审 Train 视频 | 状态 |
|---|---:|---:|---|
| Frank | 17 | 3 | PENDING_HUMAN_REVIEW |
| Carol | 13 | 4 | PENDING_HUMAN_REVIEW |
| Susan | 10 | 2 | PENDING_HUMAN_REVIEW |
| Dr. Long | 8 | 2 | PENDING_HUMAN_REVIEW |
| Joanna | 7 | 3 | PENDING_HUMAN_REVIEW |
| Tag | 7 | 4 | PENDING_HUMAN_REVIEW |
| Bob | 5 | 2 | PENDING_HUMAN_REVIEW |
| Janine | 4 | 2 | PENDING_HUMAN_REVIEW |
| Cliff | 2 | 2 | PENDING_HUMAN_REVIEW |
| Carl | 1 | 2 | PENDING_HUMAN_REVIEW |
| Elizabeth | 1 | 4 | PENDING_HUMAN_REVIEW |
| Mark | 1 | 2 | PENDING_HUMAN_REVIEW |
| Mrs. Geller | 1 | 4 | PENDING_HUMAN_REVIEW |

余下 79 条 Validation 缺模板话语对应的角色分三种情况。32 条的 13 个标签是泛称或群体角色，41 条的 11 个角色缺少两个符合时长与路径条件的 Train Dialogue，6 条的 4 个角色缺少来自两个 Dialogue 的合格候选。最后一类涉及 Kate、Ursula、Charlie 和 Mrs. Green，其中三人各有一个备审来源。77 条为待审角色涉及的话语数，实际新增覆盖仍须通过新模板匹配和 Validation 验收。

## V1 与原六角色

本轮获准新增模板为 **0**。原有 Chandler、Joey、Monica、Phoebe、Rachel、Ross 模板原样保留，SHA-256 为 `c37a4651d545b1d1680e8f8c57f89d896d0d14a16412eb4ae29ffe17dce4988b`。V1 尚待身份审核，新增模板可能缩小旧角色与最近竞争角色的相似度差。任何后续 V1 覆盖主张须以独立 Validation 盲审和原六角色接受转移核验为依据。

## 本地复核

私有运行目录 `templates/TRAIN_TEMPLATE_HUMAN_REVIEW.zip` 为 63,599,275 字节。两份审核 CSV 对应独立审核者，配套原声片段和候选人脸接触图。审核页提供目标角色和候选位置。模型预测、自动评分及接受状态从两份审核 CSV 及媒体中排除。审计回执独立保存 Train 来源、每份媒体 SHA-256、候选拒绝原因和冻结资产哈希。逐一核验了 39 段审核视频与原 Train 视频的 SHA-256，以及 ZIP 内全部文件的哈希。

固定来源为 [V2 匹配器与协议](../../extractor_reconstruction_v2/formal/speaker/protocol.json)、[冻结提取器清单](../../extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json)、[Validation 视觉分片清单](../../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json)、[历史点位参考](../../audio_visual_reconstruction/MELD_BLIND_ANNOTATIONS.json)、[历史确认审查](../../audio_visual_reconstruction/MELD_BLIND_CONFIRMATION_ANNOTATIONS.json)及 [V2 说话人匹配报告](../../extractor_reconstruction_v2/SPEAKER_MATCHING_V2.md)。
