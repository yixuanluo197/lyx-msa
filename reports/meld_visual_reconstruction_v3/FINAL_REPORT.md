# MELD 视觉重建 V3：实际 ASD 与技术覆盖审计

`Train/Validation only candidate scope` · `PENDING_HUMAN_REVIEW`

本轮比较 original、sync010、TalkNet、Light-ASD 与组合选择。报告以实际方法执行状态、可追溯权重与源代码、技术接受和人工审核证据分别说明完成度；没有人工标注时不把接受数解释为匹配正确数。

## 当前结果

- train：从 original 4012/9989 到努力目标 7992/9989，在不丢失原接受样本时至少需新增 3980 条，即 5977 条原拒绝中的 66.59%。

- train combined：技术接受 7097/9989（71.05%）；新增 3085、丢失 0，保留原接受 4012 条，保留率 100.00%。原样本保留来自策略，不是新增匹配证据。

  combined 距努力目标仍缺 895 条；本轮没有达到该 split 的技术数量目标。

  最强标准 frontend 单 ASD 为 talknet，接受 6097/9989；combined 与其技术接受数相差 +1000 条。差值同时包含保留旧特征、改进 frontend 和组合/对话链接路由的作用，不能归因于单一 ASD 模型或视为正确匹配增量。

  总量差 +1000 条分解为保留原有效样本差 +987 条与原失败新增接受差 +13 条。因此总量增加不能直接解释为复杂路由获得大量额外独立恢复；还需分路由贡献及人工匹配审计。

  事后简化假设“V0 原接受保留 + talknet 新接受”的并集为 7084/9989（70.92%）。该数值仅作事后描述和下轮预注册待验假设，不是本轮新增正式方法或特征导出，也不代表更高匹配准确率；不能据确认结果重新挑选方案。

  旧 official-AND 口径的代数覆盖上限为 official_valid 6582/9989（65.89%）：任意 rebuilt mask 与 official 的交集均不可能超过此数。这是 mask 定义的上限，不是真实恢复性的上限。

  combined 旧共同 mask 实际接受 4858/9989（48.63%），与独立新 mask 分开评价。

  official_valid 比数量目标少 1410 条，旧交集口径即使 rebuilt 全部接受也达不到该目标。

- validation：从 original 445/1109 到努力目标 888/1109，在不丢失原接受样本时至少需新增 443 条，即 664 条原拒绝中的 66.72%。

- validation combined：技术接受 788/1109（71.06%）；新增 343、丢失 0，保留原接受 445 条，保留率 100.00%。原样本保留来自策略，不是新增匹配证据。

  combined 距努力目标仍缺 100 条；本轮没有达到该 split 的技术数量目标。

  最强标准 frontend 单 ASD 为 talknet，接受 682/1109；combined 与其技术接受数相差 +106 条。差值同时包含保留旧特征、改进 frontend 和组合/对话链接路由的作用，不能归因于单一 ASD 模型或视为正确匹配增量。

  总量差 +106 条分解为保留原有效样本差 +112 条与原失败新增接受差 -6 条。因此总量增加不能直接解释为复杂路由获得大量额外独立恢复；还需分路由贡献及人工匹配审计。

  combined 没有比该单 ASD 新增接受更多原失败样本；保留原有效样本的策略收益须与新增恢复分开解释。

  事后简化假设“V0 原接受保留 + talknet 新接受”的并集为 794/1109（71.60%）。该数值仅作事后描述和下轮预注册待验假设，不是本轮新增正式方法或特征导出，也不代表更高匹配准确率；不能据确认结果重新挑选方案。

  旧 official-AND 口径的代数覆盖上限为 official_valid 1014/1109（91.43%）：任意 rebuilt mask 与 official 的交集均不可能超过此数。这是 mask 定义的上限，不是真实恢复性的上限。

  combined 旧共同 mask 实际接受 741/1109（66.82%），与独立新 mask 分开评价。

Validation 原拒绝类别的实际技术恢复如下；每行分母是该原拒绝类别，不等于真实不可见或不可恢复数：

| 原拒绝类别 | 原失败数 | combined 技术恢复 | 仍拒绝 | 恢复率 |
| --- | --- | --- | --- | --- |
| NO_VERIFIED_SPEAKER_SHOT | 452 | 237 | 215 | 52.43% |
| CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | 156 | 95 | 61 | 60.90% |
| NO_STABLE_FACE | 55 | 11 | 44 | 20.00% |
| MISSING_OR_EMPTY_VIDEO | 1 | 0 | 1 | 0.00% |

这些结果描述当前规则的技术接受，不估计匹配正确性。人工真值为零时，即使技术数量提高，仍保持 PENDING_HUMAN_REVIEW，可靠覆盖和真实可恢复上限未知。

努力目标为 Train 7992/9989、Validation 888/1109。目标用于衡量重建进展，不能通过放宽质量标准、把拒绝样本机械纳入或改写匹配事实来达成。达到技术数量目标也不等于达到可靠覆盖目标。

## 方法与固定处理边界

| 方法 | 模型/实现 | 状态 | 实际处理 clips | 技术接受/备注 |
| --- | --- | --- | --- | --- |
| original | Frozen V0 YuNet/SFace identity and AV synchrony matcher | completed | 11098 | Technical acceptance only; not verified matching accuracy |
| sync010 | Frozen V0 matcher with minimum AV correlation 0.10 | completed | 11098 | Technical acceptance only; not verified matching accuracy |
| talknet | TalkNet frozen pretrained active-speaker model | completed | 11098 | Technical acceptance only; not verified matching accuracy |
| light_asd | Light-ASD frozen pretrained active-speaker model | completed | 11098 | Technical acceptance only; not verified matching accuracy |
| combined | Two-model agreement, improved frontend, declared anonymous dialogue links and retained V0 features | completed | 11098 | Technical acceptance only; not verified matching accuracy |

完整预处理、源码/权重哈希和执行状态保留在 METHOD_COMPARISON.csv 与 VISUAL_FEATURE_MANIFEST.json。固定 DenseFace 输出维度为 342，不重新训练；ASD 采用 16 kHz 音频和 25 fps 视频，TalkNet/Light-ASD 沿用记录的官方 AVA 权重。资产可用、模型下载、实际执行与成功产出是不同状态，模型未实际运行不能按成功方法报告。

官方实现和预训练模型分别来自 [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) 与 [Light-ASD](https://github.com/Junhua-Liao/Light-ASD)。两项目说明其对应 AVA 预训练权重来源。本轮实际使用的 commit、权重文件及 SHA-256 以来源清单为准，不能用项目网站存在替代下载/运行核验。两种 ASD 都使用 AVA 预训练权重，共享训练域使错误可能相关；双模型 agreement 不等于两个独立人工确认，也不是正确率。

[MELD 官方来源](https://github.com/declare-lab/MELD)说明其素材来自 Friends；[AVA 官方来源](https://research.google.com/ava/)说明 ActiveSpeaker 使用 AVA v1.0 视频，AVA 源素材为电影片段。这一区别不能代替穷尽的内容和身份去重。本轮未完成源素材/角色身份的穷尽交叉核查，不声称 AVA 与 MELD 零重叠或训练来源独立；潜在来源重叠仍是限制，也不能把尚未证实的风险写成已确认污染。

## 覆盖比较：旧共同 mask 与独立新 mask

| Split | 方法 | 全部话语 | 独立技术接受 | 独立覆盖率 | 旧共同 mask 接受 | 旧共同覆盖率 | 新增 | 丢失 | 保留原接受 | 保留率 | official-zero 新接受 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | original | 9989 | 4012 | 40.16% | 2786 | 27.89% | 0 | 0 | 4012 | 100.00% | 0 |
| train | sync010 | 9989 | 4428 | 44.33% | 3097 | 31.00% | 417 | 1 | 4011 | 99.98% | 106 |
| train | talknet | 9989 | 6097 | 61.04% | 4195 | 42.00% | 3072 | 987 | 3025 | 75.40% | 998 |
| train | light_asd | 9989 | 5949 | 59.56% | 4089 | 40.94% | 3008 | 1071 | 2941 | 73.31% | 978 |
| train | combined | 9989 | 7097 | 71.05% | 4858 | 48.63% | 3085 | 0 | 4012 | 100.00% | 1013 |
| validation | original | 1109 | 445 | 40.13% | 421 | 37.96% | 0 | 0 | 445 | 100.00% | 0 |
| validation | sync010 | 1109 | 500 | 45.09% | 473 | 42.65% | 55 | 0 | 445 | 100.00% | 3 |
| validation | talknet | 1109 | 682 | 61.50% | 646 | 58.25% | 349 | 112 | 333 | 74.83% | 20 |
| validation | light_asd | 1109 | 675 | 60.87% | 640 | 57.71% | 338 | 108 | 337 | 75.73% | 21 |
| validation | combined | 1109 | 788 | 71.06% | 741 | 66.82% | 343 | 0 | 445 | 100.00% | 23 |

combined 中原接受样本 100% 保留若成立，来自 retain_original_features 的构造策略：沿用已有 V0 特征，并非通过 ASD 或人工重新认证原匹配。保留率不代表 100% 正确率，也不为当前媒体可用性作担保。

独立新 mask 描述每个方法自己的接受队列。旧共同 mask 保持原官方有效性与重建有效性的交集口径，不能把旧交集与新队列的绝对指标当作同样本比较。official 为零而新方法接受的样本单列，并不因被接受就自动视为恢复正确。

Dialogue development/confirmation 分组独立的是本轮候选规则开发、冻结确认与盲审；确认组不反过来重选阈值。旧角色模板沿用既有冻结 Train 资产，本轮没有重建它们，不能把 Train confirmation 称为对所有历史身份模板完全未见。各方法分层计数保留在覆盖 CSV，缺失分层不从总数推算。

target 模板缺失时，当前 frontend 只能提供 ASD 活跃度和轨迹线索，没有目标的正向身份确认；强已知竞争者冲突 guard 需要 target 模板存在才能计算目标与竞争者差值，不能将其视为无模板样本的身份保证。因此新增队列可能包含正在说话的他人，必须在人工审阅中特别分层。

## 标准与改进 frontend 的观测诊断

| Split | 已记录 frontend | 检测到脸 | 任意可用轨迹 | 标准轨迹 | 改进轨迹 | 原拒绝但有轨迹 | 当前缺媒体 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 9988 | 9957 | 9856 | 9749 | 3382 | 5844 | 1 |
| validation | 1108 | 1105 | 1090 | 1074 | 361 | 645 | 1 |

标准与改进 frontend 的检测分辨率、抽帧间隔和轨迹关联规则以冻结 PROTOCOL.json 为准。有轨迹不等于目标说话人匹配正确；改进 frontend 与组合路由若同时改变，技术覆盖差不能归因于某一个组件。这些是观测数量对比，不是人脸匹配准确率。

## 原失败的恢复与未解决项

| Split | 方法 | 原拒绝原因 | 新状态/原因 | 原失败数 | 技术恢复数 |
| --- | --- | --- | --- | --- | --- |
| train | original | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 1683 | 0 |
| train | original | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| train | original | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 394 | 0 |
| train | original | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 3899 | 0 |
| train | sync010 | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 1683 | 0 |
| train | sync010 | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| train | sync010 | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 394 | 0 |
| train | sync010 | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 3899 | 417 |
| train | talknet | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 1683 | 1025 |
| train | talknet | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| train | talknet | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 394 | 38 |
| train | talknet | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 3899 | 2009 |
| train | light_asd | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 1683 | 992 |
| train | light_asd | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| train | light_asd | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 394 | 40 |
| train | light_asd | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 3899 | 1976 |
| train | combined | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 1683 | 995 |
| train | combined | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| train | combined | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 394 | 54 |
| train | combined | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 3899 | 2036 |
| validation | original | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 156 | 0 |
| validation | original | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| validation | original | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 55 | 0 |
| validation | original | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 452 | 0 |
| validation | sync010 | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 156 | 0 |
| validation | sync010 | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| validation | sync010 | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 55 | 0 |
| validation | sync010 | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 452 | 55 |
| validation | talknet | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 156 | 100 |
| validation | talknet | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| validation | talknet | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 55 | 11 |
| validation | talknet | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 452 | 238 |
| validation | light_asd | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 156 | 97 |
| validation | light_asd | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| validation | light_asd | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 55 | 10 |
| validation | light_asd | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 452 | 231 |
| validation | combined | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | ALL_TECHNICAL_OUTCOMES | 156 | 95 |
| validation | combined | MISSING_OR_EMPTY_VIDEO | ALL_TECHNICAL_OUTCOMES | 1 | 0 |
| validation | combined | NO_STABLE_FACE | ALL_TECHNICAL_OUTCOMES | 55 | 11 |
| validation | combined | NO_VERIFIED_SPEAKER_SHOT | ALL_TECHNICAL_OUTCOMES | 452 | 237 |

### 恢复与未恢复的技术子原因

| Split | 方法 | 原拒绝原因 | 重新接受子原因 | 仍拒绝子原因 | 当前缺媒体数 | 真实不可恢复数 |
| --- | --- | --- | --- | --- | --- | --- |
| train | original | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {} | {"CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES": 1683} | 0 | 未估计 |
| train | original | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_OR_EMPTY_VIDEO": 1} | 1 | 未估计 |
| train | original | NO_STABLE_FACE | {} | {"NO_STABLE_FACE": 394} | 0 | 未估计 |
| train | original | NO_VERIFIED_SPEAKER_SHOT | {} | {"NO_VERIFIED_SPEAKER_SHOT": 3899} | 0 | 未估计 |
| train | sync010 | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {} | {"CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES": 1683} | 0 | 未估计 |
| train | sync010 | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_OR_EMPTY_VIDEO": 1} | 1 | 未估计 |
| train | sync010 | NO_STABLE_FACE | {} | {"NO_STABLE_FACE": 394} | 0 | 未估计 |
| train | sync010 | NO_VERIFIED_SPEAKER_SHOT | {"TECHNICALLY_ACCEPTED": 417} | {"NO_VERIFIED_SPEAKER_SHOT": 3482} | 0 | 未估计 |
| train | talknet | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ASD_ACTIVE_TRACK": 1025} | {"CROSS_SHOT_IDENTITY_AMBIGUOUS": 58, "INSUFFICIENT_ACTIVE_FRACTION": 11, "MULTIPLE_SPEAKERS_AMBIGUOUS": 29, "NO_CONFIDENT_ACTIVE_SPEAKER": 532, "NO_STABLE_TRACK": 28} | 0 | 未估计 |
| train | talknet | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| train | talknet | NO_STABLE_FACE | {"ASD_ACTIVE_TRACK": 38} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 6, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 1, "INSUFFICIENT_ACTIVE_FRACTION": 1, "MULTIPLE_SPEAKERS_AMBIGUOUS": 9, "NO_CONFIDENT_ACTIVE_SPEAKER": 143, "NO_STABLE_TRACK": 196} | 0 | 未估计 |
| train | talknet | NO_VERIFIED_SPEAKER_SHOT | {"ASD_ACTIVE_TRACK": 2009} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 359, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 36, "INSUFFICIENT_ACTIVE_FRACTION": 44, "MULTIPLE_SPEAKERS_AMBIGUOUS": 55, "NO_CONFIDENT_ACTIVE_SPEAKER": 1381, "NO_STABLE_TRACK": 15} | 0 | 未估计 |
| train | light_asd | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ASD_ACTIVE_TRACK": 992} | {"CROSS_SHOT_IDENTITY_AMBIGUOUS": 57, "INSUFFICIENT_ACTIVE_FRACTION": 10, "MULTIPLE_SPEAKERS_AMBIGUOUS": 62, "NO_CONFIDENT_ACTIVE_SPEAKER": 534, "NO_STABLE_TRACK": 28} | 0 | 未估计 |
| train | light_asd | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| train | light_asd | NO_STABLE_FACE | {"ASD_ACTIVE_TRACK": 40} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 9, "INSUFFICIENT_ACTIVE_FRACTION": 1, "MULTIPLE_SPEAKERS_AMBIGUOUS": 13, "NO_CONFIDENT_ACTIVE_SPEAKER": 135, "NO_STABLE_TRACK": 196} | 0 | 未估计 |
| train | light_asd | NO_VERIFIED_SPEAKER_SHOT | {"ASD_ACTIVE_TRACK": 1976} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 319, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 35, "INSUFFICIENT_ACTIVE_FRACTION": 21, "MULTIPLE_SPEAKERS_AMBIGUOUS": 127, "NO_CONFIDENT_ACTIVE_SPEAKER": 1406, "NO_STABLE_TRACK": 15} | 0 | 未估计 |
| train | combined | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ANONYMOUS_DIALOGUE_ASD_LINK": 61, "ASD_CONSENSUS": 934} | {"ASD_MODELS_DISAGREE": 4, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 21, "INCOMPLETE_MODEL_CONSENSUS": 66, "INSUFFICIENT_ACTIVE_FRACTION": 67, "MULTIPLE_SPEAKERS_AMBIGUOUS": 42, "NO_CONFIDENT_ACTIVE_SPEAKER": 473, "NO_STABLE_TRACK": 15} | 0 | 未估计 |
| train | combined | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| train | combined | NO_STABLE_FACE | {"ANONYMOUS_DIALOGUE_ASD_LINK": 9, "ASD_CONSENSUS": 45} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 11, "ASD_MODELS_DISAGREE": 1, "INCOMPLETE_MODEL_CONSENSUS": 8, "INSUFFICIENT_ACTIVE_FRACTION": 3, "MULTIPLE_SPEAKERS_AMBIGUOUS": 15, "NO_CONFIDENT_ACTIVE_SPEAKER": 185, "NO_STABLE_TRACK": 117} | 0 | 未估计 |
| train | combined | NO_VERIFIED_SPEAKER_SHOT | {"ANONYMOUS_DIALOGUE_ASD_LINK": 209, "ASD_CONSENSUS": 1827} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 277, "ASD_MODELS_DISAGREE": 2, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 9, "INCOMPLETE_MODEL_CONSENSUS": 129, "INSUFFICIENT_ACTIVE_FRACTION": 126, "MULTIPLE_SPEAKERS_AMBIGUOUS": 95, "NO_CONFIDENT_ACTIVE_SPEAKER": 1225} | 0 | 未估计 |
| validation | original | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {} | {"CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES": 156} | 0 | 未估计 |
| validation | original | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_OR_EMPTY_VIDEO": 1} | 1 | 未估计 |
| validation | original | NO_STABLE_FACE | {} | {"NO_STABLE_FACE": 55} | 0 | 未估计 |
| validation | original | NO_VERIFIED_SPEAKER_SHOT | {} | {"NO_VERIFIED_SPEAKER_SHOT": 452} | 0 | 未估计 |
| validation | sync010 | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {} | {"CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES": 156} | 0 | 未估计 |
| validation | sync010 | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_OR_EMPTY_VIDEO": 1} | 1 | 未估计 |
| validation | sync010 | NO_STABLE_FACE | {} | {"NO_STABLE_FACE": 55} | 0 | 未估计 |
| validation | sync010 | NO_VERIFIED_SPEAKER_SHOT | {"TECHNICALLY_ACCEPTED": 55} | {"NO_VERIFIED_SPEAKER_SHOT": 397} | 0 | 未估计 |
| validation | talknet | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ASD_ACTIVE_TRACK": 100} | {"CROSS_SHOT_IDENTITY_AMBIGUOUS": 2, "MULTIPLE_SPEAKERS_AMBIGUOUS": 2, "NO_CONFIDENT_ACTIVE_SPEAKER": 48, "NO_STABLE_TRACK": 4} | 0 | 未估计 |
| validation | talknet | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| validation | talknet | NO_STABLE_FACE | {"ASD_ACTIVE_TRACK": 11} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 1, "MULTIPLE_SPEAKERS_AMBIGUOUS": 1, "NO_CONFIDENT_ACTIVE_SPEAKER": 13, "NO_STABLE_TRACK": 29} | 0 | 未估计 |
| validation | talknet | NO_VERIFIED_SPEAKER_SHOT | {"ASD_ACTIVE_TRACK": 238} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 34, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 5, "INSUFFICIENT_ACTIVE_FRACTION": 4, "MULTIPLE_SPEAKERS_AMBIGUOUS": 8, "NO_CONFIDENT_ACTIVE_SPEAKER": 162, "NO_STABLE_TRACK": 1} | 0 | 未估计 |
| validation | light_asd | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ASD_ACTIVE_TRACK": 97} | {"CROSS_SHOT_IDENTITY_AMBIGUOUS": 4, "MULTIPLE_SPEAKERS_AMBIGUOUS": 3, "NO_CONFIDENT_ACTIVE_SPEAKER": 48, "NO_STABLE_TRACK": 4} | 0 | 未估计 |
| validation | light_asd | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| validation | light_asd | NO_STABLE_FACE | {"ASD_ACTIVE_TRACK": 10} | {"MULTIPLE_SPEAKERS_AMBIGUOUS": 2, "NO_CONFIDENT_ACTIVE_SPEAKER": 14, "NO_STABLE_TRACK": 29} | 0 | 未估计 |
| validation | light_asd | NO_VERIFIED_SPEAKER_SHOT | {"ASD_ACTIVE_TRACK": 231} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 35, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 7, "INSUFFICIENT_ACTIVE_FRACTION": 5, "MULTIPLE_SPEAKERS_AMBIGUOUS": 15, "NO_CONFIDENT_ACTIVE_SPEAKER": 158, "NO_STABLE_TRACK": 1} | 0 | 未估计 |
| validation | combined | CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES | {"ANONYMOUS_DIALOGUE_ASD_LINK": 6, "ASD_CONSENSUS": 89} | {"CROSS_SHOT_IDENTITY_AMBIGUOUS": 1, "INCOMPLETE_MODEL_CONSENSUS": 4, "INSUFFICIENT_ACTIVE_FRACTION": 6, "MULTIPLE_SPEAKERS_AMBIGUOUS": 5, "NO_CONFIDENT_ACTIVE_SPEAKER": 42, "NO_STABLE_TRACK": 3} | 0 | 未估计 |
| validation | combined | MISSING_OR_EMPTY_VIDEO | {} | {"MISSING_VIDEO": 1} | 1 | 未估计 |
| validation | combined | NO_STABLE_FACE | {"ANONYMOUS_DIALOGUE_ASD_LINK": 2, "ASD_CONSENSUS": 9} | {"INCOMPLETE_MODEL_CONSENSUS": 1, "MULTIPLE_SPEAKERS_AMBIGUOUS": 1, "NO_CONFIDENT_ACTIVE_SPEAKER": 27, "NO_STABLE_TRACK": 15} | 0 | 未估计 |
| validation | combined | NO_VERIFIED_SPEAKER_SHOT | {"ANONYMOUS_DIALOGUE_ASD_LINK": 25, "ASD_CONSENSUS": 212} | {"ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 28, "CROSS_SHOT_IDENTITY_AMBIGUOUS": 1, "INCOMPLETE_MODEL_CONSENSUS": 22, "INSUFFICIENT_ACTIVE_FRACTION": 13, "MULTIPLE_SPEAKERS_AMBIGUOUS": 11, "NO_CONFIDENT_ACTIVE_SPEAKER": 140} | 0 | 未估计 |

子原因按技术流程分类，真实不可恢复数缺失保持未估计；不把所有拒绝类别合并为不可恢复事实。

### 诊断原因的归一化说明

部分 combined 拒绝条目的 worker 末次原因是 ASD_ACTIVE_TRACK；这表示局部单模型/shot 条件通过，不表示最终 accepted=True。汇总副本把此类拒绝原因归一为 INCOMPLETE_MODEL_CONSENSUS，保留原 worker 原因与每模型/shot 决策，且不改变接受布尔值或私有原缓存。

```json
{
  "corrected_counts": {
    "train": 246,
    "validation": 31
  },
  "numerical_acceptance_or_selection_changed": false,
  "preserved_decision_failure_reasons": {
    "ACTIVE_FACE_CONFLICTS_WITH_KNOWN_TARGET": 19,
    "ASD_MODELS_DISAGREE": 1,
    "INSUFFICIENT_ACTIVE_FRACTION": 45,
    "MULTIPLE_SPEAKERS_AMBIGUOUS": 27,
    "NO_CONFIDENT_ACTIVE_SPEAKER": 243
  },
  "rule": "Rejected combined cases whose final worker reason was ASD_ACTIVE_TRACK are labeled INCOMPLETE_MODEL_CONSENSUS; worker_reported_reason and all per-shot/model decisions are preserved"
}
```

## 已有 Validation 诊断子集：同步与身份细分

复用已签名的 81 例历史 Validation 诊断，来自 1109 条完整队列中的选定子集；其中包括 55 例旧 V2 新增、2 例已接受样本的裁剪改变及其余盲审对照。选择依赖旧方法结果和审核分层，不是随机或完整队列；不能将该子集的同步、恢复、一致性或质量比例外推到全部 Validation。本轮未重新运行旧 matcher，原始档案与来源哈希见 VISUAL_FEATURE_MANIFEST.json。

| 旧 V0 接受 | 旧 V2 接受 | 新 combined 接受 | 子集话语数 |
| --- | --- | --- | --- |
| False | False | False | 3 |
| False | False | True | 9 |
| False | True | False | 10 |
| False | True | True | 45 |
| True | True | True | 14 |

| 旧 arm | 旧轨迹决策 | 新 combined 接受 | 轨迹数 | 涉及话语 | 旧 sync 中位数 | sync<.10 | .10≤sync<.15 | sync≥.15 | sync未定义 | target cosine中位数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | ACCEPTED | True | 15 | 14 | 0.404 | 0 | 0 | 15 | 0 | 0.638 |
| v0 | INSUFFICIENT_AUDIOVISUAL_SYNC | False | 10 | 10 | 0.121 | 0 | 10 | 0 | 0 | 0.596 |
| v0 | INSUFFICIENT_AUDIOVISUAL_SYNC | True | 52 | 50 | 0.126 | 5 | 47 | 0 | 0 | 0.631 |
| v0 | ROLE_MOTION_AND_SYNC_VERIFIED | True | 1 | 1 | 0.294 | 0 | 0 | 1 | 0 | 0.571 |
| v0 | ROLE_NOT_VERIFIED | False | 9 | 7 | 0.138 | 4 | 1 | 4 | 0 | 0.203 |
| v0 | ROLE_NOT_VERIFIED | True | 65 | 30 | 0.261 | 17 | 4 | 42 | 2 | 0.205 |
| v2 | ACCEPTED | False | 10 | 10 | 0.121 | 0 | 10 | 0 | 0 | 0.596 |
| v2 | ACCEPTED | True | 62 | 59 | 0.133 | 0 | 47 | 15 | 0 | 0.636 |
| v2 | INSUFFICIENT_AUDIOVISUAL_SYNC | True | 5 | 5 | -0.006 | 5 | 0 | 0 | 0 | 0.610 |
| v2 | ROLE_MOTION_AND_SYNC_VERIFIED | True | 1 | 1 | 0.294 | 0 | 0 | 1 | 0 | 0.571 |
| v2 | ROLE_NOT_VERIFIED | False | 9 | 7 | 0.138 | 4 | 1 | 4 | 0 | 0.203 |
| v2 | ROLE_NOT_VERIFIED | True | 65 | 30 | 0.261 | 17 | 4 | 42 | 2 | 0.205 |

这些是历史 8 Hz matcher 轨迹事件：同一句可贡献多条轨迹和决策，各行涉及话语数相互重叠，不能跨行相加当作人数/独立样本。旧 sync 分数和 target cosine 只是机器诊断，不是同步真值或身份正确率。历史 lag 单位是 8 Hz 帧（秒=帧/8），记录过旧 lag 不等于本轮建模了时间 offset 或已纠正同步。没有当前人工真值，子集匹配准确率仍不可估计。

拒绝码是模型和处理流程的技术诊断。可确定的缺媒体与需人工判断的错人、不可见、弱嘴部运动必须区分，不能从算法拒绝码直接断言‘真实不可恢复’。没有人工证据时，所谓恢复只指技术重新接受。

## 人工匹配质量与可靠覆盖

收到人工标注 0，完成审阅者 0；人工估计状态 `not_estimable`。详见 [MATCHING_QUALITY_AUDIT.md](MATCHING_QUALITY_AUDIT.md)。

ASD raw score/logit 不是概率，也不是校准后的正确率；自动 agreement 不作为正确率。本轮没有时间 offset 搜索/补偿模型，因此仍拒绝不能直接解释为真实音画不同步或目标不可见。当前未完成人工审核时，匹配准确率、置信区间与可靠覆盖均不计算，结论保持 `PENDING_HUMAN_REVIEW`。候选更多只能支持机械观测范围扩大，不能证明真实可恢复比例提高。

## 访问事件与后续白名单

资产定位子任务的通配脚本曾用 json.loads 读取 `features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_ONLY.json` 与 `FINAL_TEST_LABELS.json`，随后仅打印顶层 key。解析已读取文件内容，无法保证嵌套字段不含 Test 数值，因此本报告不声称 Test 完全未访问。没有 Test 媒体、特征或标签档案用于本轮候选、阈值或评价；后续文件访问限制在明确 Train/Validation 白名单。

```json
{
  "action": "Asset-location wildcard script parsed two Test-named JSON files with json.loads and printed top-level keys only",
  "files": [
    "features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_ONLY.json",
    "features_reconstructed_v2/hybrid_text_20261204/FINAL_TEST_LABELS.json"
  ],
  "followup_access_scope": "Explicit Train/Validation whitelist only",
  "nested_test_values_absent": "cannot_guarantee",
  "status": "DISCLOSED",
  "used_for_candidates_thresholds_or_evaluation": false
}
```

## 本轮研究判断

本轮完成了两种官方 ASD 的实际全量推理和冻结 DenseFace 重建，但未达到 80%：组合方案 Train 7097/9989（71.05%）、Validation 788/1109（71.06%），距目标还差 895/100 条。相对原独立重建掩码分别新增 3085/343 条；不能把解除 official-AND 限制本身记作新增人脸重建。

新增路由可追溯：Train 为标准双模型一致 2462、改进检测/跟踪 344、匿名 Dialogue 链接 279；Validation 为 284、26、33。这些是顺序路由的接受数量，既不是彼此独立的随机消融，也不是已确认正确匹配数。改进前端和匿名关联确实产生了候选增量，但复杂方案相对单 TalkNet 的总覆盖优势主要来自旧有效样本保留；是否提高质量仍未知。

剩余瓶颈主要表现为说话/身份证据不足。Validation 1090/1109 条已观察到可用轨迹，321 条最终拒绝中 302 条仍有轨迹；拒绝码以 NO_CONFIDENT_ACTIVE_SPEAKER 209 条为主，另有身份冲突 28、不完整双模型一致 27、活跃帧比例不足 19、多脸歧义 17、无稳定轨迹 18、跨镜头身份歧义 2、缺视频 1。扩大脸检测数量并不足以解除这些约束；轨迹存在也不能证明目标说话人可见。

缺模板类别恢复 95/156（60.90%），显示 ASD/对话内关联确实能绕开一部分固定角色模板缺口；原无稳定人脸类别仅恢复 11/55（20.00%），更难处理。仍不能区分这些拒绝中真实不可见、无嘴部运动、音画不同步与模型误拒的具体比例。每个 split 有 1 条当前源视频缺失；除此之外真实不可恢复数量和实际可恢复上限不可估计。当前有脸/轨迹的数量不是该上限。

下一步先完成已固定的 173 条确认 Dialogue 分层双人盲审（Train 90、Validation 83；Validation 原接受层因 Dialogue 不复用而短缺 7，未补开发样本）。分别核验新增、原接受、仍拒绝及 official-zero 样本，按分层与 Dialogue 设计报告不确定性，再判断是否需要对轨迹片段合并、嘴部运动弱和角色身份关联作下一轮开发。不得仅降低阈值追求 80%，也暂不将候选特征替换到正式 CMERC 输入或宣称下游性能提升。

## 科学判断与下一步

优先保留来源可核验、实际运行并能保留原有效样本的方法。新增队列须经分层盲审，特别核查 official-zero、新增/丢失样本及方法分歧。当前技术覆盖与机器评分不足以证明某 ASD 方法匹配更准或下游情感特征更可靠。数量目标的实际缺口和各原拒绝类别恢复数已在本报告开头逐项列出；本轮结论仅限于技术队列变化，先补人工证据再判断可靠覆盖。当前检测/轨迹包络不是实际可恢复上限的严格估计，真实不可见比例和真实可恢复上限均保持未知。

不上传媒体、人脸裁剪、身份向量、模型权重或逐样本敏感记录。公共产物仅为必要代码、测试、聚合统计与匿名来源摘要。

## 验证记录

```json
{
  "unit_tests": {
    "passed": 149,
    "subtests_passed": 11,
    "failed": 0,
    "errors": 0,
    "skipped": 0,
    "preexisting_deprecation_warnings": 1,
    "junit_sha256": "6458aafec5c74b1e44c5c26414053aa58917cfd9424daa91b285a2c9eef21f56",
    "log_sha256": "470da1b2a8cbe379a8f1b80d1ddf508750a62f92bcd4cbb8c400aa8ee816bb19",
    "runtime": "multimodalerc310; existing base pure-Python pytest; PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
    "scope": [
      "meld_visual_reconstruction_v3",
      "meld_visual_coverage_expansion",
      "extractor_reconstruction_v2/formal/speaker/test_inference.py"
    ],
    "official_checkpoint_tests_enabled": [
      "talknet",
      "light_asd"
    ]
  },
  "static_checks": {
    "python310_compileall": "passed",
    "git_diff_check": "passed",
    "project_lint_or_typecheck_config": "none found",
    "standalone_linter": "not installed; no new dependencies"
  },
  "real_upstream_receipt_reconstruction": "passed; official code/weights verified, no model loaded or dataset opened",
  "presentation_recheck": {
    "tests_passed": 14,
    "failed": 0,
    "scope": "report.py optional evidence-based narrative rendering; all report tests rerun after final presentation edit"
  },
  "full_output_validation": {
    "canonical_cases": 11098,
    "unlimited_shards": 4,
    "worker_processes_exited": true,
    "private_feature_archives": 6,
    "all_independent_readback_checks_passed": true,
    "readback_proof_sha256": "c5cf4f32f4933fff5aaf795892459cfc59e17981d795a4c22c205b885552c848",
    "standalone_receipt_totals_and_combined_plus_rescues_match": true,
    "original_combined_features_bitexact": true,
    "blind_material_cases": 173,
    "human_annotations": 0
  }
}
```

## 交付文件

[方法](METHOD_COMPARISON.csv) · [覆盖](COVERAGE_COMPARISON.csv) · [失败恢复](FAILURE_RECOVERY_ANALYSIS.csv) · [人工审计](MATCHING_QUALITY_AUDIT.md) · [特征来源](VISUAL_FEATURE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)
