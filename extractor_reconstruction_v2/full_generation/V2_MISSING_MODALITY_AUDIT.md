# LYX V2 缺失模态与监督掩码审计

所有分片按 Canonical 保存全部话语。模态有效性由自身的 `valid` 标记控制。任何无效向量只保存零占位及非空 `missing_reason`。

| 数据集／角色 | 总话语 | 文本有效 | 音频有效 | 视觉有效 | 三模态均有效 | 已知监督 | 未知监督 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP/train | 5163 | 5163 | 5163 | 4845 | 4845 | 5112 | 51 |
| IEMOCAP/validation | 647 | 647 | 647 | 592 | 592 | 646 | 1 |
| IEMOCAP/test | 1623 | 1623 | 1623 | 1441 | 1441 | 封存 | 封存 |
| MELD/train | 9989 | 9989 | 9988 | 4012 | 4012 | 9989 | 0 |
| MELD/validation | 1109 | 1109 | 1108 | 445 | 445 | 1109 | 0 |
| MELD/test | 2610 | 2610 | 2610 | 1034 | 1034 | 封存 | 封存 |

### 缺失原因

| 分片 | 原因 | 话语 |
|---|---|---:|
| IEMOCAP/visual/train | `AMBIGUOUS_PANEL_FACE_TRACKS` | 76 |
| IEMOCAP/visual/train | `INSUFFICIENT_TARGET_TRACK_SUPPORT` | 197 |
| IEMOCAP/visual/train | `NO_ALIGNED_CONTIGUOUS_WINDOW` | 42 |
| IEMOCAP/visual/train | `NO_PLAUSIBLE_TARGET_FACE` | 3 |
| IEMOCAP/visual/validation | `AMBIGUOUS_PANEL_FACE_TRACKS` | 22 |
| IEMOCAP/visual/validation | `INSUFFICIENT_TARGET_TRACK_SUPPORT` | 23 |
| IEMOCAP/visual/validation | `NO_ALIGNED_CONTIGUOUS_WINDOW` | 10 |
| IEMOCAP/visual/test | `AMBIGUOUS_PANEL_FACE_TRACKS` | 19 |
| IEMOCAP/visual/test | `INSUFFICIENT_TARGET_TRACK_SUPPORT` | 42 |
| IEMOCAP/visual/test | `NO_ALIGNED_CONTIGUOUS_WINDOW` | 18 |
| IEMOCAP/visual/test | `NO_PLAUSIBLE_TARGET_FACE` | 1 |
| IEMOCAP/visual/test | `PANEL_GEOMETRY_UNVERIFIED` | 102 |
| MELD/audio/train | `missing_audio_source` | 1 |
| MELD/visual/train | `CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES` | 1683 |
| MELD/visual/train | `MISSING_OR_EMPTY_VIDEO` | 1 |
| MELD/visual/train | `NO_STABLE_FACE` | 394 |
| MELD/visual/train | `NO_VERIFIED_SPEAKER_SHOT` | 3899 |
| MELD/audio/validation | `missing_audio_source` | 1 |
| MELD/visual/validation | `CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES` | 156 |
| MELD/visual/validation | `MISSING_OR_EMPTY_VIDEO` | 1 |
| MELD/visual/validation | `NO_STABLE_FACE` | 55 |
| MELD/visual/validation | `NO_VERIFIED_SPEAKER_SHOT` | 452 |
| MELD/visual/test | `CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES` | 454 |
| MELD/visual/test | `NO_STABLE_FACE` | 144 |
| MELD/visual/test | `NO_VERIFIED_SPEAKER_SHOT` | 978 |

### 联合缺失

以下三位依次是文本、音频、视觉。1 表示可用。

| 数据集／角色 | 可用性模式和话语数 |
|---|---|
| IEMOCAP/train | `110` 318，`111` 4845 |
| IEMOCAP/validation | `110` 55，`111` 592 |
| IEMOCAP/test | `110` 182，`111` 1441 |
| MELD/train | `100` 1，`110` 5976，`111` 4012 |
| MELD/validation | `100` 1，`110` 663，`111` 445 |
| MELD/test | `110` 1576，`111` 1034 |

`label_mask` 与模态有效性独立。Train／Validation 的未知情绪保留原位置，加载时目标为 -1 且监督掩码为 false。Test 只返回无标签特征。后续训练分别消费说话人、话语位置、各模态有效性和监督掩码。 [掩码加载入口](training_inputs.py) · [完整分片登记表](V2_FEATURE_MANIFEST.json)
