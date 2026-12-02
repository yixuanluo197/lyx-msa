# LYX V2 全量三模态干净特征生成报告

已生成并核验 18 个分片。固定的 21,141 条 Canonical 话语各保存三个模态，共 63,423 个模态行。
分片及运行收据位于实验目录 `features_reconstructed_v2/full_generation/<dataset>/<modality>/`。GitHub 保存代码、验收报告和哈希。

## 固定资产与输入

五条链使用 `2fc72ca` 的经过验证的冻结资产，IEMOCAP 视觉使用 `207c8c4` 的 C100 第 39 轮权重。生成入口要求 Canonical、两份冻结清单、输入索引和文件哈希均通过预检。 [生成预检](preflight.py)

提取器只接收无情绪标签的输入索引。Train／Validation 的已知或未知分类状态由独立已固定索引投影为布尔标记。Test 的监督掩码全为 false。所有角色走相同冻结前向，已保存未知标签话语原位置。

IEMOCAP 视觉的 Train／Validation 复用已核验的 C100 像素缓存并重新做特征前向，Test 直接从原视频准备输入。音频按原始 WAV 或 MP4 重做冻结前端与上下文推理，文本和 MELD 视觉重新前向生成。

独立验收重哈希了 21,290 个现有 WAV／MP4 源文件，共 19,626,910,205 字节。文本的逐话语原始输入哈希来自预检索引中准确的 UTF-8 字节。音频和视觉的逐话语输入哈希记录对应原文件。同一源文件由多条话语使用时，话语 ID 和媒体边界仍由签名输入索引绑定。

## 分片验收

| 数据集／模态／角色 | 对话 | 话语 | 有效行 | 形状 | SHA-256 前 12 位 |
|---|---:|---:|---:|---|---|
| IEMOCAP/text/train | 108 | 5163 | 5163 | 5163×4×1024 | `f4a105d648ee` |
| IEMOCAP/audio/train | 108 | 5163 | 5163 | 5163×1582 | `7f8f5ae1cec5` |
| IEMOCAP/visual/train | 108 | 5163 | 4845 | 5163×100 | `696ff2674887` |
| IEMOCAP/text/validation | 12 | 647 | 647 | 647×4×1024 | `852fc5c6449c` |
| IEMOCAP/audio/validation | 12 | 647 | 647 | 647×1582 | `10909b23ad8c` |
| IEMOCAP/visual/validation | 12 | 647 | 592 | 647×100 | `2b47090e18dd` |
| IEMOCAP/text/test | 31 | 1623 | 1623 | 1623×4×1024 | `d371564e1382` |
| IEMOCAP/audio/test | 31 | 1623 | 1623 | 1623×1582 | `b14a4e38b9ad` |
| IEMOCAP/visual/test | 31 | 1623 | 1441 | 1623×100 | `aa8a6412bea7` |
| MELD/text/train | 1038 | 9989 | 9989 | 9989×4×1024 | `5bd8cba99bef` |
| MELD/audio/train | 1038 | 9989 | 9988 | 9989×300 | `0d8c5de96bc8` |
| MELD/visual/train | 1038 | 9989 | 4012 | 9989×342 | `720e62498c7b` |
| MELD/text/validation | 114 | 1109 | 1109 | 1109×4×1024 | `2251c6a5bb70` |
| MELD/audio/validation | 114 | 1109 | 1108 | 1109×300 | `330929045bf8` |
| MELD/visual/validation | 114 | 1109 | 445 | 1109×342 | `00e3eb366c03` |
| MELD/text/test | 280 | 2610 | 2610 | 2610×4×1024 | `e3ae5b84d116` |
| MELD/audio/test | 280 | 2610 | 2610 | 2610×300 | `20b034aab9a3` |
| MELD/visual/test | 280 | 2610 | 1034 | 2610×342 | `8665e99806d6` |

所有 NPZ 均以禁用 pickle 的方式重读。逐项检查了对话顺序、ID、话语索引、float32 形状、有限值、零占位、缺失原因、监督掩码、输入哈希列和分片文件哈希。18 个分片共复跑 138 个索引，每个分片的复跑均逐字节一致。

发布清单 SHA-256 为 `bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78`。 [完整发布清单](V2_FEATURE_MANIFEST.json) · [逐项验收代码](validate_release.py)
