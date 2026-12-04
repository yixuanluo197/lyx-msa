# COSMIC 微调数据与 Canonical Split 对齐

本阶段从冻结的原始 Train 和 Validation 重建了两套 Fairseq 有监督输入。每个角色的 Dialogue ID、成员顺序及话语数均与 Canonical 清单、COSMIC 固定发布的文本缓存及 CMERC 发布的 RoBERTa 划分相符。MELD 同时核验了官方 CSV 的角色、ID 映射及对应话语。 [Canonical 清单](../../canonical_split/canonical_split_manifest.json) · [COSMIC 固定源码和数据](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) · [MELD 官方 CSV](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD)

| 数据集 | 角色 | Dialogue | 原始话语 | 有监督话语 | 屏蔽未知情绪 |
|---|---|---:|---:|---:|---:|
| IEMOCAP | Train | 108 | 5,163 | 5,112 | 51 |
| IEMOCAP | Validation | 12 | 647 | 646 | 1 |
| IEMOCAP | Test | 31 | 1,623 | — | — |
| MELD | Train | 1,038 | 9,989 | 9,989 | 0 |
| MELD | Validation | 114 | 1,109 | 1,109 | 0 |
| MELD | Test | 280 | 2,610 | — | — |

IEMOCAP 的 Validation 顺序如下，逐项与 CMERC 发布缓存的 `validIds` 及 COSMIC 文本缓存核验。该名单的身份是公开发布清单，CMERC 原论文作者实际运行时的确切名单仍为 UNKNOWN。 [冻结划分说明](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

```text
Ses04F_script02_1
Ses02F_impro07
Ses02M_script01_2
Ses03M_impro02
Ses03M_impro08a
Ses01M_impro01
Ses04F_impro07
Ses03F_impro01
Ses02F_impro02
Ses01M_script03_1
Ses03M_script02_2
Ses03M_script03_2
```

MELD 依照发布时的 Train、Dev、Test CSV，Canonical 范围分别采用偏移 0、1039、1153。Train 的编号 60 缺失，原样保留编号空洞。两库 Train、Validation、Test 互斥，覆盖核验得到 151 和 1,432 个对话。 [Canonical 冻结核验记录](../../canonical_split/split_verification.json)

## 原文、标签及话语顺序

逐行重读了 IEMOCAP Train 和 Validation 的原始转写及标注、MELD 的 Train 和 Dev CSV。使用 `dialogue_id`、`utterance_id`、`source_utterance_index` 与 COSMIC 缓存做确定性连接，并验证标签和话语时间。训练输入使用 Canonical 时间顺序，同一时间点以原始索引作为次序依据。相较 COSMIC 缓存的原始话语位置，IEMOCAP Train 和 Validation 分别移动 176 和 28 条，MELD 分别移动 87 和 8 条。 [准备程序](prepare_inputs.py)

| 数据集 | 角色 | 原文与 COSMIC 逐字相同 | 统一换行、空白和字符处理后相同 |
|---|---|---:|---:|
| IEMOCAP | Train | 5,163 / 5,163 | 5,163 / 5,163 |
| IEMOCAP | Validation | 647 / 647 | 647 / 647 |
| MELD | Train | 7,295 / 9,989 | 9,986 / 9,989 |
| MELD | Validation | 800 / 1,109 | 1,108 / 1,109 |

MELD 在处理换行和两端空白并按 COSMIC 的规则忽略非 ASCII 字符后，仍有四处文字差异。对这四条使用固定官方 CSV，标签与 COSMIC 缓存一致。

| MELD 角色 | Canonical Dialogue ID | Utterance ID |
|---|---:|---:|
| Train | 473 | 3 |
| Train | 761 | 2 |
| Train | 761 | 3 |
| Validation | 1065 | 8 |

IEMOCAP Train 和 Validation 分别有 51 和 1 条原始标签为 `xxx`，COSMIC 缓存将这 52 条映射到类别 0（`hap`）。按本轮固定规则，Fairseq 的监督数据排除这 52 条。无标签的推理行索引在原位置保留对应 ID、索引及转写，记录 `label_mask=false` 和 `fairseq_row=null`。其余话语的原始标注和 COSMIC 类别逐条一致。

Fairseq 从 Train 构建标签词典。以下序列按模型分类头索引从 0 起列出，作为后续读取分类结果的映射。

| 数据集 | 分类头索引对应 Canonical 情绪 |
|---|---|
| IEMOCAP | fru, neu, ang, sad, exc, hap |
| MELD | neutral, joy, surprise, anger, sadness, disgust, fear |

## 构建及核验

- 使用官方 `multiprocessing_bpe_encoder.py`、GPT-2 `encoder.json`、`vocab.bpe` 及 `dict.txt`。Fairseq 0.12.2 以 `--keep-empty` 保持 BPE 行对齐，并以 `--only-source` 分别生成 `input0` 和 `label` 的 Train/Valid mmap 文件。两库 BPE 输入与标签均无未知词替换。 [IEMOCAP 上游预处理脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_iemocap.sh) · [MELD 上游预处理脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_meld.sh)
- 从 Fairseq mmap 逐行重读输入 token 和标签，校验每条 token ID 和标签 ID、行序及总数。每库独立重建的 8 个 `.bin/.idx` 和 2 个字典文件，与历史 LYX 正式预处理文件逐字节一致。
- Test 在训练准备阶段只用于结构核验。校验器按原格式反序列化同时携带多个角色的发布 pickle，核验其文件哈希及 Test 的对话和话语键。标签和原文的值级索引及对照限于 Train 和 Validation。MELD 原始 Test CSV 只提取对话和话语 ID。训练工作目录只包含 `train` 和 `valid` 两份监督数据。
- 本地运行证据保存在 `features_reconstructed_v2/cosmic_official_20261204/prepared/{IEMOCAP,MELD}/`。传入 `biggpu` 后重新计算了两份收据标记的全部文件 SHA-256，再发布到 `~/lyx_cosmic_official_20261204/prepared/`。收据绑定完整逐话语行索引、字典、BPE 产物、二进制文件及运行环境。

| 文件或记录 | SHA-256 |
|---|---|
| Canonical 清单 | `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2` |
| Train/Validation 原始输入清单 | `6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09` |
| IEMOCAP 的 COSMIC 源缓存 | `85f15be1fbd8678e0dd443a11ac609615f0e990cc0ca1551fdf86f98b9e6067f` |
| MELD 的 COSMIC 源缓存 | `3713dab8c0b1d3ae4bb40251599fc6aff687cad1c2468e2f4b50554705a260f8` |
| IEMOCAP 预处理收据 | `f3f35595e3c536f1b77620d3316adfbcd984e840b8d474542cd64ca744b379a5` |
| MELD 预处理收据 | `6752a7d6611def9c97031b6a6a069f4b01649b6f186e33cddb3584fa560f7da8` |
| 预处理程序 | `f278921cbf3f00f835a7a9b97dcab7e37cee78d29d61212104a5532408527ffb` |
