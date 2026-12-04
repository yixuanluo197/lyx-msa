# IEMOCAP 音频重建路线

统一管线沿用 V2 的 **标准 openSMILE IS10**。每条原始话语 WAV 独立输出一行 1,582 维 `float32` 声学 functionals。该链路没有可训练权重，也没有数据拟合的 scaler。保留已冻结的前端字节，在统一输入适配完成后为 Clean 和 Corrupted 共同使用。 [V2 配方与验收](../extractor_reconstruction_v2/formal/AUDIO_FINAL_RECIPE_DECISION.md)

## 配方证据和剩余差异

| 证据 | 结论 |
| --- | --- |
| CMERC §3.2 | 使用 openSMILE，未公开各语料的生产二进制和处理配方。 |
| CMERC、M³Net 的固定训练代码与 MMGCN §4.2 | 两个下游入口均用 `IS10:1582`，MMGCN 说明 IEMOCAP 使用 IS10；共享发布包 `IEMOCAP_features.pkl` 零基槽位 4 保存 1,582 维声学行。 |
| M³Net 补充材料 §A | 对 IEMOCAP 写 IS13，与发布代码、缓存和 MMGCN 证据有冲突。标准 IS13-ComParE 在现有程序输出 6,373 维。 |
| 原始生产参数 | 生产版 openSMILE、递归配置、PCM 源、重采样／混音、静音处理、列名和外部归一化均缺少原生成记录。 |

标准 `IS10_paraling.conf` 和 `IS10_paraling_compat.conf` 都输出 1,582 维，但字段顺序指纹不同。按 ID 对齐 5,163 条 Train 和 647 条 Validation 后，按 Train 相关性求一对一列匹配，1,582 列均落在同列位置。逐列同位置 Pearson 中位数为 Train `0.999972`、Validation `0.995828`。此前 53＋50 条诊断话语没有一行与发布缓存逐维通过对应容差，标准版同位置 MAE 为 Train `23.99`、Validation `30.70`。相关性反映的是同列跨话语的变化，逐行误差反映实际数值差距。当前证据支持保留标准版字段顺序，无法从缓存重建历史列名、幅值或处理参数。 [CMERC 论文](https://doi.org/10.1145/3664647.3681515) · [CMERC 输入配置](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [M³Net 输入配置](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L345) · [M³Net 补充材料](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf#page=5) · [相关性收据](../audits/iemocap_paper_performance_gap_20261203/DATA_ID_AND_LABEL_RECEIPT.json) · [数值对照](../audits/iemocap_paper_performance_gap_20261203/FEATURE_RECONSTRUCTION_DIFFERENCE.csv)

## 原始 WAV → 冻结特征

1. 按 Canonical 键 `(dialogue_id, utterance_id, utterance_index)` 取 IEMOCAP `Session*/sentences/wav/<Dialogue>/<Utterance>.wav`，记录原文件与实际输入 WAV 的 SHA-256。该 WAV 已按话语切段，保留原始转录时间元数据，避免二次切段。
2. 固定本地 FFmpeg `7.0.2-static`，使用 `-map 0:a:0 -vn -ar 16000 -ac 1 -c:a pcm_s16le -fflags +bitexact -flags:a +bitexact`，单线程转换成 16 kHz、单声道 PCM16。采样率、混音和 PCM 策略取 V2 已验证配置，历史论文没有给出这套部署参数。
3. 运行官方 Linux 包 `SMILExtract -C <release>/config/is09-13/IS10_paraling.conf -I <pcm.wav> -csvoutput <out.csv> -appendcsv 0 -timestampcsv 0 -instname utterance -l 0`。CSV 必须是分号分隔的一行表头及一条记录，去掉实例名后检查 1,582 个字段的有序摘要。低级描述符、delta 及话语统计以官方配置及其 includes 为准。
4. 将向量保持为 `float32`，按 Canonical 话语位置写入。原文件缺失、解码失败、超时或 functionals 异常保留该行，以零占位、`valid=false` 和明确原因表示。消费层按 `valid` 屏蔽。 [原始输入索引](../extractor_reconstruction/prepare_inputs.py) · [解码与 SMILExtract 封装](../extractor_reconstruction/audio/pipeline.py) · [V2 音频生成入口](../extractor_reconstruction_v2/full_generation/audio/generate.py) · [openSMILE v3.0.2](https://github.com/audeering/opensmile/releases/tag/v3.0.2)

## 下载、直接运行与哈希

| 当前对象 | SHA-256 |
| --- | --- |
| 官方 openSMILE v3.0.2 Linux 归档 | `416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9` |
| `SMILExtract`，包内可执行自报 `3.0.1` | `17518da14793554b3a524f06340d4d7b79914d60d6aac261ea0d7175fe862b4e` |
| 标准 `IS10_paraling.conf` | `797eb7c3b912540cb5f8f8d5963151a706a60c00b50de5706a77f1976b96e0f5` |
| FFmpeg 7.0.2 | `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` |
| 1,582 个字段名按顺序用换行连接，UTF-8 | `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c` |
| 工具归档、递归配置、程序及 FFmpeg 的引擎收据 | `5c04b073964ce8e81a0af9a72cf9146924ad4a41c1eec70c933a4555cf24affa` |
| 发布缓存 `IEMOCAP_features.pkl` | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` |

本轮用现有冻结环境运行 `audio/generate.py --verify-assets-only` 成功退出，重验工具、归档及含递归依赖的 107 条引擎文件记录，并核对配置和源码摘要。二进制的 `-h` 可直接运行。该命令只做资产与冻结网络装载检查。此前 V2 的 Train、Validation 及冻结后 Test 分别保存了 5,163／647／1,623 个有效音频行，指定抽样重复提取逐位一致。本轮未执行提取。 [冻结清单](../extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json) · [重复收据](../extractor_reconstruction_v2/formal/audio/receipts/AUDIO_FREEZE_RECEIPT.json) · [V2 既有生成记录](../extractor_reconstruction_v2/full_generation/V2_FEATURE_GENERATION_REPORT.md)

## Clean 与 Corrupted 的同一入口

现有 V2 生成器校验签名干净输入清单。统一入口应复用其 `measure_row`，用独立的配对清单授权修改后的 WAV。两侧使用同一个冻结配方并按话语 ID 对齐，均执行相同 FFmpeg 和标准 IS10 链，不引入响度再归一化或文本路径所用的标签。哈希同时记录原媒体、实际 WAV 与配方。单话语 WAV 改动时只重取对应声学行。上线前在 Train／Validation 上验证同字节空操作两侧的特征、字段、有效位及缺失原因逐位一致。官方缓存仅用于核验参考，不能作为实验 Clean 的来源。 [统一入口约定](UNIFIED_RAW_FEATURE_PIPELINE.md)
