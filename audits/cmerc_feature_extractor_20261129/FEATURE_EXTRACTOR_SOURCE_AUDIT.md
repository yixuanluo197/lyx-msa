# CMERC 三模态特征提取器来源审计

审计日期 2026-11-29。数值参照为 CMERC 官方下载包内的四份 pickle。结构检查和干净复跑使用 LYX 已冻结的 Canonical Train / Validation。 [冻结划分](../../canonical_split/canonical_split_manifest.json) · [来源与校验值](FEATURE_PROVENANCE.json)

| 模态 | 论文及上游证据 | 官方文件和公开代码的实际输入 | 原始输入 clean 重建 |
| --- | --- | --- | --- |
| 文本 | CMERC 描述 RoBERTa 最后四层归一化和平均。COSMIC 提供逐数据集微调及 BOS 提取实现 | 两套 RoBERTa 文件与 COSMIC 发布件字节一致。每条四路 1024 维，均为 float32。CMERC 在下游分别归一化后平均 | 两套均缺已验证的微调权重和历史环境，未运行 |
| IEMOCAP 音频 | CMERC 指向 OpenSMILE，实际文件来源 MMGCN 的论文明确写 IS10 | 官方代码命名 `IS10`，每条 1582 维、float32 | 原始生成版本、配置、输入和标准化未获证实，未运行 |
| MELD 音频 | CMERC 指向 OpenSMILE。已定位原 MELD 音频缓存、选后的 1611 维输入和 HDF5 BiGRU | 官方接口每条 300 维、float32。原冻结权重的后半链可复跑 | 1611→300 后半链按历史 mask 语义达到 1109/1109 条容差内一致，原始 WAV→1611 缺完整生成链 |
| IEMOCAP 与 MELD 视觉 | CMERC 写预训练 DenseNet，实际同源的 MMGCN §4.2 明示 FER+ 预训练 DenseNet | 两套均读取 `denseface` 342 维，raw pickle 与 MMGCN 发布件字节一致 | 找到相关 DenseFace 实现。原权重、精确预处理、生产绑定缺失，均未运行 |

## 官方发布与来源链

- CMERC 固定到官方提交 `815c7c060914f5b55db816c0ba3662b11d08552f`。README 的 Dropbox 下载端点本轮返回 HTTP 200，附件 `ERC features.zip` 为 514,504,220 字节，与本地保留下载包长度一致。Range 请求返回 200，未重新传输整包。逐一计算本地压缩包中四个解压成员的 SHA-256，和当前特征文件及冻结清单一致。README 另提供下游 ERC checkpoint 的下载。 [官方说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [官方特征下载](https://www.dropbox.com/scl/fo/veblbniqjrp3iv3fs3z6p/AEzkNgWqPHHzldBZ0zEzr2Y?rlkey=yhlr653c0vnvaf1krpdkla36u&e=1&dl=1)
- 通过流式核验上游发布件，四份官方特征文件各有独立的字节级来源证据。两个 raw pickle 与固定 MMGCN GitHub 版本相同，两个 RoBERTa pickle 与 COSMIC 官方 Google Drive ZIP 中的解压成员相同。M³Net 论文和附录描述 IEMOCAP 使用 IS13 与 3D-CNN，这些描述和可取得的发布产物及其接口有差异。 [MMGCN 论文](https://aclanthology.org/2021.acl-long.440.pdf) · [MMGCN 发布件](https://github.com/hujingwen6666/MMGCN/tree/85732d984f70c1c84dd47c81aa97f1271397b899) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf)
- 官方 loader 从两个 raw pickle 的槽位 4、5 读取音频和视觉，从 IEMOCAP、MELD RoBERTa pickle 的槽位 2–5、3–6 读取四路文本。官方 loader 将三模态转换为 float32，按对话时间轴批处理。代码有 `3DCNN=512` 的字典项，当前实际 `D_visual` 选用 `denseface=342`。模型对四个文本流分别归一化后求均值，README 示例使用 BN。 [官方 loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py) · [官方维度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L493-L498) · [官方归一化和平均](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L1060-L1083)

## 实际特征和原始输入检查

逐话语检查 5,810 条 IEMOCAP 和 11,098 条 MELD 的四路文本、音频及视觉。每条向量宽度和每个 Dialogue 的话语计数吻合，所有数值有限。IEMOCAP 视觉为 float64，Train/Validation 分别有 19/2 条全零。MELD 视觉 dtype 混合，Train 为 9,918 条 float64、71 条 float32，Validation 为 1,104 条 float64、5 条 float32。MELD 视觉 Train/Validation 有 3,407/95 条全零，原生成策略待原记录确认。 [实测维度与类型](FEATURE_DIMENSION_SUMMARY.csv)

IEMOCAP 全部 Train/Validation 转录逐字匹配 raw pickle。MELD 两个 CSV 版本的身份键均对齐。固定 GitHub CSV 的原文与 pickle 分别匹配 Train 7,295/9,989、Validation 800/1,109。对双方执行 COSMIC 可见的 ASCII ignore 后为 9,986/9,989、1,108/1,109。OpenDataLab 镜像的逐字匹配为 9,988/9,989、1,109/1,109。精确文本版本仍需核实，以上统计只描述文本身份。

本地 IEMOCAP 对应 5,810 个候选 sentence WAV 和 120 个候选对话 AVI 均存在。MELD 本地标准目录中找到 11,096/11,098 个候选 MP4，缺 Train 原始 `125/3` 和 Dev 原始 `110/7`。这些计数来自路径检查，未证明音视频的解码、截取或生产归属。 [机器可读证据](FEATURE_PROVENANCE.json)

## 交付索引

- [文本与 COSMIC](TEXT_EXTRACTOR_AUDIT.md) · [音频与 MELD 冻结后半链](AUDIO_EXTRACTOR_AUDIT.md) · [视觉与 3D-CNN / DenseFace](VISUAL_EXTRACTOR_AUDIT.md)
- [干净重建报告](CLEAN_FEATURE_RECONSTRUCTION_REPORT.md) · [就绪决定](FINAL_READINESS_DECISION.md) · [SHA-256 清单](SHA256_MANIFEST.json)
