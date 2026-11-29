# 三模态原始输入干扰就绪决定

**当前六个「数据集 × 模态」组合均未通过原始输入的 clean 重建。** IEMOCAP 和 MELD 的原始输入干扰暂不能启动。CMERC 官方预提取包可下载且已核验本地四个成员。MELD 原冻结音频后半链在历史 mask 语义下对 1,109/1,109 条 Validation 话语达到容差内一致，原始音频前端仍缺失。 [官方发布说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [重建实测](CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)

| 模态 | 产物来源 | 解锁整链重建需取得的资料 |
| --- | --- | --- |
| IEMOCAP 文本 | COSMIC/Fairseq RoBERTa-Large，最后四层 BOS，四路 1024 维 | IEMOCAP 微调 `checkpoint_best.pt`、实际 Fairseq 版本与 tokenizer 绑定 |
| MELD 文本 | COSMIC/Fairseq RoBERTa-Large，接口同上 | MELD 微调 checkpoint、实际 Fairseq 版本、tokenizer 绑定和原文版本 |
| IEMOCAP 音频 | MMGCN 发布链，OpenSMILE IS10 证据最直接，1582 维 | 原 OpenSMILE 可执行版本、配置及依赖、有序字段表、WAV 切段/采样率/声道和标准化 |
| MELD 音频 | MELD 发布的 OpenSMILE 上游、选后 emotion 缓存与冻结 BiGRU，300 维 | PCM→选后 1611 维的实际版本、预处理、选择/转换和拟合参数，核实历史缺失输入处理 |
| IEMOCAP 与 MELD 视觉 | MMGCN 同源 342 维 `denseface`，MMGCN 论文给出 FER+ DenseNet | 两套数据的原权重与特征生成绑定、采样、检测/跟踪、裁剪、归一化、话语池化及缺失规则 |

后续通过相应整链验收后，再将原文本修改交给冻结 RoBERTa、波形修改交给原 OpenSMILE 完整链、视频修改交给原视觉完整链。干扰输出在同一 Dialogue / Utterance 位置按原流顺序、维度、时间对齐和数据类型替换。未受干扰的模态直接复用官方向量，所有运行共用现有 Canonical Split 和冻结 CMERC。 [输入接口与来源审计](FEATURE_EXTRACTOR_SOURCE_AUDIT.md) · [冻结协议](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

本轮限于来源审计、参考检查和 MELD 冻结音频后半链复跑。 [校验清单](SHA256_MANIFEST.json)
