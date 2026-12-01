# IEMOCAP 视觉方法级重建

V2 实现了 M³Net 附录可证的原生三维时空卷积。三套工程候选通过了实际 Canonical Train／Validation 视频的小样本复验。该视觉链还没有经过训练的编码器权重，因此正式生成门槛保持关闭。 [实现](iemocap/native_3dcnn.py) · [实测收据](iemocap/SMOKE_EVIDENCE.json)

## 方法来源与缓存来源

| 证据 | 实际内容 |
| --- | --- |
| [M³Net 论文 §4.2](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf)及[附录 A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) | IEMOCAP 使用 3D-CNN，三维核尺寸 5、128 个特征图，后接最大池化与激活。附录未给出采样、输入尺寸、池化尺寸、输出层宽度、预训练任务或权重 |
| [M³Net 引用的 DialogueRNN §3.2](https://arxiv.org/pdf/1811.00405)和 [CMN §4.1.3](https://aclanthology.org/N18-1193.pdf) | DialogueRNN 声明沿用 CMN 的视觉提取。CMN 给出 RGB、128 个 5³ 核、3³ 最大池化、100 神经元全连接，并取该层激活。CMN 的 100 维是明确的上游方法证据 |
| [Poria ACL 2017 §3.1.3](https://aclanthology.org/P17-1081.pdf) | 另一篇上游方法同样用 RGB、5³ 核和 3³ 最大池化，但写明 32 个特征图、300 维全连接。它支持同一家族存在不同超参数 |
| [M³Net 发布入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L345)和 [CMERC 发布入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) | 维度字典有 `3DCNN:512`。两个实际入口使用 `denseface:342`，由发布的预提取文件直接读入。M³Net ZIP 成员与本机 CMERC／MMGCN IEMOCAP 缓存同 SHA-256 `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3`。缓存归属可追溯，论文中的 IEMOCAP 3D-CNN 运行权重仍未定位 |
| [作者 Poria 的 keyed IEMOCAP 归档](https://github.com/soujanyaporia/multimodal-sentiment-analysis/blob/974b29475d889e65ff44f638ac03a8a08452ac45/dataset/iemocap/raw/IEMOCAP_features_raw.pkl.zip)和 [DialogueRNN 官方特征包](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/DialogueRNN/DialogueRNN_features.zip) | 两份 IEMOCAP pickle 成员 SHA-256 字节一致。按 Canonical Train 和 Validation 对齐后的 108／12 个对话与 5,163／647 个话语 ID 同 CMERC 对应。槽 5 的视觉为 512 维，槽 3 和槽 4 均为 100 维。它证明 M³Net 引用的 DialogueRNN 确实公开了 512 维旧缓存，提取器训练细节和权重缺少发布证据 |
| [SenticNet 的 ICDM 工件](https://github.com/SenticNet/multimodal-fusion/blob/a47fed0c408cf384e22a382cd65270dcec92deae/iemocap-data.zip) | 另一份早期公开归档的视觉数组宽度也是 512。文件提供已提取数组，没有提取器权重 |

从公开的 M³Net 固定提交树可以找到模型入口、加载器和下游模型。作者 README 链接到预提取数据包和已训练 M³Net 图模型。CMN／DialogueRNN 发布了下游对话代码和预提取资产。Poria ACL 2017 库的 `models/video.h5` 已读取模型结构，输入为 `[N,63,100]`，由 Masking、Bidirectional、TimeDistributed 等层组成，属于消费话语特征的时序模型。该 HDF5 没有 Conv3D 或原始视频入口。 [M³Net README](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md) · [CMN 源码](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/CMN) · [Poria HDF5](https://github.com/declare-lab/contextual-utterance-level-multimodal-sentiment-analysis/blob/3874cf25a7fbda75df27ee65b297afa781d7f32c/models/video.h5)

## V2 候选参数

- 原生主候选 `cmn_style_100` 接收 `[N,3,16,32,32]` RGB，使用无 padding、stride 1 的 Conv3D(3→128, 5³)，最大池化用 3³、stride 3，随后 ReLU 与 100 维全连接 ReLU，读出分类器前的激活。128、5³、最大池化和激活来自 M³Net。3³ 和 100 维来自 CMN。ReLU、stride、输入大小和顺序的实现细节属于 V2 重建参数。可训练的六类头对应 LYX IEMOCAP 任务。
- `archive_interface_512` 保持同样的原生 3D 主干，独立训练式全连接层宽度设为 512。历史同语料缓存和 M³Net 维度字典支持将它列为接口候选。100 和 512 维是不同权重与不同表示空间。本次固定的是工程验收配方，尚未用训练后模型或 Validation 指标选择候选。
- 8 Hz 沿用已有 IEMOCAP 双栏审核的采样节奏。每块取 16 帧，相邻起点间隔 8 帧，末块右对齐。不足补最后一帧，单话语独立平均所有有效块的分类前向量。固定规则避免跨话语读取。短窗候选 `cmn_style_100_16fps` 将采样率增至 16 Hz 以保留更快的表情变化，块内时间跨度从约 2 秒改为约 1 秒，其他模型参数相同。每帧按宽高比缩到 32×32 带黑边的输入，RGB 除以 255，未拟合归一化参数。小尺寸使具有 128 个 5³ 核的浅层原型适合 CPU 验收。 [100 维配置](iemocap/cmn_style_100.json) · [512 维配置](iemocap/archive_interface_512.json) · [16 Hz 候选](iemocap/cmn_style_100_16fps.json)
- 解码使用原话语绝对时间，先缩放并带黑边到 512×288，检查中缝。以对话 ID 的动捕佩戴者和话语 ID 说话人区分左右栏，左栏对应佩戴者，要求中缝在至少 75% 帧达到强度与对比阈值。裁剪目标半幅，绕中缝留 2% 横向边界，垂直取 18% 至 82%。维持整个说话侧画面和 RGB。缺失或几何无法确认时输出显式无效标志和零占位。这里的验收覆盖目标栏定位，身份与检测质量另见专项审计。 [说话人匹配审计](SPEAKER_MATCHING_V2.md)

## 小样本和可复现运行

同一组 Canonical Train 前 8 条、Validation 前 8 条真实视频经过 FFmpeg 7.0.2 两次独立解码、选栏和前向，三套候选均通过。Train 左栏 6、右栏 2，Validation 左栏 2、右栏 6。输出分别为 `[8,100]`、`[8,512]` 和 `[8,100]` 的有限 float32 张量，保存字段没有标签。相同候选的两次独立运行得到同样的初始化、NPZ 和逐行 JSONL SHA-256。入口拒绝非 Train／Validation 输入和 V2 目录外的输出。随机种子 20261201 初始化的 NPZ 限定为工程验收，未用于判断情绪任务表现。 [验收收据](iemocap/SMOKE_EVIDENCE.json)

在实验工作树中，以下命令用固定的已登记 FFmpeg 和 PyTorch 1.13.1 运行。输出目录需为新的 V2 子目录。

```bash
decoder=features_reconstructed/assets/visual/venv/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
/data2/yb/conda_envs/cmerc-xp-repro/bin/python -B extractor_reconstruction_v2/iemocap/native_3dcnn.py \
  --config extractor_reconstruction_v2/iemocap/cmn_style_100.json \
  --manifest features_reconstructed/clean_smoke_input_manifest.jsonl \
  --canonical canonical_split/canonical_split_manifest.json \
  --ffmpeg "$decoder" --rows-per-role 8 --output features_reconstructed_v2/iemocap/cmn_new_smoke
```

| 可下载资产 | SHA-256 | 适用范围 |
| --- | --- | --- |
| Poria `IEMOCAP_features_raw.pkl.zip` | `0ef608da77b0a6f04c7ac4425ac289989e5ef14501482156d295909b66ab50e0` | 预提取缓存，内部 pickle `9b54a6c1c86d034088b2975ad40a8158ceef4dd116d92da2c1a75d36db1a2f25` |
| `DialogueRNN_features.zip` | `d18ac50b658267a9b17c3b61c5ff409764c94af8cb43b626c48ea43aa447b6b0` | 其中 IEMOCAP pickle 和 Poria 版本同字节 |
| SenticNet `iemocap-data.zip` | `55778aed7b5596b1506d829b97fbb8562866bad52026aed30fc2f00b6c345299` | 已提取缓存参考，内部 `video.pickle` 为 `a6389dff3a7f68eec2f9717a0a31f562d986414a6fbdade9843a569e680ffa10` |
| Poria ACL 2017 `models/video.h5` | `1ea88e6e8e278f929ac6827d342274e3bc1039212ecd2f1646e63a5e0efe5b57` | 下游时序模型 |

候选编码器缺少能证明网络形状、任务和数据暴露的公开权重。需要找到匹配的可核验 checkpoint，或在 Canonical Train 利用已知六类情绪标签拟合原生网络，随后用 Validation 选择配置和权重。冻结完成后，正式下游入口须接收实际的原生特征宽度，不能沿用发布训练脚本固定的 342 维视觉输入。 [整体生成决定](FINAL_RECONSTRUCTION_DECISION.md)
