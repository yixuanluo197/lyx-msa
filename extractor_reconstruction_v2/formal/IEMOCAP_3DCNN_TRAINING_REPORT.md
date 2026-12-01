# IEMOCAP 原生 3D-CNN 训练报告

**48×48、100 维为 V2 方法级主候选。** 两组分辨率、两个宽度都完成了各自的 12 轮训练。主候选有 CMN 上游方法支持，保留 512 维权重作档案接口对照。

沿用 V2 原生网络。128 个 `5×5×5` Conv3D 核和最大池化由 M³Net 补充材料描述，`3×3×3` 池化及 100 维全连接读出由 CMN 提供同类上游证据。512 维作为早期视觉缓存接口对照。两个宽度的全连接层均由 Train 学习，冻结后在分类器前取激活。 [M³Net 补充材料 A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf) · [CMN §4.1.3](https://aclanthology.org/N18-1193.pdf) · [V2 证据登记](../IEMOCAP_3DCNN_RECONSTRUCTION.md)

## 输入与优化

冻结的 Canonical Train 为 108 个对话、5,163 条话语，Validation 为 12 个对话、647 条。两部分共 5,810 条视频时间窗全部通过既有双栏几何规则。监督数据分别有 5,112 和 646 条，对应排除 51 和 1 条未知情绪。类顺序为 `hap, sad, neu, ang, exc, fru`。Train 类计数为 `[400,771,1221,831,593,1296]`，样本权重按 Train 频率平方根的倒数计算并归一化。几何有效率只说明裁剪规则通过，不等于人脸匹配准确率。 [输入准备](iemocap/prepare_video.py) · [V2 匹配审计](../SPEAKER_MATCHING_V2.md)

裁剪顺序使用原视频时间窗、8 Hz RGB、目标说话侧和原 V2 归一化。每条话语按 16 帧、步长 8 构造局部候选窗，训练每轮对每条有标签话语确定性地抽一个窗。Validation 使用全部 2,406 个窗，先逐话语平均 logits 再计算指标。由于分类器为线性层，这与平均原生嵌入再分类等价。训练固定种子 20261201、12 轮、batch 64、AdamW、学习率 0.0003、权重衰减 0.0001 和余弦调度。两候选共享训练批次及窗抽样顺序。最佳 checkpoint 按 Validation macro F1、weighted F1、较早轮次依次排序。训练使用 FP16 AMP，Validation 和冻结复跑使用 FP32。 [固定协议](iemocap/protocol.json) · [训练实现](iemocap/fit.py)

32×32 为原 V2 候选分辨率。因两候选第一次的选中权重 Accuracy 均低于 Validation 多数类参照，另执行一组同协议的 48×48 灵敏度检查。它属于观察初次 Validation 结果后的追加对照，保留两组各自的收据。唯一直接变更是空间分辨率，由原生展平接口引起的全连接参数量变化随之记录。输入记录逐对话核对，两组角色、身份、帧数、标签与缺失状态相同。 [48 像素输入配置](iemocap/reference_48px.json) · [追加协议](iemocap/protocol_48px.json)

## Validation 选模

| 训练分辨率 | 原生宽度 | 模型参数 | 选中轮次 | Accuracy | Macro F1 | Weighted F1 | 逐轮耗时总和 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 100 | 4,196,034 | 3 | 17.80% | 15.36% | 15.69% | 40.57 s |
| 32×32 | 512 | 21,285,382 | 3 | 18.58% | 14.64% | 14.98% | 44.01 s |
| 48×48 | 100 | 10,084,034 | 12 | 18.27% | 15.60% | 17.21% | 117.81 s |
| 48×48 | 512 | 51,431,942 | 11 | 17.96% | 15.89% | 17.25% | 121.77 s |
| Train 多数类参照 | — | — | — | 26.63% | 7.01% | 11.20% | — |

48×48 在每个宽度内都提高了 Macro F1 与 Weighted F1。该组有分辨率与全连接参数量的共同变化，无法单独归因于更多像素。在这一组内，512 维的 Macro F1 多 0.29 个百分点，Weighted F1 多 0.04 个百分点。100 维是公开 CMN 的原生读出宽度，参数更少，因此保留为主候选。单种子的小幅差异不足以支持该档案接口分支更优的结论。

四个模型的 Accuracy 均低于固定预测 Train 最常见类别 `fru` 的参照。主候选在 `hap` 上 F1 为 0.00%，各类性能不均衡。这里冻结的是经测试、可复现的方法候选；留出的分类结果对性能主张形成明确限制。训练和 Validation 逐轮记录及混淆矩阵可单独复核。 [训练证据与 SHA-256](iemocap/TRAINING_EVIDENCE.json)

## 接口判定

M³Net 与 CMERC 的公开训练入口均为视觉设置 `denseface:342`。两库源码同时有历史别名 `3DCNN:512`，通常接入下游的 `D_m_v` 可配置线性层。100 维对应 CMN 指定的全连接表示，512 维与早期发布缓存宽度相符。公开 342 维输入权重无法原样消费任一 V2 分支。未来新输入使用冻结的实际宽度显式配置下游 `D_m_v`，其余对话、顺序及缺失字段继续沿用 Canonical；这里不执行下游训练。 [M³Net 训练入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L399) · [CMERC 图模型](../../model_cm.py)

## 冻结复验与保存

两组分辨率的四个最佳权重均通过严格加载。对每个模型各取固定 Train 8 条和 Validation 8 条，用两次独立 FFmpeg 解码和 CPU FP32 前向回放。每组的 NPZ 及行级收据逐字节一致，四组输出均为有限 float32，形状与 100／512 维读出各自一致。主候选的记录如下。其他权重、每轮指标以及 32×32 的原始程序 SHA-256 汇总在训练证据。 [复跑校验](iemocap/verify_evidence.py) · [四个候选的逐轮收据](iemocap/TRAINING_EVIDENCE.json)

| 48×48 100 维文件 | SHA-256 |
| --- | --- |
| `runs/100/frozen_best.npz` | `b716ed19de19b73e32ec674b6fd75b95c174d1dcee4847be1fc989ac7e5d2434` |
| `runs/100/checkpoint_best.pt` | `68e0dfa57f4c8e90ea259e878b5d7bccda33ca0a0ca704b3d2cb081d05bcdf4f` |
| `runs/100/checkpoint_last.pt` | `fe93c71994d7d0b8364627e7a243d19e49459c75d0dca98274b001a3e0e422a8` |
| `runs/100/epoch_metrics.jsonl` | `d7d0dcc2d3b16cbfe463582d2b94296e5ae20a31c3cb2fb96bec9f3d77dbae9e` |
| `runs/100/training_receipt.json` | `5fb7163c6296243b1102a6b7d1ae69587eb85327f79d47d64437705e02609a90` |
| `smoke/frozen_smoke_receipt.json` | `677d002f35c51ac44114807b94236b2c539a70e0112b7756438074c1889a9ac9` |

上表路径相对 `features_reconstructed_v2/formal/iemocap/sensitivity48/`。两组训练均在 `biggpu` 上以 GPU 1 跑 100 维、GPU 7 跑 512 维，实际 GPU 信息、种子、软件版本与源码哈希写入训练收据。两套缓存的 120 个对话、全部 5,810 条话语边界及身份均一致。32×32 已运行版本的精确源码副本保存在 `features_reconstructed_v2/formal/iemocap/source_baseline/`。

## 运行入口

预处理、两宽度训练及冻结复验的输入、配置与权重都有 SHA-256。已完成的运行按独立目录保存 best、last、无 pickle 的冻结推理权重、逐轮指标、日志及退出收据。正式批次与 Test 不属于本报告覆盖的特征输出。

- 预处理输入为固定的 `features_reconstructed/train_validation_input_manifest.jsonl`、Canonical 清单和 V2 已登记的 FFmpeg 7.0.2。输出分别为 `features_reconstructed_v2/formal/iemocap/cache` 与 `.../sensitivity48/cache`。 [预处理入口](iemocap/prepare_video.py)
- 缓存就绪后调度两宽度，每项均核对健康卡 UUID 和宿主机编号。追加对照通过参数 `sensitivity48` 指明，远程路径为 `biggpu:~/lyx_v2_native_iemocap_20261201/`。 [调度脚本](iemocap/launch_biggpu.sh)
- 将对应 `runs/` 和 `logs/` 同步到本地同名 V2 运行目录后，用固定 Train/Validation 小样本清单逐角色从原始媒体进行独立复跑。若为 48×48 两路须提供追加协议和参考配置。 [冻结复验入口](iemocap/frozen_smoke.py)
