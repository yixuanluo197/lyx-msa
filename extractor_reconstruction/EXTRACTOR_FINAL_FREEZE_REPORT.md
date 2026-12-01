# 六条特征提取链正式冻结报告

基于 LYX 提交 `b365cd0` 启动的正式工作已完成。统一验收于 2026-11-30 18:12:24 UTC 放行冻结提取，2026-12-01 对权重、输入及产物重新校验。核验时既有训练均已完成，无需恢复检查点或新开训练。 [资产清单](EXTRACTOR_ASSET_MANIFEST.csv) · [六条提取链](SIX_PIPELINE_COMPLETION_MATRIX.csv)

## 文本

两库分别从 Meta 官方 Fairseq RoBERTa-Large 初始化，沿 COSMIC 的 GPT-2 BPE 和四路 BOS 取特征，任务权重由 LYX 用 Canonical Train 重建。Validation Accuracy 独立选模。原 COSMIC 任务检查点的身份仍未知。实测正式批配置为 Python 3.10.13、PyTorch 1.13.1+cu117、Fairseq 0.12.2、NumPy 1.26.4、CPU float32、batch 8、4 个 Torch 线程。 [文本实现和来源](TEXT_EXTRACTOR_IMPLEMENTATION.md)

| 数据集 | 完成轮数 / 更新 | Validation 最佳轮 / 更新 | 最佳 Accuracy | 启动到退出 |
| --- | ---: | ---: | ---: | ---: |
| IEMOCAP | 30 / 4,800 | 26 / 4,160 | 50.6% | 4,268 秒 |
| MELD | 30 / 9,390 | 3 / 939 | 63.9% | 6,827 秒 |

完整 `checkpoint_best.pt` 与用于同配置续训的 `checkpoint_last.pt` 均保留在实验机，四个文件重算 SHA-256 后与训练及冻结记录相符。紧凑推理包保留模型参数、分类头及 tokenizer，移除优化器等仅训练所需的状态。

| 数据集 | 原始 best SHA-256 | 原始 last SHA-256 | 正式推理包 model.pt SHA-256 |
| --- | --- | --- | --- |
| IEMOCAP | `2ab0eca8c6aa99890b45ba3ab77a08874693c73b0b4367070cca4e126fee01af` | `04e24be6eb0ae84c38163cf888cb3611d8c714c3fc03316f6f1debef6d516532` | `dbaaed147376439ae4e60ee4c93c0ee4567f00dc9a68b98df61e9681a58fe8bf` |
| MELD | `8d980819a952dbce91ef12d9555afbc4b066d4f9b4fa2c15dbf95aab291709be` | `6a712623ff9ebd5020ed29dc80a869d0901f9e32718acbb583e2e5af7786d73d` | `3b71c63d0e15e40d2fc4b813958928868d50e1201e802fc8d98a4d810db83349` |

原始训练收据 SHA-256 分别为 IEMOCAP `a74f6124a79119cdb7323a47701a90396a1028b681f62d695bcd74fc83ea5400` 和 MELD `ef215fbcfb8832961e237d5ba47a70912b8a645793e6810da83c315c88101cf3`。两份冻结推理包收据和 30 轮 Validation 证据可从特征清单追溯。正式模型在同一份 227 条 Train/Validation 话语上重新提取，四个共享分片均为有限 float32 `[N,4,1024]`，在相同批组织下复跑逐元素一致。 [正式特征清单](FEATURE_MANIFEST.json)

## 音频

IEMOCAP 固定 audEERING 官方 Linux 发布包 v3.0.2，包内二进制自报 v3.0.1。FFmpeg 7.0.2 将已有话语 WAV 统一到单声道 16 kHz PCM16，标准 `IS10_paraling.conf` 输出 1,582 个固定顺序字段。列名按 LF 拼接的 SHA-256 为 `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c`。三个正式分片全部有效。 [音频实现和资产](AUDIO_EXTRACTOR_IMPLEMENTATION.md)

MELD 的主要链路是 IS13 ComParE 6,373 个字段、只在 9,988 条有效 Train 音频上拟合的均值/总体标准差和 L2-SVM、1,611 个新坐标、双向 GRU 的 300 维拼接。对七类 one-vs-rest 的 L2 squared-hinge 原目标（含偏置惩罚，`C=.01`），实际采用向量化 L-BFGS-B，2,149 次迭代收敛，目标值为 106.87071305571818，最大绝对梯度为 `2.64e-5`。两次较慢的优化尝试均在 BiGRU 训练前结束，实际训练仅使用已核验的 Train-only 选择器。旧 HDF5 未用于新坐标。 [求解器源码](audio/select_primal_vectorized.py) · [音频实现](AUDIO_EXTRACTOR_IMPLEMENTATION.md)

MELD 新 BiGRU 在 9,988 条有效 Train 上完成 10 轮，1,108 条有效 Validation 选出第 4 轮，weighted F1 为 0.387413。保存选中的冻结编码器和十轮训练/选模记录。该运行的产物协议不产生独立的 last 或优化器续训文件。选择器 NPZ SHA-256 为 `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9`，含选择器的正式 BiGRU NPZ SHA-256 为 `f5e5537fe396443b649efa7da7461910ff40a57c976a99370c92c566bb627d9e`。两个音频配方的正式小样本从同一 227 条原始音频独立提取两次，结果逐元素一致。 [正式特征清单](FEATURE_MANIFEST.json)

## 视觉

两库共用固定 YuNet、FER+ ONNX 的 1,024 维分类前层和 342 维固定投影。冻结配置 SHA-256 为 `868c62086851336a2ced807fc308e1687d35bc75489e9a5a090281ce40c21744`。这是 LYX 的替代特征空间。IEMOCAP 通过中缝核验与演员侧别选轨，MELD 通过可见轨迹活动和音画同步选轨。无法确认的行保存有限全零向量、`valid=false` 和具体原因。共同小样本的独立 12 条视觉复跑逐元素一致，正式 Train/Validation 的视觉覆盖、匹配证据和限制单列。 [视觉实现](VISUAL_EXTRACTOR_IMPLEMENTATION.md) · [缺失模态审计](MISSING_MODALITY_AUDIT.md)
