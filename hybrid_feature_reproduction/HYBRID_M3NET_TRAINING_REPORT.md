# LYX 混合特征 M³Net Baseline 训练收据

两库各完成五个 Seed。文本来自 LYX COSMIC 微调，音频和视觉读取 CMERC 发布缓存。每个进程使用一张本地 Titan Xp，采用 FP32。最佳权重取 Canonical Validation Weighted-F1 最高的最早轮次。IEMOCAP 沿用 901e1dd 的 cache 训练标签及共同 646 条已知标签选模口径，MELD 依据 1109 条发布缓存验证标签。 [对齐审计](HYBRID_FEATURE_ALIGNMENT_AUDIT.md) · [训练入口](train.py)

IEMOCAP 使用 80 Epoch，文本四组 BN，GRU，低频三层、高频四层，Dropout 0.5。MELD 使用 40 Epoch，低频和高频均三层，Dropout 0.4。两库共享 Adam、学习率 1e-4、权重衰减 3e-5、Batch Size 16 和发布 Padding。MELD Train 采用官方 SubsetRandomSampler，Validation 和 Test 固定发布遍历。

| 数据集 | Seed | 完成轮次 | 最佳轮次 | 选模 Validation W-F1 | 发布标签 Test W-F1 | 宿主 GPU | 峰值分配 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 20261203 | 80 | 56 | 68.608% | 66.586% | 0 | 406 |
| IEMOCAP | 20261204 | 80 | 67 | 69.561% | 65.391% | 2 | 406 |
| IEMOCAP | 20261205 | 80 | 35 | 66.058% | 65.503% | 3 | 406 |
| IEMOCAP | 20261206 | 80 | 55 | 71.155% | 65.139% | 2 | 406 |
| IEMOCAP | 20261207 | 80 | 30 | 70.104% | 67.307% | 0 | 406 |
| MELD | 20261203 | 40 | 7 | 65.195% | 64.769% | 0 | 303 |
| MELD | 20261204 | 40 | 5 | 64.692% | 64.946% | 1 | 304 |
| MELD | 20261205 | 40 | 5 | 65.263% | 64.912% | 2 | 303 |
| MELD | 20261206 | 40 | 38 | 63.981% | 64.463% | 3 | 304 |
| MELD | 20261207 | 40 | 8 | 65.374% | 64.806% | 1 | 303 |

特征清单 SHA-256 为 `aa1c64cd27ecbf1b9a7ddd1cfdc9486e1bb7181197fff7f1f9ea0e8a5357bf9c`。20 个 B 组模型以及 10 个历史 IEMOCAP A 组模型的 Test 选择锁 SHA-256 为 `b9163a61b11d9ea731ebc638ac7b11d4620db989c213880d34259102d986d4d4`。所有 B 组最佳权重在开封 Test 前均完成 Validation 重放。 [分类统计](HYBRID_CLASSIFICATION_METRICS.csv) · [校准统计](HYBRID_CALIBRATION_METRICS.csv)

## 检查点

| 数据集 | Seed | checkpoint_best.pt SHA-256 | checkpoint_last.pt SHA-256 | selection.json SHA-256 |
|---|---:|---|---|---|
| IEMOCAP | 20261203 | `222320070c8a9fd2d263eb2a41bd499421a8055b393630c91f4719d325d34331` | `d431f67511d64629510ad9306543b138e2d1120ec87a40093ab0f67cbe5f642a` | `57189b5b2fda3e370c700c1cea990e3b23e28afc5bd39521a6d792e534fc4695` |
| IEMOCAP | 20261204 | `9b03b045b51daacda365e4ec8006b82c531ce8edbfe922ab6e95561a6fa05602` | `eaf3530e1a2af5d9e00e569e7fbf2eff752dcccc812b2d51e52d42e5d42d1316` | `0525f53c08be38d5493b3353209b30695d34b8684f06d4e094ef480347c96b43` |
| IEMOCAP | 20261205 | `a28ac7571986080d4fe6a891522b5927906c330ebc022daf2dcb1e8d492d5a9e` | `d9d90dfb76fb0ab7f49a2438cc583f4460d32ab7f74eb5205a5757086a29420b` | `c10df8a731a7491985874b9face0dd8b703dda9b93fd46cae06555010e5c74d9` |
| IEMOCAP | 20261206 | `4a2a8412294241c1c855baf73e4f0c0ee7d67123b04c27eb4c5c02b39322b8d7` | `e37d69eeed3878bc7806f6c24d083e46605fa7ce824ba760d174bea27f6f5a13` | `7257b38532718ebd9b570a66ae2528637cc91e9b468ccb8d8fbfa0e676d4509e` |
| IEMOCAP | 20261207 | `2ba12a5278bd1eb509f4e184846c9e86981e0064fcfc63c69ad2b0a7a252e3aa` | `ba610f72634e36e2ca9155d7cd2c9e7e321f2ad573da0afd12c4a0f0d56afca0` | `822eff1b6b1502f470de8ab8322a65cf6f70347531d9e8f2c0afbdbeb23ee913` |
| MELD | 20261203 | `6a279da4d94a6bf94dca3648cd24c42df439ea37b13e00910fd94e6e4b41a14a` | `cf7df0052e0074656c7bd0d99306df34b51eddfba8145d544bbafb8b4f2f13ad` | `6aaa5bc8133074542373a76bc591af17a46ee0c991bb2444990ea3a7ac17711d` |
| MELD | 20261204 | `48d1d015952eca2ccb21451ffc1b9b60ab5b7654275c7e9f5faa4cdc3bfc1521` | `d3a5416c2dff219426fefc0e0faa0cff48c50fba3d522b3f8f3ac838efbe46db` | `bda0a946edc2af5658081596aeb30a0bdfd9cc6556af57d51ad7c7bc97e60e2a` |
| MELD | 20261205 | `2b88ca0c14f53aed11db550f5c5bef1b71b946916bef8220075afde232181e9f` | `89d8ab346c9104cadbb7b5825be8def10ddc006285104f4a90e09b16ad059bb9` | `f12c973d1030e2246f0b1cf9918a0425524b147d7c2e64756a2066d694d8a8cd` |
| MELD | 20261206 | `af56e5e1e4b00f840d760628b18bdc3e948e9d135ecef092b67985f1ff372f25` | `10771aa9cbf02e41811d6a3d44d531fe7f3c3bf549b3a4e35d7026226298a167` | `51f4b0213099f8d51b5f2158870e8532d4f58f2f1d6ff7d12e5939b7aa47b310` |
| MELD | 20261207 | `34ab1f5cb2f0b5f6e9c5cbbf93b0e3b36c07e667f146b7827bc620d8ec304861` | `5b48c0912a0b5285792e2143be18106e1f1d29befc44a8666e888aaffd01be74` | `a8f807c205df34698384b91fcf95f91d3aafe3a0f0401d2b7615e084aafc6c7f` |

完整配置、逐轮日志、循环和 Adam 续训状态以及结果均在本地 `features_reconstructed_v2/hybrid_text_20261204/`。四个单卡 smoke 同时核验前向、反向、Adam 状态、CPU／CUDA RNG、轮次和恢复后 Validation 混淆矩阵。Smoke 权重留在独立目录。
