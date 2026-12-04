# LYX 混合特征 CMERC 训练收据

两库各完成五个 Seed。文本来自 LYX COSMIC 微调，音频和视觉读取 CMERC 发布缓存。每个进程使用一张本地 Titan Xp，采用 FP32。最佳权重取 Canonical Validation Weighted-F1 最高的最早轮次。IEMOCAP 沿用 901e1dd 的 cache 训练标签及共同 646 条已知标签选模口径，MELD 依据 1109 条发布缓存验证标签。 [对齐审计](HYBRID_FEATURE_ALIGNMENT_AUDIT.md) · [训练入口](train.py)

IEMOCAP 使用 80 Epoch，文本四组 BN，GRU，低频三层、高频四层，Dropout 0.5。MELD 使用 40 Epoch，低频和高频均三层，Dropout 0.4。两库共享 Adam、学习率 1e-4、权重衰减 3e-5、Batch Size 16 和发布 Padding。MELD Train 采用官方 SubsetRandomSampler，Validation 和 Test 固定发布遍历。

| 数据集 | Seed | 完成轮次 | 最佳轮次 | 选模 Validation W-F1 | 发布标签 Test W-F1 | 宿主 GPU | 峰值分配 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 20261203 | 80 | 43 | 69.468% | 66.719% | 3 | 546 |
| IEMOCAP | 20261204 | 80 | 33 | 68.800% | 67.300% | 0 | 539 |
| IEMOCAP | 20261205 | 80 | 77 | 64.097% | 67.060% | 2 | 535 |
| IEMOCAP | 20261206 | 80 | 51 | 68.003% | 68.367% | 3 | 536 |
| IEMOCAP | 20261207 | 80 | 47 | 67.893% | 64.566% | 0 | 535 |
| MELD | 20261203 | 40 | 10 | 64.626% | 64.688% | 0 | 367 |
| MELD | 20261204 | 40 | 8 | 65.011% | 65.143% | 1 | 368 |
| MELD | 20261205 | 40 | 16 | 65.218% | 64.486% | 2 | 368 |
| MELD | 20261206 | 40 | 9 | 63.782% | 64.690% | 3 | 367 |
| MELD | 20261207 | 40 | 8 | 64.396% | 64.667% | 1 | 367 |

特征清单 SHA-256 为 `aa1c64cd27ecbf1b9a7ddd1cfdc9486e1bb7181197fff7f1f9ea0e8a5357bf9c`。20 个 B 组模型以及 10 个历史 IEMOCAP A 组模型的 Test 选择锁 SHA-256 为 `b9163a61b11d9ea731ebc638ac7b11d4620db989c213880d34259102d986d4d4`。所有 B 组最佳权重在开封 Test 前均完成 Validation 重放。 [分类统计](HYBRID_CLASSIFICATION_METRICS.csv) · [校准统计](HYBRID_CALIBRATION_METRICS.csv)

## 检查点

| 数据集 | Seed | checkpoint_best.pt SHA-256 | checkpoint_last.pt SHA-256 | selection.json SHA-256 |
|---|---:|---|---|---|
| IEMOCAP | 20261203 | `ebca8aa312e6d29b171e3e29964d3a15d2f5a960221de9788c58b3c762875667` | `191406736c3d5d342dc0d683e1079720f71b66cf736cce0e02e2005a6c2b4cee` | `18901f1ec46be51c2d3e62ebf9dbdc1a134c8ed63948a3a67ee66e703e18f120` |
| IEMOCAP | 20261204 | `2ef85c9d53dbcdab270ceeb5e6e6ab455222bbea8814f53a652ea057c3f0446e` | `fa9c0775aee93cf86aa7b58dbdf6c1850c5805e1dd7236394658aa2e694ccead` | `6f276d2618696418a9a742b6bb631f40ef943866332cb10457dee6157a8fd358` |
| IEMOCAP | 20261205 | `4742d563fdb21bc647d0874e612ea8c6948ea120682867b953a346ae802b7491` | `8186bd9423cabcc3e997be4c6282592bc1a60b6a519aae64d857094ca1f6dff1` | `4a96061072343ab61207e9b9506dcf3341af7baa21e907e62520d1152398e97a` |
| IEMOCAP | 20261206 | `d3b559ee1e92ab1759affaedb81f019550ede1e95a592957a0f85d7356cc51a5` | `7e8b955cdb1936abd381549e165bc00d428f3daa0494b7b1e5892850d4c8c19e` | `ace30e76f013f1ee030485ea33eb0d9a817f48fc4de062e714580eeacfc2218b` |
| IEMOCAP | 20261207 | `6115146fd65d7cf95a4f129c2630289c1c20503f7ac317e7faed30ee42bcd67b` | `c0381010b750020ee7b7ef0a93d116ba6cfb8974c2eed34bde36bff069bb883e` | `06450ebbfd961909dfd5c831f90ef861a9507c954d125cb0ad61a97dbd471297` |
| MELD | 20261203 | `d815336655be9abdbae541c9083d949f7d5f7c471f63e336833fad6a81cf29bb` | `97fc52be8b6377feb37ede06e41afb9706ce1afb69747714d350bf6cade83b16` | `7b7cf6b61d8b4a06c42f9a3848bac416a67474bb866ba67a5ad613fd561afd62` |
| MELD | 20261204 | `9e5ff4142ecf1c747b6390c76474da33a391678d6dc781b32951079ecacaf042` | `43af6081c06fe582e2e0e84ffd724001891022e39c1c3ca40bbec528345a9628` | `eee4b4f72e7db1c32c1ffb0caaa89bd00d0714a0f95e6473a8b5dc134303da71` |
| MELD | 20261205 | `e5e12e4f1f5d22b0d9d87238d19dd3c4d527b60c88921b029906c89a7caadbba` | `c975d7031e0dea2cb9c6e3bee1f42bb560a6409e5ac27cc05cb22d7e1a73c7f4` | `00d448c285b9e9f2ca6cd15088b1c1b1b282766dafe843ab0842a9cf82726d58` |
| MELD | 20261206 | `570b95395f52e21c53ada7e2bdd3c60814f8c1c1ff9181a53296642323521ca1` | `f1ddae23a3faa3abf8ee00f3400b285a5fad3262ea7174b3b0e06ac2031956ce` | `1b639db420c684e3c145df68553eb3702fa8924266d152a384c9f66d0ec931db` |
| MELD | 20261207 | `299df1ed4898dc959d00b14745f683ab6d21b590f718b05a32afd1892c22c2da` | `03dabb6282febb16b9a1ce393621a37c7714e025166179dd68c2d4f773d7fa35` | `eb535ba43a4e790422ffab04eab6be3e27b12d3cb21caf188cd79c7decc6c921` |

## Train Difficulty

各 Seed 读取同 Seed 的混合输入 M³Net Validation 最佳权重，仅给 Canonical Train 对话计算五视图难度。CMERC 主模型独立初始化。课程比例为 IEMOCAP 0.15、MELD 0.4。原始置信约束权重分别为 0.005 和 0.002，模态及情境 HSCL 权重分别为 0.05 和 0.15。

| 数据集 | Seed | M³Net 最佳权重 SHA-256 | Train Difficulty SHA-256 |
|---|---:|---|---|
| IEMOCAP | 20261203 | `222320070c8a9fd2d263eb2a41bd499421a8055b393630c91f4719d325d34331` | `8e2aa19ed6f0221affc63238707b0766f2e746d7318005e891512564ee5977d0` |
| IEMOCAP | 20261204 | `9b03b045b51daacda365e4ec8006b82c531ce8edbfe922ab6e95561a6fa05602` | `635a4d326739b6c715bb4451d1a9a101124bc1ce8c88e1fdc0617fe0b5d4306a` |
| IEMOCAP | 20261205 | `a28ac7571986080d4fe6a891522b5927906c330ebc022daf2dcb1e8d492d5a9e` | `10bf797e6d486c8fa9b64be23bcbbca4fffa4755efe4573bec1dca218a49da3b` |
| IEMOCAP | 20261206 | `4a2a8412294241c1c855baf73e4f0c0ee7d67123b04c27eb4c5c02b39322b8d7` | `7802bf6f7b51952203aefeeeb301625003bdd997a064a8983c19883718f37d80` |
| IEMOCAP | 20261207 | `2ba12a5278bd1eb509f4e184846c9e86981e0064fcfc63c69ad2b0a7a252e3aa` | `516fe3d1d78f4e96c0bc85f8d3d0449cf29a5bb3f139acfc7122b8ced3bc0fe6` |
| MELD | 20261203 | `6a279da4d94a6bf94dca3648cd24c42df439ea37b13e00910fd94e6e4b41a14a` | `37fe299d81f4b9d42ba5db4d8a71fcc9b3c011696f25a8e6b1b450c12a5c2089` |
| MELD | 20261204 | `48d1d015952eca2ccb21451ffc1b9b60ab5b7654275c7e9f5faa4cdc3bfc1521` | `3972a97dd3c44c4d7e299c79ef04df8c7d1a4d0087cc2a41a060d811dc2300a8` |
| MELD | 20261205 | `2b88ca0c14f53aed11db550f5c5bef1b71b946916bef8220075afde232181e9f` | `f6d95788bb11af0029895a909023b93f029c097b1ee0e6477a057f12816aa331` |
| MELD | 20261206 | `af56e5e1e4b00f840d760628b18bdc3e948e9d135ecef092b67985f1ff372f25` | `c058a09305c95459b17650dda906fd152e96628b3ddb9f4c0db9b3a5ebae2eeb` |
| MELD | 20261207 | `34ab1f5cb2f0b5f6e9c5cbbf93b0e3b36c07e667f146b7827bc620d8ec304861` | `b10a00433186c4b89c0d704bcf195e7a4519be29029c22f5bce2e2cd7f3e048f` |

完整配置、逐轮日志、循环和 Adam 续训状态以及结果均在本地 `features_reconstructed_v2/hybrid_text_20261204/`。四个单卡 smoke 同时核验前向、反向、Adam 状态、CPU／CUDA RNG、轮次和恢复后 Validation 混淆矩阵。Smoke 权重留在独立目录。
