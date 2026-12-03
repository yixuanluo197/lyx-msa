# IEMOCAP 官方特征 CMERC 训练报告

正式训练覆盖四组，每组五个固定 Seed，每次 80 Epoch。所有组使用官方三模态缓存和同一 Canonical 数据，按发布 Train 遍历和话语顺序组织批次。最佳权重由共同 646 条 Validation 的 Weighted-F1 决定，同分取最早。四组 Seed 20261203 先完成从 M³Net、难度到 CMERC 的端到端验收，通过后运行其余四个 Seed。

固定参数为两层双向 GRU、四路 BN、低频三层／高频四层、dropout 0.5、最多每批 16 个对话、Adam 学习率 1e-4、weight decay 3e-5、IEMOCAP 六类加权 NLL。 [正式配置](train.py)

每个 CMERC 从头初始化。课程难度来自同组、同 Seed 新训练的 M³Net Validation 最佳权重，逐一绑定 108 个 Train 对话。每轮取最低难度前缀，再恢复原遍历次序。比例从 0.15 逐轮增加，到第七轮覆盖完整 Train。HSCL、置信约束是 CMERC 原始训练损失。 [训练入口](train.py) · [前向复现](OFFICIAL_M3NET_FORWARD_RECONSTRUCTION.md)

| 组别 | Seed | 最佳轮 | Validation W-F1（共同） | Test W-F1（共同） | Test W-F1（缓存） | best SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| official_cache | 20261203 | 41 | 72.761 | 67.248 | 67.192 | `798bdd755c176127a7b3af1886aecae51d04d3741fe408fec6638f6169c13eb4` |
| official_cache | 20261204 | 71 | 70.751 | 67.534 | 67.480 | `1d4b4760faccb0ba46ed656b8097530ae94d2a89a6c2c68f88631e653f7b648e` |
| official_cache | 20261205 | 67 | 63.628 | 64.036 | 64.053 | `3ed3be91007953ac7da04cba2a2ac2889408e265b94448d19a646e4d3ddcbca3` |
| official_cache | 20261206 | 68 | 66.665 | 68.423 | 68.374 | `907de062f9506af55984f3e547fe5ecb226b0a9ffdbf0ac93e78b91bfaea3591` |
| official_cache | 20261207 | 49 | 68.956 | 67.337 | 67.288 | `639f2c7d9b76776ee1bfcd80e2f4eef4dc3046614b01e247f459b54724fb0381` |
| official_lyx | 20261203 | 58 | 69.264 | 67.111 | 67.056 | `dfa386e99ce0b4ae1b696198d5f1416765b84b4fce9c9cae6ba8139218b7b441` |
| official_lyx | 20261204 | 58 | 73.032 | 67.278 | 67.226 | `5c0d582c59c934891d60e38a899e0a6cd7a54a3754a842f8bd26755f7621f3ea` |
| official_lyx | 20261205 | 61 | 64.655 | 66.285 | 66.235 | `41ceec04bf473daa886cc7642acbcd55a3aac89d26a933824f49c37ebcc66618` |
| official_lyx | 20261206 | 59 | 69.811 | 69.814 | 69.760 | `75dbfe186ab4634276f15ed7daf57fe17763373bec82e2ea61202df6f025c8ab` |
| official_lyx | 20261207 | 51 | 71.057 | 67.941 | 67.892 | `a170920f573daa907398e810bed48b055695ae91711065b90c03d6bbef4f3f2e` |
| mask_cache | 20261203 | 48 | 71.638 | 65.707 | 65.650 | `eaf9148eb74868e17f26b1873780e747c63fc7279f71434d639e0f6cea2dd75b` |
| mask_cache | 20261204 | 53 | 70.250 | 67.136 | 67.081 | `00246ce465583cda9fa69899c42c3bb55dcee8894452b43af1f28c1f97d1e184` |
| mask_cache | 20261205 | 69 | 63.377 | 62.799 | 62.818 | `e56f33519a3e8201980ed41472c1d7f61aedabb76414bf138fa479ca3dff89a8` |
| mask_cache | 20261206 | 68 | 68.494 | 70.662 | 70.612 | `da4fbc646eeec38b7034ef0f36e9b926014a1d5c8463a7ad53bfe0848e1f1de0` |
| mask_cache | 20261207 | 65 | 68.564 | 65.978 | 65.930 | `c36126cc9d32e375c714af8355a11ae7bf2e8a9175f187a03e29897d3fa4d917` |
| mask_lyx | 20261203 | 72 | 70.626 | 67.030 | 66.974 | `737b5a993df08e9eb17b54dffa3037d76de2d6d55067d58433bf90915209fae4` |
| mask_lyx | 20261204 | 69 | 71.199 | 67.209 | 67.153 | `3fc59c8e2debcea2c41f2a18b2f52a60a6ca5464755fc7f785c301eac686acdb` |
| mask_lyx | 20261205 | 47 | 63.532 | 64.121 | 64.073 | `0e1a72c0df74b943e3eccb85af2673f0afbaeb1d3543a8843bde17fd7b702e8f` |
| mask_lyx | 20261206 | 54 | 73.119 | 69.433 | 69.379 | `397134cff447e43fb51cbc29ffc7f5e6539e4131cd4d6eac0c0d9252a9938c1e` |
| mask_lyx | 20261207 | 80 | 70.072 | 67.638 | 67.589 | `6aeb53c195c2fee325deee590c3062ae3ca58d1f8af5d7bd9fe399cfed19ccbd` |

## 已用课程首轮交集

按发布顺序稳定处理同难度的并列项，统计每个 Seed 的首轮 16 个对话交集。

| 配对 | 20261203 | 20261204 | 20261205 | 20261206 | 20261207 |
| --- | ---: | ---: | ---: | ---: | ---: |
| official_cache ／ mask_cache | 13 | 11 | 11 | 11 | 12 |
| official_lyx ／ mask_lyx | 12 | 11 | 11 | 8 | 11 |
| official_cache ／ official_lyx | 12 | 13 | 11 | 10 | 13 |
| mask_cache ／ mask_lyx | 12 | 10 | 10 | 10 | 12 |

这些计数使用已保存的 M³Net 难度表，描述条件变化如何传递到 CMERC 早期课程。

模型、末轮权重、有效配置、逐轮损失和选择收据按组与 Seed 保存。报告只发布分类指标及校验摘要。 [全量指标](OFFICIAL_IEMOCAP_CLASSIFICATION.csv) · [产物 SHA-256](OFFICIAL_RUN_SHA256.json)
