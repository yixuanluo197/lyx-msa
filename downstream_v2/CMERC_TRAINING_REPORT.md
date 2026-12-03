# CMERC 正式训练报告

在 LYX V2 冻结特征上完成 IEMOCAP 和 MELD 各三个 Seed。IEMOCAP 每个 Seed 训练 80 轮，MELD 每个 Seed 训练 40 轮。最佳检查点按 Validation Weighted-F1 选择，同分取最早轮次。全部 12 份选模收据锁定后，才读取最终 Test 标签。 [协议](original_protocol.md)

使用同数据集、同 Seed 的新 M³Net Validation 最佳权重逐对话重算 Canonical Train 难度。CMERC 主网络遵循发布训练脚本独立初始化，使用该难度安排课程，并计算原始 HSCL 和置信度约束。 [原始协议](original_protocol.md)

| 数据集 | Seed | 最佳轮 | Validation Acc. | Validation W-F1 | Test Acc. | Test W-F1 | Test CEL |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 20261203 | 61 | 60.991 | 61.088 | 58.693 | 58.275 | 383.063 |
| IEMOCAP | 20261204 | 79 | 55.418 | 55.674 | 58.385 | 57.827 | 373.227 |
| IEMOCAP | 20261205 | 78 | 57.895 | 58.040 | 61.159 | 61.199 | 552.111 |
| MELD | 20261203 | 3 | 63.931 | 61.068 | 63.870 | 61.833 | 176.253 |
| MELD | 20261204 | 3 | 63.481 | 60.004 | 64.559 | 62.130 | 168.024 |
| MELD | 20261205 | 4 | 63.390 | 60.505 | 63.525 | 60.798 | 177.443 |

## 产物校验

| 数据集 | Seed | 最佳权重 SHA-256 | 日志 SHA-256 | Train 难度 SHA-256 |
|---|---:|---|---|---|
| IEMOCAP | 20261203 | `396fcec982817deda23b4ba635f150cc7b652624bad28033b75a58fe0b3efb82` | `ac8eb5fc6c1ed05a13febfcf4dfe53eef703d8d29dd7052fa10752f08f90e877` | `8936200bbdd87c85b581e9497bb0e532724212c718902c9d5f61b299ddc5c403` |
| IEMOCAP | 20261204 | `dc844f118aaf29bbe9b722b18d24de4bff5a83c2f5e55973fc216ba1771f9612` | `47eaf19483387cdb840fa77f9fe23f20480d9c08c73bdfd3da8757758d200a6c` | `52a9f69245cf144e8aad72bff5a5b04555f95d3cc90913084e371fec0de020b9` |
| IEMOCAP | 20261205 | `7e755b589bd5c142d5b95b4be072720cf35c98eec0c2531859f349d613c63983` | `9576c7c6a97f3798c5e4a4d7ac26606e80470d0965121eab267b42d3a065b5d9` | `c14c2165a284b254dacb53db2e183bfbb719609f7d6342dd7098a6f922bdfdfe` |
| MELD | 20261203 | `8666f0183865aad7e55fa9b60839b3631873fb6c6257eb0d824eb45dda04bd47` | `04b3538fc40684117ab40501ee5f1906387915bc8cfc56a082c8ed47d41de0f2` | `d3b84de8a499a7932b2967cd4a5808c7d518e04a1d736b56b29ed9c31a7af0da` |
| MELD | 20261204 | `9442e81d1bc2e8cdd20b2557f1fb53dd1186e5db3aa33a5c046991d90ec306b1` | `beaf9bd4eceaf144271375e14d4766631356be0208abaf23db3bced12b7aa233` | `a647115c1dfba300db74ecde395fb325394c0bebcb899bfbb2271e1979e2f732` |
| MELD | 20261205 | `3bd0424f983c838b35976484ccfbe087d2d1d02f3d788095d175b3358bd1fcf0` | `5991a1d90e06af45ac981e0e6d1872b06d3c49b673f05b06946b99c642225093` | `3f9a88f9b4faa935d95b28a07d845cec9c0967233c80f7d9b3fe4c8048c2b677` |

权重、逐轮日志、有效配置和带标签的最终评价归档留在独立实验目录。发布逐话语 CSV 保存 ID、顺序、监督掩码、预测类别和各类概率。 [产物索引](DOWNSTREAM_ARTIFACT_SHA256.json) · [分类指标](CLASSIFICATION_METRICS.csv) · [校准指标](CALIBRATION_METRICS.csv) · [逐话语预测](PER_UTTERANCE_PREDICTIONS/README.md)
