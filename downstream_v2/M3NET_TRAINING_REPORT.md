# M³Net Baseline 正式训练报告

在 LYX V2 冻结特征上完成 IEMOCAP 和 MELD 各三个 Seed。IEMOCAP 每个 Seed 训练 80 轮，MELD 每个 Seed 训练 40 轮。最佳检查点按 Validation Weighted-F1 选择，同分取最早轮次。全部 12 份选模收据锁定后，才读取最终 Test 标签。 [协议](original_protocol.md)

保留发布的 GRU、超图与多频图融合主干。IEMOCAP 的视觉输入使用 C100。缺失音频或视觉从投影、图交互和融合传播中排除，仍保留原话语、说话人和时间槽位。 [M³Net 掩码实现](M3NET_MASK_IMPLEMENTATION.md)

| 数据集 | Seed | 最佳轮 | Validation Acc. | Validation W-F1 | Test Acc. | Test W-F1 | Test CEL |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | 20261203 | 71 | 59.598 | 58.975 | 59.371 | 59.630 | 493.043 |
| IEMOCAP | 20261204 | 64 | 56.502 | 55.679 | 56.658 | 56.283 | 419.536 |
| IEMOCAP | 20261205 | 47 | 58.514 | 57.975 | 59.248 | 59.193 | 489.780 |
| MELD | 20261203 | 2 | 62.669 | 59.420 | 64.023 | 61.407 | 142.703 |
| MELD | 20261204 | 2 | 63.751 | 60.594 | 63.908 | 61.353 | 172.019 |
| MELD | 20261205 | 2 | 63.571 | 59.945 | 64.789 | 61.781 | 145.158 |

## 产物校验

| 数据集 | Seed | 最佳权重 SHA-256 | 日志 SHA-256 | Train 难度 SHA-256 |
|---|---:|---|---|---|
| IEMOCAP | 20261203 | `c02c88ee14b5de1d5c1872e41a867fa8eb1c85bbc22cb7c17c0a244917152771` | `79071f5a5defb508f963873b162f9e2fb02685a4d07c84adc42e5df5935fa8d9` | `—` |
| IEMOCAP | 20261204 | `57bc5dcae44ab570a8817d5dfa4b044d379755c157c35c45a8cec39ce492d59e` | `626a19cb6c6e45a1b0647551a294067628959e288936c204ab8e75eeb60b9243` | `—` |
| IEMOCAP | 20261205 | `9339864e977e0136fa350a24e3033c840546015de498436dd995ce23f46888cb` | `d6b38ab52d1eed0b87a1590aca4c0b6ee95db63db50907a54e7daa4f2f4f9ad2` | `—` |
| MELD | 20261203 | `6c856239c615c24ab5f63521ff0cb38a6f1315639b61629d9fc04c2402c9006d` | `ec7c95a565fb8aa336eb80941bc7d5f2ff8a97a589f8e20ed2e1cf94c1749c88` | `—` |
| MELD | 20261204 | `6fc410b9ccd3cec28ec48c7e70afda7f0a325ba4c77733359f2832686c3b84bc` | `882c0da92cb1fddb6fa20cbd47debe28b8a956bfe686c5e0ef1129cb51fae23f` | `—` |
| MELD | 20261205 | `4c3e0bc4b35792a1a646f3431ba05292ff44f5d9082615fb8f9270e49e7d6ea8` | `56bd6329793da21c8f9d2cc4c7481baf79283b89112f324cccebd6819ac4c903` | `—` |

权重、逐轮日志、有效配置和带标签的最终评价归档留在独立实验目录。发布逐话语 CSV 保存 ID、顺序、监督掩码、预测类别和各类概率。 [产物索引](DOWNSTREAM_ARTIFACT_SHA256.json) · [分类指标](CLASSIFICATION_METRICS.csv) · [校准指标](CALIBRATION_METRICS.csv) · [逐话语预测](PER_UTTERANCE_PREDICTIONS/README.md)
