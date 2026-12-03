# IEMOCAP 官方 DenseFace 342 维特征恢复

已从 CMERC 官方发布的 `IEMOCAP_features.pkl` 恢复 **7,433 条话语的 342 维 DenseFace 特征**，对应 Canonical Split 的 151 个对话。原始文件仅以只读方式核验。本轮使用此前已核对字节的本地发布包副本，恢复输入与 CMERC README 的 Dropbox 归档成员一致。该文件亦与 MMGCN 公开文件字节相同。 [CMERC 发布说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [MMGCN 固定版本的原始文件](https://raw.githubusercontent.com/hujingwen6666/MMGCN/85732d984f70c1c84dd47c81aa97f1271397b899/IEMOCAP_features/IEMOCAP_features.pkl)

| 文件 | 实测字节数 | SHA-256 | 零基槽位 |
|---|---:|---|---|
| `IEMOCAP_features.pkl` | 72,216,498 | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` | 0 为逐对话话语 ID，1 为说话人，5 为视觉，7/8 为训练池和 Test |
| `iemocap_features_roberta.pkl` | 124,438,886 | `4bd60c581a5b7c70e217e18439f741b191605fbd6f2cf4dc1a6dcb7fcaa18f06` | 7/9/8 为 Train、Validation、Test 有序 Dialogue ID |

公开 CMERC 加载器从槽位 5 取得 `videoVisual`，用 `FloatTensor` 交给下游模型。源值是逐话语 `float64` 数组，每条恰好 342 维。恢复分片保留全部源数值及原始话语位置，对齐后按原始位置逆排序，与官方值逐位相同。重读分片后的 `float64` 值也通过逐位核验。正常下游输入使用 `float32`，三组实测强制转换后的往返数值误差为 **0**。三组所有坐标均有限。 [CMERC 加载器](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L50) · [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)

发布脚本实际为 IEMOCAP 选择 `denseface:342`。M³Net 补充材料的 3D-CNN 和代码中的 `3DCNN:512` 另有来源。此次恢复的是发布的冻结向量，可以核验其数值，不需要训练视觉提取器。原始 FER+ 权重、逐帧处理及话语级聚合仍缺乏可绑定到发布文件的证据。 [CMERC 维度入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [M³Net 维度入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L343) · [视觉来源审计](../audits/cmerc_feature_extractor_20261129/VISUAL_EXTRACTOR_AUDIT.md)

## 缺失约定

发布缓存中恰有 Train 19、Validation 2、Test 58 条全零向量。保存分片时原样保留这些零值，下游用 `released_all_zero_vector` 将其设为视觉不可用。全零是观测事实，产生零值的具体原始原因未知。使用共享观察条件时，原本有效但另一视觉版本无效的槽额外记录为 `excluded_by_shared_visual_mask`。话语保留在原时间位置，标签掩码独立于视觉掩码。 [对齐审计](OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md)

## 恢复入口

从仓库根目录使用已安装 NumPy 和 PyTorch 的 LYX 环境运行。`--output` 指向新的派生目标目录，该目录含三个带哈希的分片与恢复收据。源缓存、C100 资产、已锁定历史权重及官方全量特征不进入本次提交。

```bash
python -B -m iemocap_denseface_reproduction.data --feature-dir data \
  --output features_reconstructed_v2/denseface_20261203/aligned
```

本次恢复收据 SHA-256 为 `fdfc53cb493518ed6624e4b7245cf37bb54bbefc92ea0807a6e1a7e6a445e6a7`。独立运行生成的三个分片、收据和密封文件与本次发布逐字节相同。三个分片的 SHA-256、视觉有效话语数、对应输入清单和代码指纹见收据。 [恢复代码](data.py) · [恢复收据](OFFICIAL_ALIGNMENT_RECEIPT.json)
