# 文本提取器复核

两库继续使用 V1 已完成的 LYX RoBERTa-Large 任务权重。V2 将各自冻结的 Fairseq 推理包连同 BPE 文件、字典和收据按 SHA-256 校验后独立复制。推理包的 `model.pt` 分别为 IEMOCAP `dbaaed147376439ae4e60ee4c93c0ee4567f00dc9a68b98df61e9681a58fe8bf` 和 MELD `3b71c63d0e15e40d2fc4b813958928868d50e1201e802fc8d98a4d810db83349`。V1 比较已证明发布的四层文本缓存与 COSMIC 发布件字节一致。该缓存的两份历史任务权重仍缺可核验的下载。Meta 基础预训练包可以直接下载。 [Meta 基础包](https://dl.fbaipublicfiles.com/fairseq/models/roberta.large.tar.gz) · [历史文本资产核验](../audits/cmerc_feature_extractor_20261129/TEXT_EXTRACTOR_AUDIT.md)

## 微调参数

| 项目 | COSMIC 源码 | LYX 正式权重收据 |
| --- | --- | --- |
| IEMOCAP | 六类，30 epoch，LR 1e-6，dropout 0.2，4,840 步，warmup 290 | 六类，30 epoch，LR 1e-6，dropout 0.2，4,800 步，warmup 288 |
| MELD | 七类，30 epoch，LR 1e-5，dropout 0.1，9,364 步，warmup 562 | 七类，30 epoch，LR 1e-5，dropout 0.1，9,390 步，warmup 563 |
| 两库 | 8 句微批、梯度累积 4、上限 512 positions／5,000 tokens、Adam、polynomial decay、按 Accuracy 选最优 | 一致。Fairseq 0.12.2 中 `--max-sentences` 是 `--batch-size` 的别名 |

实际减小或增大总更新数源于 Canonical Train 的有监督样本量，每个 epoch 对批量 32 向上取整再乘以 30。Warmup 按 6% 向下取整。IEMOCAP Train 的 51 条未知标签从监督集排除，仍提取文本。正式拟合使用 seed 1、单设备，选择第 26 轮 IEMOCAP 权重和第 3 轮 MELD 权重。V2 审阅未发现需要重新拟合的实现问题。 [COSMIC IEMOCAP 脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_iemocap.sh) · [COSMIC MELD 脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh) · [LYX 逐轮收据](../extractor_reconstruction/FEATURE_MANIFEST.json)

## BOS 与下游归一化

BOS 为序列位置 0。官方 COSMIC 代码按 `[-1,-2,-3,-4]` 从 24 层模型取出四个宽 1024 的向量。V2 保存相同顺序的 `float32 [N,4,1024]`，话语各自分词，批处理只用于 padding。V1 采用 MELD 的 ASCII ignore、IEMOCAP 的 Unicode，并明确把 CR/LF 折成空格及将超限 token 截断后保留 EOS。最后两项属于 LYX 的可复现约定。 [COSMIC 提取示例](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py) · [LYX 提取入口](../extractor_reconstruction/text/run.py)

- CMERC §3.2 描述逐层 Layer Normalization 后平均，M³Net 附录 §A 描述归一化后平均。两份代码都让 loader 和训练入口传入四层，再由模型在输入投影前计算 `(r1+r2+r3+r4)/4`。 [CMERC 论文](https://doi.org/10.1145/3664647.3681515) · [M³Net 补充材料](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [CMERC forward](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L720-L744)
- `LN` 各层独立对每个话语的 1024 个特征归一化，带仿射参数。`BN` 各层在 `(B×T,1024)` 上做 BatchNorm，包含原实现的 padding 行。应使用对应下游权重的 `running_mean`、`running_var` 和仿射参数。`LN2` 在每段对话的 padded `(T,1024)` 上归一化且无仿射，受批内最大序列长度影响。`none` 对原四层直接平均。
- CMERC 与 M³Net 公开命令明确选 `--norm BN`，CLI 默认 `LN2`。复现已发布 checkpoint 时沿用其下游配置。论文方法对照可将 `LN` 作为独立配置。两个配置均消费相同未预先平均的 V2 四层文件。 [CMERC 复现命令](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L85-L117) · [M³Net 复现命令](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md#L21-L37)

## 有界小样本证据

两库各取固定 Train 8 和 Validation 8 条，共 32 条。每组正式权重独立推理两次为逐元素一致，且与 V1 样本身份和时序完全一致。同一权重、不同执行环境下与 V1 结果的最大绝对差为 `4.20e-5`。V2 在这些真实 BOS 批次中加入 padding，将四个归一化参考分支逐元素对比固定 CMERC 源码中的 forward 前缀，四个分支均通过。归一化比较使用明确的测试仿射和 BN 缓冲值，无训练或拟合。 [V2 下游参考实现](text/normalization.py) · [测试脚本](text/smoke.py) · [验收收据](text/SMOKE_EVIDENCE.json)

```bash
CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=features_reconstructed/assets/text/runtime/python \
  /data2/yb/conda_envs/cmerc-xp-repro/bin/python -B extractor_reconstruction_v2/text/smoke.py
```
