# MELD COSMIC RoBERTa-Large 微调收据

在 `biggpu` 完成 30 轮，Seed 为 `1`。Validation Accuracy 最高为 **63.9%（第 3 轮）**，第 30 轮为 59.8%。模型由 Meta 发布的 RoBERTa-Large 基础权重初始化，本次任务权重属于 LYX 重新微调版本。选模只使用 Canonical Validation。 [逐轮结果及 SHA-256](COSMIC_CHECKPOINT_SHA256.json)

## 生效训练配置

训练使用 COSMIC `roberta_train_meld.sh` 和原 `train.py`，7 分类，LR `1e-5`，Dropout `0.1`，attention dropout `0.1`，FP32，batch size `8`，update frequency `4`，max positions `512`，max tokens `5000`。优化器为 Adam，betas `(0.9, 0.98)`，epsilon `1e-6`，weight decay `0.1`。Fairseq `0.12.2`、PyTorch `1.13.1+cu117`、Hydra `1.0.7`、OmegaConf `2.0.6`。 [COSMIC 上游脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh) · [执行入口](run_official_train.py)

Canonical 有监督样本为 Train 9,989 条、Validation 1,109 条。根据同版本 Fairseq 迭代器，每轮 313 次优化器更新。Polynomial decay 的总更新从 9,364 调整为 9,390，warmup 从 562 调整为 563，沿用 6% 计算规则。其余适配为输入／模型／输出路径、CUDA 设备绑定和 JSON 日志。正式进程结束后用独立收据程序按 Fairseq v2 迭代器的「下一轮」语义核对权重保存轮次。 [划分对齐](CANONICAL_SPLIT_ALIGNMENT.md) · [权重核验入口](verify_checkpoints.py)

## 冻结权重与四层 BOS

| 权重 | 轮次 | 优化器更新 | SHA-256 |
|---|---:|---:|---|
| `checkpoint_best.pt` | 3 | 939 | `96438bd97b881eb2c8a363e6405e4bdeee34aa519aa9965cd4b904732f467b58` |
| `checkpoint_last.pt` | 30 | 9,390 | `31a442e40056d19f64d46a0027116b178500a82e1d8801554216afdae695570d` |

以 eval 模式冻结模型。沿用 COSMIC 的对话内批处理，并按 `[-1, -2, -3, -4]` 保存 BOS 的四层特征。以下是独立阶段的 `float32` 文本分片，覆盖全部 Canonical 话语。逐键和 SHA-256 复查均通过。Test 仅在两套权重和四条复用链验收后前向，所有 Test 的监督位均封存。 [COSMIC 四层提取脚本](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py) · [导出入口](export.py)

| 角色 | Dialogue | 输出形状 | 屏蔽监督条数 | 冻结后对话重复推理 |
|---|---:|---|---:|---|
| train | 1,038 | `9,989 × 4 × 1024` | 0 | 14 条逐位一致 |
| validation | 114 | `1,109 × 4 × 1024` | 0 | 2 条逐位一致 |
| test | 280 | `2,610 × 4 × 1024` | 2,610 | 3 条逐位一致 |

完整日志、训练收据、兼容补丁、环境和检查点位于 `biggpu:~/lyx_cosmic_official_20261204/runs/MELD/`。文本分片位于 `biggpu:~/lyx_cosmic_official_20261204/text_stage1/full/MELD/`。
