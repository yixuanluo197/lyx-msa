# 文本提取器实现

## 模型和资产

使用 Meta 发布的 Fairseq RoBERTa-Large 通用预训练权重，并从同一初始化分别构建 IEMOCAP 六分类和 MELD 七分类任务模型。COSMIC 任务权重缺失，因此重建训练的 checkpoint 归属 LYX。原预提取 pickle 只作此前的来源证据。 [Meta 预训练包](https://dl.fbaipublicfiles.com/fairseq/models/roberta.large.tar.gz) · [COSMIC 固定源码](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction)

| 已核验资产 | SHA-256 |
| --- | --- |
| Meta roberta.large.tar.gz，655,283,069 B | `df81bda888a7ecaad29daec091e4c2bc034a21af558a5c341a96c8d2b04c7235` |
| 解包的 model.pt，710,895,042 B | `cd20a511b2f1ad1efc68b6e0d47c7a9bd611becf26b24f04f3378848e3c03801` |
| GPT-2 encoder.json | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |
| GPT-2 vocab.bpe | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| COSMIC 与 Meta 包中的同一份 dict.txt | `2c31c5b236661067fe8626775eb995ef5fe808ac87d2ad4a6ddbef68550f5cc6` |

COSMIC 的 GPT-2 BPE 预处理脚本和模型脚本连同上述 tokenizer 文件有独立 SHA-256。见本地 `features_reconstructed/assets/text/asset_manifest.json`。项目不修改系统环境，独立安装 Fairseq 0.12.2、Hydra 1.0.7、OmegaConf 2.0.6 到文本资产目录。底层用 Python 3.10.13、PyTorch 1.13.1+cu117、NumPy 1.26.4。OmegaConf 使用已验 SHA-256 的原版 wheel，规避现代 pip 不接受其旧依赖元数据的问题。原作者 Fairseq 运行环境的精确版本没有找到，本版本为可运行重建。 [运行环境脚本](text/bootstrap_env.sh) · [资源核验脚本](text/bootstrap_assets.py) · [Fairseq 0.12.2 发布](https://pypi.org/project/fairseq/0.12.2/)

## Canonical 输入和拟合

仅拟合已冻结清单的 Train，按 Validation Accuracy 选择 checkpoint。现有 canonical ID 和时间排列由根级原始输入清单提供。IEMOCAP 的 51 条 Train、1 条 Validation 的原始未知情绪跳过监督和选择，仍保留为待提取的有效话语。MELD 的 9,989 个 Train 和 1,109 个 Validation 都有标签。二进制 Fairseq 数据目录仅含 `train` 和 `valid`。 [固定划分](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [实现入口](text/run.py)

| 数据集 | Train / Validation 有监督话语数 | 轮数 | LR / dropout | 重建更新数 / warmup |
| --- | ---: | ---: | --- | --- |
| IEMOCAP | 5,112 / 646 | 30 | 1e-6 / 0.2 | 4,800 / 288 |
| MELD | 9,989 / 1,109 | 30 | 1e-5 / 0.1 | 9,390 / 563 |

沿用 COSMIC 的 microbatch 8、梯度累计 4、max tokens 5,000、512 个 tokenizer 位置、Adam `(0.9, 0.98)`、epsilon `1e-6`、weight decay 0.1、多项式学习率调度、Validation Accuracy 选模。两套不同分类头分别拟合。更新数按固定 Train 有监督样本数重新计算。Fairseq native CLI 以单卡显式配置执行。预处理使用原 GPT-2 BPE 和词典。MELD 保留 COSMIC 的 ASCII ignore 策略，IEMOCAP 保留 Unicode。重建将单条输入中的换行折叠为空格并按 BPE 脚本去除两端空白，避免换行改变话语对应。日志保留训练/验证样本、实际 CLI、模型、代码和输入数据摘要。 [IEMOCAP 上游参数](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_iemocap.sh) · [MELD 上游参数](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh)

## 冻结推理和运行路径

冻结所有参数并在 `eval`、`inference_mode` 下运行。取 24、23、22、21 层的 BOS 位置，投影前保持各自 1024 维。长序列截断到 512 个位置并保留末尾 EOS。下游消费前不平均四层。输出无 pickle 的 NPZ，包含 `dialogue_id`、`utterance_id`、`utterance_index`、`features` Float32 `[N,4,1024]`、`valid`、`missing_reason`，并附输入清单和模型 SHA-256。Test 和完整数据集推理入口验证正式 Validation-selected checkpoint 的收据及散列。 [上游特征提取](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py)

biggpu 的隔离目录为 `/home/qinjinghui/lyx_extractor_reconstruction_20261130/text`。保留代码、独立环境、验证集选择的 `checkpoint_best.pt` 与用于续训的 `checkpoint_last.pt`。日志路径为 `logs/DATASET_STAGE_ACTION_UTC.log`，有伴随的设备与退出记录。宿主机 GPU 0/1 的 UUID 与 PCI 地址逐项核对后才启动。已测试 Torch 1.13.1 完整 UUID 字符串在该机呈现零可见设备，使用 PCI 顺序下的数值索引并通过 CUDA runtime 的 PCI 地址与 NVML 所见地址核对身份。 [远端启动脚本](text/remote_training.sh)

## 小样本验收和正式拟合

通用初始化模型在本机对根清单中 227 条非 Test 话语完成前向。四个样本集合都保留真实 ID 和时序，输出 Float32，所有值有限，同一批重复前向得到逐元素相等结果。

| 数据集 | Train 样本形状 | Validation 样本形状 |
| --- | ---: | ---: |
| IEMOCAP | `[80,4,1024]` | `[108,4,1024]` |
| MELD | `[21,4,1024]` | `[18,4,1024]` |

两个模型分别在 GPU 上用 32 条 Canonical Train 话语完成一次优化器更新，并用每个类各一条 Canonical Validation 话语完成选模检查。两个 `checkpoint_best.pt` 均可重新载入。各取两条真实 Validation 话语重新提取，输出 `[2,4,1024]` Float32，复跑逐元素相等。完整特征生成须等待正式权重和项目统一验收。

每个数据集另取两条真实 Train 话语比较单条与批量推理，ID 完全一致，最大绝对差分别为 `2.86e-6` 和 `1.97e-6`。正式提取固定 CPU Float32、每批最多 8 条及 4 个 Torch 线程，以便按同一配置复跑。

两套正式拟合于 2026-11-30 16:12 UTC 在 `biggpu` 启动，`lyx_text_iemocap_formal` 使用宿主 GPU 0，`lyx_text_meld_formal` 使用 GPU 1。以完整轮次内的 1.53–1.55 和 1.64–1.65 updates/s 及实际检查点写入估算，IEMOCAP 约 65–75 分钟，MELD 约 105–120 分钟。训练时的完整 best/last 文件各约 5.3 GiB。断点恢复只使用兼容的完整 `checkpoint_last.pt`，包括优化器、调度器和迭代器状态。 [训练入口](text/run.py) · [运行包装](text/remote_training.sh)

IEMOCAP 已完成 30 轮、4,800 次更新，进程耗时 4,268 秒。Validation Accuracy 为 50.6% 的第 26 轮、第 4,160 次更新被选中。MELD 已完成 30 轮、9,390 次更新，进程耗时 6,827 秒。Validation Accuracy 为 63.9% 的第 3 轮、第 939 次更新被选中。两项均正常退出。原始 best/last 位于 biggpu，紧凑推理包及全部正式分片已经复核。 [正式冻结与完整权重摘要](EXTRACTOR_FINAL_FREEZE_REPORT.md) · [30 轮训练和验证收据](FEATURE_MANIFEST.json)

拟合完成后，`bundle.py` 从通过 SHA-256 收据验证的 `checkpoint_best.pt` 导出独立推理包。它保留训练得到的 Float32 权重、原分类头、模型配置、训练选模收据、两个字典及 tokenizer，并移除优化器张量和 Fairseq 0.12.2 在载入时自动重建的派生投影副本。单包实际约 1.52 GiB。两个数据集均用实际拟合的 smoke checkpoint 验证过，从完整和紧凑检查点提取的数组逐元素相等。正式续训仍使用原拟合目录。 [推理打包](text/bundle.py) · [Fairseq 派生投影加载源码](https://github.com/facebookresearch/fairseq/blob/v0.12.2/fairseq/modules/transformer_layer.py)

远端 `lyx_text_finalize` 在两个正式选模收据生成后分别冻结推理包，再用 227 条共有 Train/Validation 话语按同样接口复测。通过后本机 `lyx_text_sync_frozen` 下载两个紧凑包和小样本并复核 SHA-256。正式推理包位于 `features_reconstructed/assets/text/frozen/<数据集>`，正式权重的小样本复测位于 `features_reconstructed/assets/text/final_smoke/<数据集>/text`。 [冻结复测](text/finalize.py) · [本机同步](text/sync_frozen.sh)

完整 Train、Validation 和 Test 的提取由项目统一批准。文本入口逐项核对 `extractor_config.json`、`asset_hash_manifest.json`、完整原始输入 JSONL、固定划分、打包模型和收据的 SHA-256。根级批准完成后运行以下命令。它为两套数据分别建立持久任务，已完成的分块在恢复时会重新校验后复用。

```bash
python3 -B CMERC/extractor_reconstruction/text/run_full_remote.py \
  CMERC/features_reconstructed --wait
```

完整文本数组和旁附的运行收据分角色保存在 `features_reconstructed/<数据集>/text/`。收据绑定原始输入、配置、模型、特征分块及运行代码 SHA-256。 [完整文本提取入口](text/run_full_remote.py) · [分块核验](text/export_full.py)
