# 原始文本形容词遮蔽 Pilot

本实验仅使用 Canonical Validation。固定 IEMOCAP D、MELD MinMax B 的 20 组 Validation-selected 权重、上下游输入和 Clean E1。选样和构造遮蔽均在下游推理前完成。 [固定协议](protocol.json) · [试验结果](../reports/text_adjective_masking_pilot/) · [Clean E1 参数](../confidence_calibration/clean_e1/E1_PARAMETERS.json)

## POS 与遮蔽

- 原始 IEMOCAP 转写和情绪标注，以及 MELD Dev CSV，与发布的 Validation 文本特征逐条核对。以 Dialogue ID、Utterance ID 和源话语索引对齐到历史图模型顺序。
- 使用已有 spaCy 3.7.2、`en_core_web_sm` 3.7.1。POS 为 `ADJ`、全字母且有完整可见 byte-BPE 范围的表面词位可遮蔽。固定保留负向依存词、否定词表、标为 advmod 的成分、封闭列表的程度标记和标点。词性模型把程度成分误标为 ADJ 时，保护规则仍然生效。情绪形容词同样符合规则。拆分词或混合标点词位按表面偏移和 BPE 对齐结果处理，排除无法验证整词边界的词位。
- Mild 从有效 ADJ 词位用固定随机种子抽取，逐版本遮蔽一个，最多保留五份不同输入。Strong 取同句全部合格词位。若两个条件生成相同输入，只编码一次，同时保留条件归属。Matched Random 对应每个 ADJ 版本，从同句话的 `NOUN`、`PROPN`、`VERB` 中按同词数和最小总 byte-BPE 宽度误差选取，随机打破并列。记录无合格对照的情况。
- RoBERTa 使用冻结 Fairseq 字典中核验出的 `<mask>` 和固定 GPT-2 byte-BPE。普通 `model.encode()` 会把字面 `<mask>` 当正文切词。此处先将原文按同一 BPE 转成完全一致的 ID，通过字符坐标找到目标片段，再插入一个真实 mask ID。保留标点和其余 BPE ID。EOS 仍位于 512 个位置内，超过该容量的原文退出候选。
- 同一句话的 COSMIC RoBERTa 最后四层 BOS 各 1024 维。原导出器按对话将独立话语组成 batch，话语之间无文本注意力。因此遮蔽只改目标行的文本特征。原始 M³Net/CMERC 是上下文模型，仍按原 Validation batch 重做整个目标对话的推理，其余同 batch 对话保持原输入。音频和视觉特征及有效性掩码逐位复用。
- Cohen 等提供词性遮蔽和等词数随机对照的依据。此处的输入是冻结 COSMIC RoBERTa，使用其字典 mask 和固定 Validation 配对推理。行为公式使用 CaliDist 的 μ 与 Appendix J.2 绝对值 δ。 [Cohen et al. (2023)](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2023.1091443/full) · [CaliDist Appendix J.2](https://arxiv.org/html/2606.05799v1#A10.SS2)

## 复算原 Validation

从仓库根目录运行。使用已有冻结下游环境、已有 spaCy 环境和已验证的远程 Fairseq 环境。配置中的资产路径由既有本地来源收据和环境变量定位。私有产物在 `text_adjective_masking_pilot/local/`。重复运行使用一个新的本地子目录，报告也应生成到独立位置。

```bash
stage=text_adjective_masking_pilot/local/replay
report="$stage/reports"
"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.pilot inputs --stage "$stage"
"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.assets inputs \
  --output "$stage/pos_inputs.jsonl" --receipt "$stage/source_validation.json"
"$SPACY_PYTHON" -B -m text_adjective_masking_pilot.assets pos \
  --input "$stage/pos_inputs.jsonl" --output "$stage/pos_tokens.jsonl" \
  --receipt "$stage/pos_receipt.json"
"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.pilot pos-requests --stage "$stage"

# 为 IEMOCAP 和 MELD 分别运行 plan。
python -B -m text_adjective_masking_pilot.remote plan --dataset "$DATASET" \
  --request "$stage/${DATASET}_pos_request.json" --output "$stage/${DATASET}_plan.json" \
  --host "$COSMIC_HOST" --python "$COSMIC_PYTHON" --pythonpath "$COSMIC_PYTHONPATH" --stage "$COSMIC_STAGE"
"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.pilot select --stage "$stage" --reports "$report"

# 为两个数据集各运行一次 extract，使用原 COSMIC 服务器上的健康 GPU。
python -B -m text_adjective_masking_pilot.remote extract --dataset "$DATASET" \
  --request "$stage/${DATASET}_extract_request.json" --output "$stage/${DATASET}_text_features.npz" \
  --host "$COSMIC_HOST" --python "$COSMIC_PYTHON" --pythonpath "$COSMIC_PYTHONPATH" --stage "$COSMIC_STAGE" \
  --gpu "$COSMIC_GPU" --gpu-uuid "$COSMIC_GPU_UUID"

# 先跑 Seed 20261203，验证通过后再跑其余四个固定 Seed。
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" \
  "$TORCH_PYTHON" -B -m text_adjective_masking_pilot.pilot infer --stage "$stage" --dataset "$DATASET" --seed "$SEED" \
  --gpu "$GPU" --gpu-uuid "$GPU_UUID"

"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.verify --stage "$stage" --reports "$report"
"$TORCH_PYTHON" -B -m text_adjective_masking_pilot.analysis \
  --predictions "$stage/PREDICTION_RESPONSES.jsonl" --output "$report" \
  --local "$stage/analysis" --require-complete
"$TORCH_PYTHON" -B -m pytest -q -p no:cacheprovider text_adjective_masking_pilot/tests
```

每条本地预测记录含完整概率、原 Top-1 类概率、最大概率、margin、正确性、冻结 E1 概率及身份/版本。按上述 `analysis` 命令生成分组比较。双人标签保持性审核填写各库本地 `*_HUMAN_REVIEW.csv`，尤其检查否定、程度、对话指代和相反情绪线索。不确定样本留作待审。 [逐行审核步骤、示例与双人合并规则](HUMAN_REVIEW_GUIDE.md)
