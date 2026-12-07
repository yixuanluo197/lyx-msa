# MELD V0 / 独立 V3 / Official DenseFace 特征一致性审计

`Train/Validation` · `PENDING_HUMAN_REVIEW` · `human_annotations=0`

本轮审计冻结 DenseFace 表示、话语对齐与独立 V3 覆盖。Official 是来源不同的参考表示，不是逐维真值。独立 V3 的每行必须来自无 V0 回填的独立编码来源；可复用已验证的独立 raw pool 并补编码缺失项，不能用 combined 继承 V0 的特征制造数值相等。

## 真实配对结果与研究判断

- train / common：配对 3073 条，cosine 均值 0.987382、MAE 0.0338455、RMSE 0.0668373、linear CKA 0.901946。这些值描述同话语在不同视觉处理路径下的表示差异。

- validation / common：配对 346 条，cosine 均值 0.989162、MAE 0.0323665、RMSE 0.0614907、linear CKA 0.917687。这些值描述同话语在不同视觉处理路径下的表示差异。

- train / old_only：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

- validation / old_only：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

- train / new_only：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

- validation / new_only：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

- train / both_invalid：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

- validation / both_invalid：配对 0 条，cosine 均值 不可估计、MAE 不可估计、RMSE 不可估计、linear CKA 不可估计。这些值描述同话语在不同视觉处理路径下的表示差异。

相同 encoder 的证据必须来自同一 crop 的 CPU/GPU 或实现回放比较。V0/V3 数值不同可能来自人脸选择、框/对齐、时间采样与池化，不能从不同 crop 的特征差异反推 encoder 错误。低 cosine 或非逐维相等也不能单独证明新表示失败。反之，真实独立编码可能恰好数值相等；这类行不能强制剔除，是否拷贝必须由无 V0 copy 的来源谱系证明。

是否统一 V3 与是否值得启动 CMERC 再训练须结合独立重算覆盖、配对分布偏移及冻结线性诊断一起判断。本轮没有训练 CMERC，也不以 Official 逐维相等作为接受标准。

同 crop encoder 核验的实际记录：

```json
{
  "sampling_seed": "MELD-V0-V3-same-crop-v1",
  "sample_utterances": 64,
  "sample_frames": 256,
  "sample_keys_sha256": "7b040a06d09b45b38b630586b1141f7a98ac06984d10e2b1b17245882f31e224",
  "input_crops_sha256": "25fd6cef110b1be4a55c13ae946fdaad879f321d59ddeac8fb2a8698ccb22bfa",
  "labels_used_for_selection": false,
  "pixels_publicly_uploaded": false,
  "status": "completed",
  "same_encoder_source": true,
  "experiment_code_sha256": "30544bd869e8f973ef7f9daeff2e90a8fef6493306294bb40e33b32029fc083c",
  "runtime": {
    "torch": "2.2.2+cu121",
    "numpy": "1.24.3",
    "cudnn_benchmark": false,
    "cudnn_deterministic": false
  },
  "checkpoint_sha256": "6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39",
  "model_source_sha256": "ce1127abb2d58d26e3b7966d0b8b14e5cbc6e9652525d48c309424cf89a1b54f",
  "checks": [
    {
      "device": "cpu",
      "physical_gpu": null,
      "gpu_uuid": null,
      "v0_batch_frames": 16,
      "v3_batch_frames": 32,
      "frame_outputs": {
        "shape": [
          256,
          342
        ],
        "max_absolute_error": 0.0,
        "mean_absolute_error": 0.0,
        "bitexact": true,
        "within_declared_tolerance": true,
        "atol": 1e-05,
        "rtol": 1e-05
      },
      "same_crop_pooling_roundoff": {
        "shape": [
          64,
          342
        ],
        "max_absolute_error": 2.384185791015625e-07,
        "mean_absolute_error": 6.0507406025160956e-09,
        "bitexact": false,
        "within_declared_tolerance": true,
        "atol": 1e-05,
        "rtol": 1e-05
      },
      "cpu_vs_device_v3_outputs": null,
      "frozen_state_sha256": "fe9c61807a313752b718706c6f7b755a8f953d840c7f21df807df66c1dcd08ad",
      "weights_changed": false,
      "training_performed": false
    },
    {
      "device": "cuda:0",
      "physical_gpu": 0,
      "gpu_uuid": "GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248",
      "v0_batch_frames": 16,
      "v3_batch_frames": 32,
      "frame_outputs": {
        "shape": [
          256,
          342
        ],
        "max_absolute_error": 0.0,
        "mean_absolute_error": 0.0,
        "bitexact": true,
        "within_declared_tolerance": true,
        "atol": 1e-05,
        "rtol": 1e-05
      },
      "same_crop_pooling_roundoff": {
        "shape": [
          64,
          342
        ],
        "max_absolute_error": 2.384185791015625e-07,
        "mean_absolute_error": 5.86120935282207e-09,
        "bitexact": false,
        "within_declared_tolerance": true,
        "atol": 1e-05,
        "rtol": 1e-05
      },
      "cpu_vs_device_v3_outputs": {
        "shape": [
          256,
          342
        ],
        "max_absolute_error": 2.384185791015625e-06,
        "mean_absolute_error": 7.649978335010881e-08,
        "bitexact": false,
        "within_declared_tolerance": true,
        "atol": 1e-05,
        "rtol": 1e-05
      },
      "frozen_state_sha256": "fe9c61807a313752b718706c6f7b755a8f953d840c7f21df807df66c1dcd08ad",
      "weights_changed": false,
      "training_performed": false
    }
  ],
  "all_within_tolerance": true,
  "interpretation": "Shared frozen Encoder source/state checked at V0 and V3 batch settings. Pooling test isolates two-stage float32 rounding; native crops/track choices are compared separately.",
  "human_review_status": "PENDING_HUMAN_REVIEW"
}
```

### 1. V0 和 V3 是否使用相同 DenseFace 编码器？

是。两条重建路径使用同一冻结 DenseFace 实现、权重和 342 维读出（权重 SHA-256 `6cd1876ef2bcc9872a5213dede6a6f077a42f74cf8039a6922f0aade5fad6c39`）。64 条 MELD 话语、256 张相同裁剪的实测中，同设备 V0 batch16 与 V3 batch32 的逐帧输出逐位相同。CPU 对 GPU 最大差为 `2.38×10⁻⁶`，不能写成跨设备零差；人工两组同裁剪的两阶段池化舍入最大差 `2.38×10⁻⁷`，均在预先声明的容差内。本轮没有训练 DenseFace。

### 2. 原生话语特征变化主要来自哪里？

主要来自输入人脸、对齐/选帧、轨迹和聚合规则，而非更换编码器。共同有效队列为 Train 3073、Validation 346；余弦中位数分别 `0.996404/0.996658`，逐维 Pearson 中位数 `0.929322/0.940121`，CKA `0.901946/0.917687`，表明高度相近，但原生话语向量没有一条逐位相同，也没有一条全部坐标在绝对 `1e-5` 内相等。

Validation 共同队列平均实际编码帧数由 `21.20` 降至 `15.10`；时间配对帧的加权框 IoU 为 `0.922619`，每话语均权 IoU 为 `0.910275`。V3 的 ASD 视频是 25 fps，DenseFace 却只编码实际检测到并对齐的观察帧，且每轨最多 32 帧，不能把 25 fps 误写成每秒编码 25 张脸。Validation 话语特征平均 L2 差 `0.879376`，相对 L2 差均值约 `11.44%`；差异明显大于同裁剪数值舍入。上述观测不能将选脸、对齐、采样和池化各自的因果贡献拆成百分比，框重合也不是人物身份正确率。

### 3. V3 与 Official 的差异是否意味着失败？

不意味着失败。主 B 比较在完全相同的 4200 条 Train、654 条 Validation 上进行。Validation 的 Official/V3 余弦中位数约 `0.292324`，逐维 Pearson 中位数约 `0.004345`；同队列坐标均值约 `0.09729/0.35192`、标准差 `0.27077/0.21879`、话语 L2 范数中位数 `5.2818/7.5421`，协方差结构也不同。Official 的历史权重和前端无法据这些向量绑定为当前 LYX 的同一个编码器，故不应要求逐坐标相等，也不能单独由低余弦认定 V3 无效。

在这一 B 队列、相同 Train 样本和各自 Train-only StandardScaler 下，单视觉固定 Ridge 的 Validation W-F1 为 Official `26.20%`、V3 `31.55%`（差 `+5.34` 个百分点）。这是表示可用性的描述性证据，不是 CMERC 性能、原论文复现成绩或人物匹配准确率。

### 4. 是否值得现在全部统一替换为 V3？

不建议直接全量替换正式输入。无 V0 保留的 V3-only 实际技术接受为 Train `6161/9989=61.68%`、Validation `691/1109=62.31%`，而不是前一轮混合 Combined 的约 71%。相对 V0，新增加了 `3088/345` 条，也失去了 `939/99` 条旧有效话语（旧有效队列的 `23.40%/22.25%`）。所有 Canonical 行仍被保留；这里的失去是视觉输入变为显式无效，并非删除话语或标签。

A 共同队列的自拟合线性 W-F1 为 V0 `31.47%`、V3 `31.19%`，没有本轮提升证据；差 `-0.28` 个百分点也没有被宣称统计显著。三方共同队列（2129 Train、332 Validation）中 V0/V3/Official 分别为 `31.36%/30.94%/23.96%`，不能与不同队列的 A/B 绝对分数混比。V3 扩大了技术覆盖，但质量收益尚不足以证明应替换所有旧有效输入。两版本来就是同一编码器空间，没有为了消除“编码器不同”而强制统一的必然性；保留 V0 或采用明确来源的混合候选仍可作为下一轮对照，不能当作本轮已经验证的最优方案。

### 5. 是否建议重新训练 MELD CMERC？

支持下一阶段预注册的小规模受控重训比较，但不能据本审计声称“兼容性上必须重训”或“重训后一定提升”。冻结 V0 的线性分类器和 Scaler 直接评估 V3 时，A 队列 W-F1 为 `33.15%`，没有观察到该线性代理的迁移崩溃；这也不能外推成旧 CMERC 可无损接入 V3。

建议先分层检查新增、丢失和共同有效话语，再在相同模型、划分、种子、文本/音频及训练协议下，分别隔离表示变化和视觉可用性变化：先用共同视觉 mask 控制帧表示差异，再比较各自原生 mask 的覆盖效应。若正式采用 V3，应以该数据版本的 Train 拟合预处理，并以受控 CMERC 对照确认效果。本轮只拟合了授权的七个视觉线性探针，没有训练或前向运行 CMERC、E1/E2。

### Train/Validation 漂移与证据边界

在 A 的相同有效队列上，V0/V3 的逐维直方图 JS 均值约 `0.01364/0.01338`，相对协方差漂移约 `0.20476/0.19052`。这是固定分箱下的描述性小差异，没有可靠性或显著性结论；各自 own_valid 队列人数不同，更不能据较低 JS 直接宣称 V3 更稳定。Validation 的独立 V3 按情绪覆盖率为 `55.0%–76.5%`，缺失并不均匀；该偏差也应进入后续对照。全部 4457 条 V0 有效话语的前端重放均与历史灰度裁剪和原因逐字节一致。匹配几何、表示相关和情绪线性探针仍不能替代独立目标脸/说话状态人工审核，最终状态保持 `PENDING_HUMAN_REVIEW`。

## 样本对齐与比较队列

| split | record_type | cohort | n_rows | n_canonical_rows | keys_equal | keys_unique | order_equal | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | cohort_counts | common | 3073 | 9989 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| train | cohort_counts | old_only | 939 | 9989 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| train | cohort_counts | new_only | 3088 | 9989 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| train | cohort_counts | both_invalid | 2889 | 9989 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| validation | cohort_counts | common | 346 | 1109 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| validation | cohort_counts | old_only | 99 | 1109 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| validation | cohort_counts | new_only | 345 | 1109 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| validation | cohort_counts | both_invalid | 319 | 1109 | 不可估计 | 不可估计 | 不可估计 | 不可估计 |
| train | source_key_alignment | full_canonical | 9989 | 不可估计 | True | True | True | verified |
| validation | source_key_alignment | full_canonical | 1109 | 不可估计 | True | True | True | verified |

逐话语对应使用完整 Canonical 键和顺序核验，公开文件只保留聚合计数与签名。共同有效、仅旧有效、仅新有效与双方无效分开统计；缺失特征的零向量不应混入共同有效队列的相似度。Official 比较还须与其自身有效 mask 取交集。

## V0 与独立 V3：同话语配对

| split | cohort | left | right | n_rows | n_dimensions | cosine_defined_rows | cosine_undefined_rows | cosine_mean | cosine_median | cosine_minimum | pearson_row_mean | mae | rmse | max_abs | row_l1_mean | row_l2_mean | linear_cka | bitwise_equal_rows | within_tolerance_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | common | v0 | v3 | 3073 | 342 | 3073 | 0 | 0.987382 | 0.996404 | 0.63521 | 0.954976 | 0.0338455 | 0.0668373 | 1.99758 | 11.5751 | 0.923157 | 0.901946 | 0 | 0 |
| validation | common | v0 | v3 | 346 | 342 | 346 | 0 | 0.989162 | 0.996658 | 0.72472 | 0.961688 | 0.0323665 | 0.0614907 | 1.2509 | 11.0694 | 0.879376 | 0.917687 | 0 | 0 |
| train | old_only | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |
| validation | old_only | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |
| train | new_only | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |
| validation | new_only | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |
| train | both_invalid | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |
| validation | both_invalid | v0 | v3 | 0 | 342 | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0 | 0 |

余弦/Pearson 未定义的行数须与有效分母一同解释。bitwise_equal_rows 与固定容差内行数仅描述数值接近程度，不是拷贝来源判定或接受门槛。中心化 CKA 描述整体表示结构，不等于逐话语匹配准确率。完整分位数、协方差比较和各维统计见 V0_V3_FEATURE_COMPARISON.csv；不因部分维度近似相同就宣称全表示一致。

## 所选框、帧与轨迹的几何对比

| split | cohort | n_cases | v0_geometry_verified_cases | geometry_comparable_cases | uncomparable_cases | matched_frames | v0_frame_matching_denominator | v3_frame_matching_denominator | utterance_mean_iou_n | box_iou_frame_weighted_mean | box_iou_utterance_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | common | 3073 | 3073 | 3073 | 0 | 40400 | 63840 | 46752 | 2990 | 0.9224 | 0.907814 |
| train | old_only | 939 | 939 | 0 | 939 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |
| train | new_only | 3088 | 0 | 0 | 3088 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |
| train | both_invalid | 2889 | 0 | 0 | 2889 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |
| validation | common | 346 | 346 | 346 | 0 | 4579 | 7335 | 5223 | 339 | 0.922619 | 0.910275 |
| validation | old_only | 99 | 99 | 0 | 99 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |
| validation | new_only | 345 | 0 | 0 | 345 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |
| validation | both_invalid | 319 | 0 | 0 | 319 | 0 | 0 | 0 | 0 | 不可估计 | 不可估计 |

n_cases 是该队列话语数，geometry_comparable_cases 是具备可比较几何记录的话语数；matched_frames 为时间邻近的一对一匹配帧数，其 V0/V3 帧分母分别列出。IoU 只在实际时间匹配帧上计算，frame-weighted 与 utterance-weighted 均值分开。utterance_mean_iou_n 是确有时间匹配帧的话语分母；不可比较或未匹配的样本不被赋零 IoU。这是所选框的几何重合，不是人工说话人匹配率。

| split | cohort | n_cases | v0_frame_count_n | v0_frame_count_mean | v3_frame_count_n | v3_frame_count_mean | v0_selected_track_count_n | v0_selected_track_count_mean | v3_selected_track_count_n | v3_selected_track_count_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | common | 3073 | 3073 | 20.7745 | 3073 | 15.2138 | 3073 | 1.03775 | 3073 | 1.02896 |
| train | old_only | 939 | 939 | 16.4239 | 939 | 0 | 939 | 1.02236 | 939 | 0 |
| train | new_only | 3088 | 3088 | 0 | 3088 | 15.3556 | 0 | 不可估计 | 3088 | 1.0149 |
| train | both_invalid | 2889 | 2889 | 0 | 2889 | 0 | 0 | 不可估计 | 2889 | 0 |
| validation | common | 346 | 346 | 21.1994 | 346 | 15.0954 | 346 | 1.02601 | 346 | 1.02601 |
| validation | old_only | 99 | 99 | 18.303 | 99 | 0 | 99 | 1.07071 | 99 | 0 |
| validation | new_only | 345 | 345 | 0 | 345 | 15.6261 | 0 | 不可估计 | 345 | 1.0087 |
| validation | both_invalid | 319 | 319 | 0 | 319 | 0 | 0 | 不可估计 | 319 | 0 |

帧数和轨迹数各自的 _n 是可观测话语分母，尤其旧轨迹数只统计可验证旧几何的话语，不能统一以 n_cases 解释。完整数量与可比较性见 CSV；同一句的轨迹碎片不当作不同真实人物。

| split | cohort | n_cases | selected_v3_tracks_with_any_sface_fallback | selected_v3_track_observation_sface_fallback_events | alignment_pixel_error_status |
| --- | --- | --- | --- | --- | --- |
| train | common | 3073 | 25 | 90 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| train | old_only | 939 | 0 | 0 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| train | new_only | 3088 | 98 | 835 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| train | both_invalid | 2889 | 0 | 0 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| validation | common | 346 | 4 | 25 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| validation | old_only | 99 | 0 | 0 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| validation | new_only | 345 | 9 | 32 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |
| validation | both_invalid | 319 | 0 | 0 | not_estimable_without_all_V3_selected_gray_crops; no synthetic pixel error assigned |

SFace fallback 事件覆盖所选轨迹内全部观测，不是至多 32 个实际编码 crop 中的精确事件数；缺少全部 V3 所选灰度 crop 时，逐像素对齐误差不可估计，不能补成零误差。

## Official 对比：参考而非接受门槛

优先报告 all_joint_valid 中 official→v3 的完整共同有效主比较；其它共同/旧有/新增分层及 official→v0 行作为参考单独标识。

| split | cohort | left | right | n_rows | n_dimensions | cosine_mean | cosine_median | pearson_row_mean | mae | rmse | linear_cka | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | all_joint_valid | official | v3 | 4200 | 342 | 0.291571 | 0.296745 | -0.00124622 | 0.360728 | 0.431433 | 0.225119 | reference_only_no_acceptance_gate |
| validation | all_joint_valid | official | v3 | 654 | 342 | 0.29014 | 0.292324 | -0.00482426 | 0.361386 | 0.431358 | 0.0555398 | reference_only_no_acceptance_gate |
| train | all_joint_valid | official | v0 | 2786 | 342 | 0.296655 | 0.301722 | 0.0113212 | 0.364151 | 0.435354 | 0.248944 | reference_only_no_acceptance_gate |
| train | both_invalid | official | v0 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| train | both_invalid | official | v3 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| train | common | official | v0 | 2129 | 342 | 0.298693 | 0.303353 | 0.0124028 | 0.364112 | 0.433781 | 0.248708 | reference_only_no_acceptance_gate |
| train | common | official | v3 | 2129 | 342 | 0.295152 | 0.298458 | 0.00290145 | 0.363353 | 0.432389 | 0.256253 | reference_only_no_acceptance_gate |
| train | new_only | official | v0 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| train | new_only | official | v3 | 2071 | 342 | 0.28789 | 0.294737 | -0.00551005 | 0.35803 | 0.430448 | 0.195591 | reference_only_no_acceptance_gate |
| train | old_only | official | v0 | 657 | 342 | 0.290049 | 0.295073 | 0.00781658 | 0.364276 | 0.440411 | 0.25067 | reference_only_no_acceptance_gate |
| train | old_only | official | v3 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| validation | all_joint_valid | official | v0 | 421 | 342 | 0.291985 | 0.295119 | 0.00520301 | 0.363852 | 0.435819 | 0.0445658 | reference_only_no_acceptance_gate |
| validation | both_invalid | official | v0 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| validation | both_invalid | official | v3 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| validation | common | official | v0 | 332 | 342 | 0.293326 | 0.294935 | 0.00602863 | 0.364299 | 0.434884 | 0.0578343 | reference_only_no_acceptance_gate |
| validation | common | official | v3 | 332 | 342 | 0.289994 | 0.292423 | -0.0039659 | 0.362811 | 0.432258 | 0.0552974 | reference_only_no_acceptance_gate |
| validation | new_only | official | v0 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |
| validation | new_only | official | v3 | 322 | 342 | 0.290291 | 0.292176 | -0.00570928 | 0.359918 | 0.430429 | 0.0687404 | reference_only_no_acceptance_gate |
| validation | old_only | official | v0 | 89 | 342 | 0.286982 | 0.295562 | 0.00212319 | 0.362182 | 0.439288 | 0.0633389 | reference_only_no_acceptance_gate |
| validation | old_only | official | v3 | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | reference_only_no_acceptance_gate |

Official 的历史编码流程、人物选择和预处理不等同于本轮独立 V3。对其相似或不相似仅作参考，不能据此强迫 V3 改成相同数值，也不能把低相似度当作恢复错误或 encoder 错误的直接证据。

## 特征分布与 Train/Validation 漂移

| split | source | cohort | n_rows | n_dimensions | coordinate_mean | coordinate_std | coordinate_minimum | coordinate_maximum | row_l2_mean | row_l2_median | row_std_mean | row_std_median | zero_norm_rows | constant_dimensions | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | official | official_v3_common | 4200 | 342 | 0.0979853 | 0.272068 | 0 | 3.68108 | 5.2694 | 5.2885 | 0.267475 | 0.268302 | 0 | 0 | estimable |
| train | v3 | official_v3_common | 4200 | 342 | 0.350672 | 0.220733 | 0 | 3.22696 | 7.63791 | 7.55214 | 0.215384 | 0.212401 | 0 | 0 | estimable |
| validation | official | official_v3_common | 654 | 342 | 0.0972925 | 0.270773 | 0 | 3.6046 | 5.23814 | 5.2818 | 0.265929 | 0.268521 | 0 | 0 | estimable |
| validation | v3 | official_v3_common | 654 | 342 | 0.351918 | 0.21879 | 0 | 2.89714 | 7.64059 | 7.5421 | 0.213762 | 0.211096 | 0 | 0 | estimable |
| train | official | both_invalid | 1725 | 342 | 0.0924445 | 0.263248 | 0 | 3.6046 | 5.03813 | 5.12576 | 0.256159 | 0.260805 | 0 | 0 | estimable |
| train | v0 | both_invalid | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| train | v3 | both_invalid | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| train | official | common | 2129 | 342 | 0.0978288 | 0.271518 | 0 | 3.68108 | 5.26651 | 5.27478 | 0.267368 | 0.267773 | 0 | 0 | estimable |
| train | v0 | common | 3073 | 342 | 0.355302 | 0.223697 | 0 | 3.36315 | 7.7393 | 7.66282 | 0.218524 | 0.215225 | 0 | 0 | estimable |
| train | v3 | common | 3073 | 342 | 0.353922 | 0.220252 | 0 | 3.34598 | 7.68425 | 7.60374 | 0.215098 | 0.21203 | 0 | 0 | estimable |
| train | official | new_only | 2071 | 342 | 0.0981463 | 0.272632 | 0 | 3.42969 | 5.27237 | 5.30319 | 0.267586 | 0.268705 | 0 | 0 | estimable |
| train | v0 | new_only | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| train | v3 | new_only | 3088 | 342 | 0.345177 | 0.221497 | 0 | 3.51195 | 7.56071 | 7.47099 | 0.216048 | 0.213405 | 0 | 0 | estimable |
| train | official | old_only | 657 | 342 | 0.0977187 | 0.271917 | 0 | 3.59778 | 5.25911 | 5.21033 | 0.266969 | 0.265161 | 0 | 0 | estimable |
| train | v0 | old_only | 939 | 342 | 0.352599 | 0.237579 | 0 | 3.43715 | 7.83069 | 7.71635 | 0.231755 | 0.22698 | 0 | 0 | estimable |
| train | v3 | old_only | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| train | official | own_valid | 6582 | 342 | 0.0965066 | 0.26978 | 0 | 3.68108 | 5.20776 | 5.24188 | 0.264459 | 0.266197 | 0 | 0 | estimable |
| train | v0 | own_valid | 4012 | 342 | 0.35467 | 0.227025 | 0 | 3.43715 | 7.76069 | 7.67434 | 0.221621 | 0.218103 | 0 | 0 | estimable |
| train | v3 | own_valid | 6161 | 342 | 0.349539 | 0.22092 | 0 | 3.51195 | 7.62233 | 7.53458 | 0.215574 | 0.212607 | 0 | 0 | estimable |
| validation | official | both_invalid | 271 | 342 | 0.0923344 | 0.259932 | 0 | 3.12478 | 4.97987 | 5.07012 | 0.252858 | 0.256885 | 0 | 0 | estimable |
| validation | v0 | both_invalid | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| validation | v3 | both_invalid | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| validation | official | common | 332 | 342 | 0.0970968 | 0.270758 | 0 | 2.86121 | 5.24101 | 5.24472 | 0.26616 | 0.266121 | 0 | 0 | estimable |
| validation | v0 | common | 346 | 342 | 0.355257 | 0.22406 | 0 | 2.49536 | 7.74379 | 7.63215 | 0.218988 | 0.216206 | 0 | 0 | estimable |
| validation | v3 | common | 346 | 342 | 0.353416 | 0.218769 | 0 | 2.89714 | 7.66443 | 7.57997 | 0.213736 | 0.211084 | 0 | 0 | estimable |
| validation | official | new_only | 322 | 342 | 0.0974943 | 0.270789 | 0 | 3.6046 | 5.23518 | 5.30981 | 0.26569 | 0.268779 | 0 | 0 | estimable |
| validation | v0 | new_only | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| validation | v3 | new_only | 345 | 342 | 0.349188 | 0.218518 | 0 | 2.71041 | 7.59484 | 7.50287 | 0.213515 | 0.210916 | 0 | 0 | estimable |
| validation | official | old_only | 89 | 342 | 0.0981849 | 0.272757 | 0 | 2.82514 | 5.27649 | 5.28675 | 0.267805 | 0.265721 | 0 | 0 | estimable |
| validation | v0 | old_only | 99 | 342 | 0.349277 | 0.237812 | 0 | 2.662 | 7.78027 | 7.64698 | 0.231381 | 0.227445 | 0 | 0 | estimable |
| validation | v3 | old_only | 0 | 342 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_no_valid_rows |
| validation | official | own_valid | 1014 | 342 | 0.0960457 | 0.268105 | 0 | 3.6046 | 5.17248 | 5.22022 | 0.2626 | 0.264187 | 0 | 0 | estimable |
| validation | v0 | own_valid | 445 | 342 | 0.353926 | 0.227205 | 0 | 2.662 | 7.7519 | 7.63357 | 0.221745 | 0.21675 | 0 | 0 | estimable |
| validation | v3 | own_valid | 691 | 342 | 0.351305 | 0.218654 | 0 | 2.89714 | 7.62968 | 7.53416 | 0.213626 | 0.210922 | 0 | 0 | estimable |

Official 与 V3 的分布主比较使用 official_v3_common 的相同样本；own_valid 是各自不同的有效队列，只作各来源描述，不能直接判断哪条表示更好。

| source | cohort | n_train | n_validation | js_divergence_mean | js_distance_mean | wasserstein_mean | validation_outside_train_envelope_fraction_mean | relative_covariance_difference | covariance_shift_status | standardized_mean_shift_undefined_dimensions | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | common | 3073 | 346 | 0.0136389 | 0.115933 | 0.0124868 | 0.000777474 | 0.204755 | estimable | 0 | estimable |
| v0 | old_only | 939 | 99 | 0.0444502 | 0.209082 | 0.0204523 | 0.00191978 | 0.273612 | estimable | 0 | estimable |
| v0 | new_only | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_empty_train_or_validation |
| v0 | both_invalid | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_empty_train_or_validation |
| v0 | own_valid | 4012 | 445 | 0.0107288 | 0.10265 | 0.011535 | 0.000532229 | 0.171199 | estimable | 0 | estimable |
| v3 | common | 3073 | 346 | 0.0133758 | 0.114653 | 0.012268 | 0.000566204 | 0.190525 | estimable | 0 | estimable |
| v3 | old_only | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_empty_train_or_validation |
| v3 | new_only | 3088 | 345 | 0.0139502 | 0.116951 | 0.0144393 | 0.000466141 | 0.15046 | estimable | 0 | estimable |
| v3 | both_invalid | 0 | 0 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | not_estimable_empty_train_or_validation |
| v3 | own_valid | 6161 | 691 | 0.00710675 | 0.0836404 | 0.0097547 | 0.000160798 | 0.110758 | estimable | 0 | estimable |
| v3 | official_v3_common | 4200 | 654 | 0.00788984 | 0.0880839 | 0.0105339 | 0.000277197 | 0.119292 | estimable | 0 | estimable |
| official | common | 2129 | 332 | 0.0140097 | 0.11722 | 0.00379836 | 0.000801451 | 0.197422 | estimable | 0 | estimable |
| official | old_only | 657 | 89 | 0.0468189 | 0.21412 | 0.00549807 | 0.00351534 | 0.284437 | estimable | 0 | estimable |
| official | new_only | 2071 | 322 | 0.0142775 | 0.118553 | 0.00342952 | 0.000708292 | 0.160172 | estimable | 0 | estimable |
| official | both_invalid | 1725 | 271 | 0.0175009 | 0.131121 | 0.00495981 | 0.000485531 | 0.14054 | estimable | 0 | estimable |
| official | own_valid | 6582 | 1014 | 0.00445381 | 0.0660989 | 0.00230102 | 7.78574e-05 | 0.0856555 | estimable | 0 | estimable |
| official | official_v3_common | 4200 | 654 | 0.00694832 | 0.0826011 | 0.00268232 | 0.000201191 | 0.152114 | estimable | 0 | estimable |

分布和漂移的各维记录保存在 FEATURE_DISTRIBUTION.csv。固定分箱及标准化参数仅由 Train 拟合；Validation 的超界观测保留在尾部桶。JS divergence 与 sqrt(JS) distance 分开，协方差差异与样本分母一起解释。分布偏移不自动等于有害偏移；是否影响预测需结合固定线性诊断。

## 独立统一 V3 覆盖

| split | method | cohort | emotion | total | accepted | coverage | v0_accepted | retained_v0_cohort_independently | independently_recomputed | reused_v0_rows | new_vs_v0 | lost_vs_v0 | invalid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | independent_v3_only | full_canonical | 不可估计 | 9989 | 6161 | 0.616778 | 4012 | 3073 | True | 0 | 3088 | 939 | 3828 | technical_candidate_only |
| train | independent_v3_only | emotion_aggregate | neutral | 4710 | 2850 | 0.605096 | 1790 | 不可估计 | 不可估计 | 0 | 1507 | 447 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | surprise | 1205 | 676 | 0.560996 | 526 | 不可估计 | 不可估计 | 0 | 305 | 155 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | fear | 268 | 189 | 0.705224 | 106 | 不可估计 | 不可估计 | 0 | 104 | 21 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | sadness | 683 | 482 | 0.70571 | 296 | 不可估计 | 不可估计 | 0 | 237 | 51 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | joy | 1743 | 1000 | 0.573723 | 668 | 不可估计 | 不可估计 | 0 | 498 | 166 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | disgust | 271 | 173 | 0.638376 | 111 | 不可估计 | 不可估计 | 0 | 87 | 25 | 不可估计 | 不可估计 |
| train | independent_v3_only | emotion_aggregate | anger | 1109 | 791 | 0.713255 | 515 | 不可估计 | 不可估计 | 0 | 350 | 74 | 不可估计 | 不可估计 |
| validation | independent_v3_only | full_canonical | 不可估计 | 1109 | 691 | 0.623084 | 445 | 346 | True | 0 | 345 | 99 | 418 | technical_candidate_only |
| validation | independent_v3_only | emotion_aggregate | neutral | 470 | 278 | 0.591489 | 181 | 不可估计 | 不可估计 | 0 | 141 | 44 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | surprise | 150 | 85 | 0.566667 | 61 | 不可估计 | 不可估计 | 0 | 41 | 17 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | fear | 40 | 22 | 0.55 | 13 | 不可估计 | 不可估计 | 0 | 12 | 3 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | sadness | 111 | 74 | 0.666667 | 47 | 不可估计 | 不可估计 | 0 | 38 | 11 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | joy | 163 | 99 | 0.607362 | 62 | 不可估计 | 不可估计 | 0 | 49 | 12 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | disgust | 22 | 16 | 0.727273 | 8 | 不可估计 | 不可估计 | 0 | 9 | 1 | 不可估计 | 不可估计 |
| validation | independent_v3_only | emotion_aggregate | anger | 153 | 117 | 0.764706 | 73 | 不可估计 | 不可估计 | 0 | 55 | 11 | 不可估计 | 不可估计 |

统一 V3 的候选有效行应来自独立编码，原 V0 保留策略本身不证明新编码一致。公开覆盖统计不能替代私有档案的完整行键、dtype、shape、有限性、mask 与 invalid 零值核验；编码失败须显式记录，不能以 V0 数值回填。

## 冻结线性诊断与决策边界

| comparison | train_n | validation_n | train_source | evaluation_source | scaler_source | accuracy | weighted_f1 | macro_f1 | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_v0_v3 | 3073 | 346 | v0 | v0 | v0 | 0.427746 | 0.314708 | 0.1633 | completed |
| A_v0_v3 | 3073 | 346 | v0 | v3 | v0 | 0.436416 | 0.331481 | 0.179339 | completed |
| A_v0_v3 | 3073 | 346 | v3 | v0 | v3 | 0.419075 | 0.307623 | 0.158405 | completed |
| A_v0_v3 | 3073 | 346 | v3 | v3 | v3 | 0.424855 | 0.31189 | 0.159389 | completed |
| B_official_v3 | 4200 | 654 | official | official | official | 0.397554 | 0.262022 | 0.112774 | completed |
| B_official_v3 | 4200 | 654 | v3 | v3 | v3 | 0.431193 | 0.315453 | 0.162646 | completed |
| C_all_three | 2129 | 332 | v0 | v0 | v0 | 0.427711 | 0.313563 | 0.163361 | completed |
| C_all_three | 2129 | 332 | v3 | v3 | v3 | 0.421687 | 0.309422 | 0.158394 | completed |
| C_all_three | 2129 | 332 | official | official | official | 0.349398 | 0.239639 | 0.100031 | completed |

```json
[
  {
    "record_type": "linear_probe",
    "comparison": "A_v0_v3",
    "split": "validation",
    "train_n": 3073,
    "validation_n": 346,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1343,
      "1": 371,
      "2": 85,
      "3": 245,
      "4": 502,
      "5": 86,
      "6": 441
    },
    "validation_class_counts": {
      "0": 137,
      "1": 44,
      "2": 10,
      "3": 36,
      "4": 50,
      "5": 7,
      "6": 62
    },
    "train_cohort_mask_sha256": "47b0e342ab1f0c0e2de579c3f450ad04fb4dceb7cc3466f9dc9b3119a02f790a",
    "validation_cohort_mask_sha256": "a612187c4872b8b2f1cee4a6e361bfe9543c66361c4db7d7604eae591b89d0b8",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v0",
    "evaluation_source": "v0",
    "scaler_source": "v0",
    "scaler_mean_sha256": "23f3eb5908d64bcafd9a08dc96e87607332be29710bee00c87cadf141c739ec3",
    "scaler_scale_sha256": "262ac0a30662f1867055b8837651dc4b85ef5d88cfec8269f643caba141dc0c3",
    "scaler_fit_n": 3073,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.4277456647398844,
    "weighted_f1": 0.3147075297085337,
    "macro_f1": 0.16329999239043325,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5887640449438202,
      0.038461538461538464,
      0.0,
      0.15,
      0.12903225806451613,
      0.0,
      0.2368421052631579
    ],
    "confusion_matrix": [
      [
        131,
        1,
        0,
        0,
        3,
        0,
        2
      ],
      [
        39,
        1,
        0,
        0,
        2,
        0,
        2
      ],
      [
        9,
        1,
        0,
        0,
        0,
        0,
        0
      ],
      [
        30,
        2,
        0,
        3,
        0,
        0,
        1
      ],
      [
        45,
        1,
        0,
        0,
        4,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        48,
        2,
        0,
        0,
        3,
        0,
        9
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "A_v0_v3",
    "split": "validation",
    "train_n": 3073,
    "validation_n": 346,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1343,
      "1": 371,
      "2": 85,
      "3": 245,
      "4": 502,
      "5": 86,
      "6": 441
    },
    "validation_class_counts": {
      "0": 137,
      "1": 44,
      "2": 10,
      "3": 36,
      "4": 50,
      "5": 7,
      "6": 62
    },
    "train_cohort_mask_sha256": "47b0e342ab1f0c0e2de579c3f450ad04fb4dceb7cc3466f9dc9b3119a02f790a",
    "validation_cohort_mask_sha256": "a612187c4872b8b2f1cee4a6e361bfe9543c66361c4db7d7604eae591b89d0b8",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v0",
    "evaluation_source": "v3",
    "scaler_source": "v0",
    "scaler_mean_sha256": "23f3eb5908d64bcafd9a08dc96e87607332be29710bee00c87cadf141c739ec3",
    "scaler_scale_sha256": "262ac0a30662f1867055b8837651dc4b85ef5d88cfec8269f643caba141dc0c3",
    "scaler_fit_n": 3073,
    "status": "completed",
    "evaluation_mode": "unchanged_linear_transfer",
    "accuracy": 0.43641618497109824,
    "weighted_f1": 0.3314807033076072,
    "macro_f1": 0.1793390941282173,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.588235294117647,
      0.07547169811320754,
      0.0,
      0.15,
      0.16666666666666669,
      0.0,
      0.27499999999999997
    ],
    "confusion_matrix": [
      [
        130,
        2,
        0,
        0,
        1,
        0,
        4
      ],
      [
        40,
        2,
        0,
        0,
        1,
        0,
        1
      ],
      [
        9,
        1,
        0,
        0,
        0,
        0,
        0
      ],
      [
        30,
        1,
        0,
        3,
        0,
        0,
        2
      ],
      [
        44,
        1,
        0,
        0,
        5,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        46,
        2,
        0,
        0,
        3,
        0,
        11
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "A_v0_v3",
    "split": "validation",
    "train_n": 3073,
    "validation_n": 346,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1343,
      "1": 371,
      "2": 85,
      "3": 245,
      "4": 502,
      "5": 86,
      "6": 441
    },
    "validation_class_counts": {
      "0": 137,
      "1": 44,
      "2": 10,
      "3": 36,
      "4": 50,
      "5": 7,
      "6": 62
    },
    "train_cohort_mask_sha256": "47b0e342ab1f0c0e2de579c3f450ad04fb4dceb7cc3466f9dc9b3119a02f790a",
    "validation_cohort_mask_sha256": "a612187c4872b8b2f1cee4a6e361bfe9543c66361c4db7d7604eae591b89d0b8",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v3",
    "evaluation_source": "v0",
    "scaler_source": "v3",
    "scaler_mean_sha256": "ddda9b3ca5a00c49df65f692a8e8e07a182cc8b829e5c6374544f9c3f1847e91",
    "scaler_scale_sha256": "66bb98d4a5b60e2ca88bd72c0c567e1fe39b07a864416ba414304d06800f7f9c",
    "scaler_fit_n": 3073,
    "status": "completed",
    "evaluation_mode": "unchanged_linear_transfer",
    "accuracy": 0.4190751445086705,
    "weighted_f1": 0.3076231008920822,
    "macro_f1": 0.15840499312392722,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5778781038374717,
      0.0,
      0.0,
      0.14634146341463414,
      0.15384615384615383,
      0.0,
      0.2307692307692308
    ],
    "confusion_matrix": [
      [
        128,
        1,
        0,
        1,
        4,
        0,
        3
      ],
      [
        39,
        0,
        0,
        0,
        3,
        0,
        2
      ],
      [
        9,
        0,
        0,
        0,
        0,
        0,
        1
      ],
      [
        32,
        0,
        0,
        3,
        0,
        0,
        1
      ],
      [
        44,
        1,
        0,
        0,
        5,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        48,
        2,
        0,
        0,
        3,
        0,
        9
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "A_v0_v3",
    "split": "validation",
    "train_n": 3073,
    "validation_n": 346,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1343,
      "1": 371,
      "2": 85,
      "3": 245,
      "4": 502,
      "5": 86,
      "6": 441
    },
    "validation_class_counts": {
      "0": 137,
      "1": 44,
      "2": 10,
      "3": 36,
      "4": 50,
      "5": 7,
      "6": 62
    },
    "train_cohort_mask_sha256": "47b0e342ab1f0c0e2de579c3f450ad04fb4dceb7cc3466f9dc9b3119a02f790a",
    "validation_cohort_mask_sha256": "a612187c4872b8b2f1cee4a6e361bfe9543c66361c4db7d7604eae591b89d0b8",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v3",
    "evaluation_source": "v3",
    "scaler_source": "v3",
    "scaler_mean_sha256": "ddda9b3ca5a00c49df65f692a8e8e07a182cc8b829e5c6374544f9c3f1847e91",
    "scaler_scale_sha256": "66bb98d4a5b60e2ca88bd72c0c567e1fe39b07a864416ba414304d06800f7f9c",
    "scaler_fit_n": 3073,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.42485549132947975,
    "weighted_f1": 0.31188989891972485,
    "macro_f1": 0.1593891855022697,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.588235294117647,
      0.0,
      0.0,
      0.14634146341463414,
      0.13114754098360654,
      0.0,
      0.25
    ],
    "confusion_matrix": [
      [
        130,
        1,
        0,
        1,
        2,
        0,
        3
      ],
      [
        40,
        0,
        0,
        0,
        2,
        0,
        2
      ],
      [
        9,
        0,
        0,
        0,
        0,
        0,
        1
      ],
      [
        30,
        1,
        0,
        3,
        0,
        0,
        2
      ],
      [
        44,
        2,
        0,
        0,
        4,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        46,
        3,
        0,
        0,
        3,
        0,
        10
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "B_official_v3",
    "split": "validation",
    "train_n": 4200,
    "validation_n": 654,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1925,
      "1": 467,
      "2": 140,
      "3": 336,
      "4": 672,
      "5": 115,
      "6": 545
    },
    "validation_class_counts": {
      "0": 265,
      "1": 82,
      "2": 22,
      "3": 71,
      "4": 93,
      "5": 16,
      "6": 105
    },
    "train_cohort_mask_sha256": "9a9bf96435d7296924d940d64ebfc2d8a3e3b497868a6608356dadf05d94c417",
    "validation_cohort_mask_sha256": "bdcbbd505173caa773923de4cd51f9614f98eb8c4ea3136227f3ba240ecd0065",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "official",
    "evaluation_source": "official",
    "scaler_source": "official",
    "scaler_mean_sha256": "50050b87dca6256ec87a7cd70126666028b742ecad431a0e183187e6fdf265cf",
    "scaler_scale_sha256": "93f66b40ec0462d4d887b0b87f1327af75e50d5009878b1eecf7ff2705b32962",
    "scaler_fit_n": 4200,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.39755351681957185,
    "weighted_f1": 0.262021914670286,
    "macro_f1": 0.11277407276035553,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5737327188940092,
      0.04597701149425288,
      0.0,
      0.05479452054794521,
      0.03361344537815126,
      0.0,
      0.08130081300813008
    ],
    "confusion_matrix": [
      [
        249,
        2,
        0,
        0,
        8,
        0,
        6
      ],
      [
        71,
        2,
        0,
        0,
        8,
        0,
        1
      ],
      [
        21,
        0,
        0,
        0,
        0,
        0,
        1
      ],
      [
        67,
        0,
        0,
        2,
        1,
        0,
        1
      ],
      [
        87,
        0,
        0,
        0,
        2,
        0,
        4
      ],
      [
        13,
        0,
        0,
        0,
        3,
        0,
        0
      ],
      [
        95,
        1,
        0,
        0,
        4,
        0,
        5
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "B_official_v3",
    "split": "validation",
    "train_n": 4200,
    "validation_n": 654,
    "feature_width": 342,
    "train_class_counts": {
      "0": 1925,
      "1": 467,
      "2": 140,
      "3": 336,
      "4": 672,
      "5": 115,
      "6": 545
    },
    "validation_class_counts": {
      "0": 265,
      "1": 82,
      "2": 22,
      "3": 71,
      "4": 93,
      "5": 16,
      "6": 105
    },
    "train_cohort_mask_sha256": "9a9bf96435d7296924d940d64ebfc2d8a3e3b497868a6608356dadf05d94c417",
    "validation_cohort_mask_sha256": "bdcbbd505173caa773923de4cd51f9614f98eb8c4ea3136227f3ba240ecd0065",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v3",
    "evaluation_source": "v3",
    "scaler_source": "v3",
    "scaler_mean_sha256": "40b6d64bd0b33593edaae7217c125cf915b2acbfdd95811afc30366647ab4fd4",
    "scaler_scale_sha256": "7146e486771d38d7e6dd760aa9a638e8b11aceeaeb781a645a89f40240a1cf2a",
    "scaler_fit_n": 4200,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.43119266055045874,
    "weighted_f1": 0.3154533680554965,
    "macro_f1": 0.16264557067921162,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5864485981308412,
      0.046511627906976744,
      0.0,
      0.12820512820512822,
      0.13675213675213677,
      0.0,
      0.2406015037593985
    ],
    "confusion_matrix": [
      [
        251,
        0,
        0,
        0,
        7,
        0,
        7
      ],
      [
        72,
        2,
        0,
        0,
        5,
        0,
        3
      ],
      [
        22,
        0,
        0,
        0,
        0,
        0,
        0
      ],
      [
        65,
        0,
        0,
        5,
        1,
        0,
        0
      ],
      [
        81,
        2,
        0,
        0,
        8,
        0,
        2
      ],
      [
        14,
        0,
        0,
        1,
        1,
        0,
        0
      ],
      [
        86,
        0,
        0,
        1,
        2,
        0,
        16
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "C_all_three",
    "split": "validation",
    "train_n": 2129,
    "validation_n": 332,
    "feature_width": 342,
    "train_class_counts": {
      "0": 936,
      "1": 258,
      "2": 62,
      "3": 172,
      "4": 348,
      "5": 53,
      "6": 300
    },
    "validation_class_counts": {
      "0": 131,
      "1": 44,
      "2": 10,
      "3": 35,
      "4": 47,
      "5": 7,
      "6": 58
    },
    "train_cohort_mask_sha256": "510df5e762645773c43354c8385c966d1e8c77edcef4a0a1e03137204a0b1e1d",
    "validation_cohort_mask_sha256": "85083e376fde1a782e7de99efbca3b78429a1aa72f011883a9ad7b3a5d5585bc",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v0",
    "evaluation_source": "v0",
    "scaler_source": "v0",
    "scaler_mean_sha256": "41f261a482eac52a1b5fad75033ebb8ab256ea86c0ceb70182c386db6c9501bc",
    "scaler_scale_sha256": "9bf36fa1eea5774b3378edea4446cfa1b49c2dd93947f76ec2dc8ee1ae66c3ff",
    "scaler_fit_n": 2129,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.42771084337349397,
    "weighted_f1": 0.31356314488450404,
    "macro_f1": 0.1633611776304492,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5901639344262295,
      0.07272727272727272,
      0.0,
      0.10526315789473684,
      0.1694915254237288,
      0.0,
      0.2058823529411765
    ],
    "confusion_matrix": [
      [
        126,
        0,
        0,
        0,
        3,
        0,
        2
      ],
      [
        40,
        2,
        0,
        0,
        1,
        0,
        1
      ],
      [
        9,
        1,
        0,
        0,
        0,
        0,
        0
      ],
      [
        29,
        4,
        0,
        2,
        0,
        0,
        0
      ],
      [
        41,
        1,
        0,
        0,
        5,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        45,
        3,
        0,
        0,
        3,
        0,
        7
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "C_all_three",
    "split": "validation",
    "train_n": 2129,
    "validation_n": 332,
    "feature_width": 342,
    "train_class_counts": {
      "0": 936,
      "1": 258,
      "2": 62,
      "3": 172,
      "4": 348,
      "5": 53,
      "6": 300
    },
    "validation_class_counts": {
      "0": 131,
      "1": 44,
      "2": 10,
      "3": 35,
      "4": 47,
      "5": 7,
      "6": 58
    },
    "train_cohort_mask_sha256": "510df5e762645773c43354c8385c966d1e8c77edcef4a0a1e03137204a0b1e1d",
    "validation_cohort_mask_sha256": "85083e376fde1a782e7de99efbca3b78429a1aa72f011883a9ad7b3a5d5585bc",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "v3",
    "evaluation_source": "v3",
    "scaler_source": "v3",
    "scaler_mean_sha256": "db7f8a03585ad4186be29783e426e4fd72c236fbc5aab2464b0df23bf4ed9383",
    "scaler_scale_sha256": "6c431c55d359960b22b2d6bb4f59243f4adde8326555a627e06d95fd4ee77623",
    "scaler_fit_n": 2129,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.42168674698795183,
    "weighted_f1": 0.3094221526297899,
    "macro_f1": 0.15839384721444186,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5862884160756502,
      0.03773584905660377,
      0.0,
      0.10256410256410256,
      0.13559322033898305,
      0.0,
      0.24657534246575347
    ],
    "confusion_matrix": [
      [
        124,
        0,
        0,
        1,
        3,
        0,
        3
      ],
      [
        41,
        1,
        0,
        0,
        1,
        0,
        1
      ],
      [
        10,
        0,
        0,
        0,
        0,
        0,
        0
      ],
      [
        29,
        2,
        0,
        2,
        0,
        0,
        2
      ],
      [
        41,
        2,
        0,
        0,
        4,
        0,
        0
      ],
      [
        6,
        0,
        0,
        1,
        0,
        0,
        0
      ],
      [
        41,
        4,
        0,
        0,
        4,
        0,
        9
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  },
  {
    "record_type": "linear_probe",
    "comparison": "C_all_three",
    "split": "validation",
    "train_n": 2129,
    "validation_n": 332,
    "feature_width": 342,
    "train_class_counts": {
      "0": 936,
      "1": 258,
      "2": 62,
      "3": 172,
      "4": 348,
      "5": 53,
      "6": 300
    },
    "validation_class_counts": {
      "0": 131,
      "1": 44,
      "2": 10,
      "3": 35,
      "4": 47,
      "5": 7,
      "6": 58
    },
    "train_cohort_mask_sha256": "510df5e762645773c43354c8385c966d1e8c77edcef4a0a1e03137204a0b1e1d",
    "validation_cohort_mask_sha256": "85083e376fde1a782e7de99efbca3b78429a1aa72f011883a9ad7b3a5d5585bc",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "estimator": "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)",
    "alpha": 1.0,
    "hyperparameter_search": false,
    "validation_used_for_scaler_or_fit": false,
    "cmerc_training_or_forward": false,
    "human_review_status": "PENDING_HUMAN_REVIEW",
    "train_source": "official",
    "evaluation_source": "official",
    "scaler_source": "official",
    "scaler_mean_sha256": "036c44382307356f6a72114515bab272dc2b82b362435a9c46a24019cedf85ff",
    "scaler_scale_sha256": "717e6be366001ca6cb93af2314a1f89ad5f95f6e50f44cfb9c0bfa75be74a262",
    "scaler_fit_n": 2129,
    "status": "completed",
    "evaluation_mode": "self_representation",
    "accuracy": 0.3493975903614458,
    "weighted_f1": 0.2396391561782369,
    "macro_f1": 0.10003087872759393,
    "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
    "per_class_f1": [
      0.5378973105134474,
      0.0,
      0.0,
      0.0,
      0.02898550724637681,
      0.0,
      0.13333333333333333
    ],
    "confusion_matrix": [
      [
        110,
        4,
        0,
        2,
        12,
        0,
        3
      ],
      [
        37,
        0,
        0,
        0,
        3,
        0,
        4
      ],
      [
        9,
        0,
        0,
        0,
        0,
        0,
        1
      ],
      [
        28,
        2,
        0,
        0,
        2,
        0,
        3
      ],
      [
        42,
        3,
        0,
        0,
        1,
        0,
        1
      ],
      [
        6,
        1,
        0,
        0,
        0,
        0,
        0
      ],
      [
        46,
        2,
        0,
        1,
        4,
        0,
        5
      ]
    ],
    "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."
  }
]
```

该诊断属于固定 Train/Validation 协议下的轻量表示比较。其指标不等于 CMERC 多模态性能，不证明人物匹配或情绪标签保持正确。标准化、超参数和样本口径须以记录为准，不能用 Test 或反复选择 Validation 最好结果扩张结论。

## 决策与局限

优先区分 encoder 实现一致性、crop/时间选择引起的表示变化、样本覆盖变化及预测诊断。只有同 crop 回放一致、独立 V3 完整性与覆盖证据齐全，才具备讨论统一输入表示的基础；CMERC 再训练是否有价值仍需研究判断，不能把本轮线性诊断说成已训练 CMERC。

人审标注为零，所有匹配与可靠覆盖结论保持 PENDING_HUMAN_REVIEW。保留原接受不等于人工重新认证，新的技术可用性不等于人物身份正确。

本轮源访问限定显式 Train/Validation 白名单，不读取 Test。报告不复制原文、逐样本标签、完整特征、媒体、身份向量或模型权重。

## 验证

```json
{
  "unit_tests": {
    "passed": 212,
    "subtests_passed": 11,
    "failed": 0,
    "errors": 0,
    "skipped": 0,
    "preexisting_deprecation_warnings": 1,
    "junit_sha256": "59341bce47747827bb0b707ad972f243bc126ced3bc9cfe26071d26b03d9712e",
    "text_log_sha256": "e8c49a2bf8cc4037f29a3b25c750d3b68b979f52bb8d07072c06ac7af149a8d8",
    "scope": [
      "new feature-audit package",
      "base V3 package",
      "previous visual coverage package",
      "frozen speaker boundary tests"
    ],
    "official_model_weight_tests_enabled": true
  },
  "same_crop_actual_frames": 256,
  "v0_geometry_replayed_and_exact": 4457,
  "independent_improved_completions": 1610,
  "unlimited_completion_shards": 4,
  "independent_archives_read_back": 2,
  "all_canonical_keys_rows_finite_masks_verified": true,
  "native_v0_v3_equal_common_vectors": 0,
  "legacy_v0_vector_inheritance": 0,
  "historical_signed_files_rehashed_unchanged": 282,
  "readback_proof_sha256": "b4c7fd5ece4523ebe9c3cb5f060db09ac0ca9d4ddd09a5f3e530d82209154aad",
  "new_model_or_feature_tests_used_real_test_data": false,
  "human_matching_annotations": 0,
  "syntax_compilation": "passed",
  "project_lint_typecheck_config": "none; no new tool dependency installed"
}
```

## 公共产物

[V0/V3](V0_V3_FEATURE_COMPARISON.csv) · [Official 参考](OFFICIAL_V3_FEATURE_COMPARISON.csv) · [分布](FEATURE_DISTRIBUTION.csv) · [对齐](UTTERANCE_ALIGNMENT_AUDIT.csv) · [独立 V3 覆盖](V3_UNIFORM_COVERAGE.csv) · [来源](DATA_SOURCE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)
