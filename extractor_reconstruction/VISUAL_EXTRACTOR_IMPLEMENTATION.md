# 视觉提取器实现

目标接口为 IEMOCAP 和 MELD 共用的 342 维 float32 话语视觉向量。上轮搜索未取得可关联至既有特征的 FER+ DenseNet-BC100 k12 权重。可下载的同架构候选训练于 CIFAR-10。当前方案采用可核验的 FER+ 八分类 ONNX 权重，保留预训练任务，形成新的视觉特征空间。ONNX 图由 CNTK 2.5.1 导出。实测有四组含 2、2、3、3 个卷积的卷积块，卷积通道为 64、128、256、256，之后有两个 1024 维全连接层。这与微软 FER+ 的 VGG13 风格参考架构一致。 [资产恢复](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md) · [目标架构参考](https://github.com/AIM3-RUC/MMIN) · [公开 FER+ 模型卡](https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/blob/4d016bfebdb4122b1f37511c5a9d40b5c87054a8/README.md) · [微软 FER+ 模型源码](https://github.com/microsoft/FERPlus/blob/master/src/models.py)

## 编码和时序

- 公布的 ONNX 图为 `Input3 [1,1,64,64] → … → ReLU670_Output_0 [1,1024] → Dropout680 → Times690 → Plus692 [1,8]`。`prepare_assets.py` 从权重不变的图导出 `ReLU670_Output_0`。输入是 64×64 灰度原像素，图内通过 `(pixel-127.5)/255` 归一化。按选中人脸轨迹平均帧表示，使用已保存的 `1024×342` 正交列投影输出。投影种子为 20261130，Gaussian QR 正对角符号，按 `sqrt(1024/342)` 缩放。该投影由固定种子生成，对样本、数据标签和统计量无依赖。
- 使用锁定 SHA-256 的 FFmpeg CPU 逐话语选帧。IEMOCAP 的 AVI 按转录时间边界切段，MELD 读取原话语级 MP4。采用 8 Hz 网格、512×288 保比例 letterbox。IEMOCAP 对双栏分别检测并转换坐标回原帧，整帧检测用作双栏均未检测到候选时的补充。两套都使用同一冻结 YuNet 和五点输出中的双眼、嘴角中心做仿射对齐。 [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet)
- IoU 和上半脸的低分辨率外观维持逐帧轨迹。IEMOCAP 官方发布 README 说明对话 ID 的 F/M 是动捕标记佩戴者，话语 ID 后缀的 F/M 是当前说话人。Canonical Train 中覆盖 Session1–4、两种标记角色的 8 个对话，每个对话取固定话语位置的 3 个帧。24/24 帧人工可见标记佩戴者在左。实现验证中缝后优先匹配说话人的栏位。要求轨迹在目标侧有足够覆盖。当同栏有多个候选时，只有足够突出的前景轨迹才通过。样本内 24/24 话语通过中缝核验，20/24 获得稳定轨迹。Session5 未参与该规则制定。 [USC IEMOCAP 发布说明](https://sail.usc.edu/iemocap/iemocap_release.htm) · [IEMOCAP 论文第 4 节](https://sail.usc.edu/iemocap/Busso_2008_iemocap.pdf) · [Train 栏位检查](visual/iemocap_train_geometry_evidence.json)
- MELD 在原始 MP4 音轨计算 8 Hz RMS，与对齐后嘴区运动的相关性确定候选说话轨迹。单可见活动轨迹与多脸音画同步都是启发式。Canonical speaker ID 保留在追溯记录中，样本欠缺独立人工说话人身份验证。两套数据集在匹配不足时都记录为 `valid=false` 和具体原因。每行保留候选轨迹证据、已选帧序号、原路径、时间窗和数据 SHA-256。

## 锁定资产和运行方法

| 资产 | SHA-256 |
| --- | --- |
| ONNX Model Zoo `emotion-ferplus-8.onnx` | `a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c` |
| OpenCV YuNet `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| 导出的前分类激活 ONNX | `658f5c633a72deb4f3fc33caec96c71fb312226d7b29d982d752621e7274c02f` |
| `ferplus-342-projection.npy` | `bf75b539f4be1c6357342bbd1d4f4ebc4d4ea732cd75901ad670fb03d4110c8d` |
| wheel 中的 FFmpeg 可执行文件 | `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` |
| 生效配置 `visual_extractor_config.json` | `868c62086851336a2ced807fc308e1687d35bc75489e9a5a090281ce40c21744` |

验证环境使用 Python 3.10.13、NumPy 2.2.6、ONNX 1.19.1、ONNX Runtime 1.23.2 CPU、OpenCV 4.12.0.88 和 imageio-ffmpeg 0.6.0。传递版本由 `environment.lock.txt` 记录，启动校验模型、投影、FFmpeg 和清单里的视频 SHA-256。MELD 的说话人匹配音轨与视频来自同一文件。

以下命令从 CMERC 仓库根目录运行，首次配置用独立资产目录。

```bash
asset=features_reconstructed/assets/visual
python3.10 -m venv "$asset/venv"
"$asset/venv/bin/python" -m pip install -r extractor_reconstruction/visual/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$asset/venv/bin/python" \
  extractor_reconstruction/visual/prepare_assets.py "$asset"
mkdir -p "$asset/smoke_logs"
for ds in IEMOCAP MELD; do
  for role in train validation; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$asset/venv/bin/python" \
      extractor_reconstruction/visual/extract_visual.py \
      --manifest features_reconstructed/clean_smoke_input_manifest.jsonl \
      --config "$asset/visual_extractor_config.json" --dataset "$ds" --split "$role" \
      --output "features_reconstructed/$ds/visual/smoke_$role.npz" > "$asset/smoke_logs/${ds}_$role.json"
  done
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$asset/venv/bin/python" \
  extractor_reconstruction/visual/verify_smoke.py --run-dir "$asset/new_smoke_verification"
```

输出的 `dialogue_id`、`utterance_id` 和 `utterance_index` 顺序与输入一致，`features[N,342]` 使用 float32。无效行使用全零占位，配套 `valid`、`missing_reason` 和 `.rows.jsonl`。正式运行读取共享门槛回执，校验冻结原始清单以及实际加载的配置、模型、投影、代码和 FFmpeg。Test 行须无标签。后续原始输入变换需要按照冻结配置声明输入并登记新文件 SHA-256。IEMOCAP 栏位规则依赖原有双机位画面位置。

```bash
features_reconstructed/assets/visual/venv/bin/python -B \
  extractor_reconstruction/visual/run_formal.py --generation-root features_reconstructed --jobs 4
```

正式脚本将每个数据集与 split 按完整 Dialogue 切成连续范围，每块目标为至少 256 条话语，末块可更短。默认并行四个单线程任务，每个任务继续用完整的冻结输入清单并按范围选择数据。块产物和收据留在 `assets/visual/full_chunks`。全部块都通过校验后，同一 split 按 Canonical 顺序合并为标准 `{split}.npz`、`{split}.rows.jsonl`、`{split}.json`。续跑先重算资产、输入、特征和旁证 SHA-256，再校验 Canonical ID 及数组接口。存在部分产物时保留源文件并报错，以便查验。

## 干净样本验收

使用公共 smoke 清单 SHA-256 `132de4c5cbca15e36243326e2cf117b0d6cebc52334dd91cd1b2267f48312453`。227 行全量保留，键、时间顺序、浮点类型和有限值检查均通过。每组挑两条有效与一条无效话语重新提取，12/12 条的向量、掩码和原因逐元素一致。 [运行回执](visual/clean_visual_smoke_evidence.json)

| 数据集 | 集合 | 有效 / 全部 | 提取秒数 | 主要缺失原因 |
| --- | --- | ---: | ---: | --- |
| IEMOCAP | Train | 63 / 80 | 118.31 | 7 无稳定目标栏位人脸，10 同栏多脸歧义 |
| IEMOCAP | Validation | 92 / 108 | 153.77 | 3 无稳定目标栏位人脸，13 同栏多脸歧义 |
| MELD | Train | 19 / 21 | 22.79 | 2 多脸无充分音画同步 |
| MELD | Validation | 11 / 18 | 18.61 | 4 多脸歧义，3 多脸无充分音画同步 |

旧 CMERC 特征按同一组 Dialogue/Utterance ID 核对，四组形状均为 `[N,342]`，旧数组 dtype 为 float64。旧样本 IEMOCAP 的两组有 0 个全零行，MELD 两组分别有 7 和 1 个。新提取器的有效行 L2 中位数在 3.28–4.23 之间，匹配旧行在 4.52–6.14。相同 ID 的坐标 MAE 约为 0.226–0.232，仅作为新旧空间数值差异的记录。后续模型需使用这套固定的新视觉特征训练。

四个真实 Train Dialogue 分块重跑并合并，IEMOCAP 80 行和 MELD 21 行的 NPZ 及逐话语旁证与单次提取逐字节一致，四块与两份合并的回执都通过续跑校验。用样本速率对完整 Canonical 数据外推，IEMOCAP 约 2.99 CPU 核时，MELD 约 4.04 CPU 核时。默认四个任务时预估 1.8–2.3 小时，实际时间取决于片段长度分布及 I/O。命令验证了拒绝未批准正式运行、接受完整的冻结绑定，以及拒绝被替换的活动模型摘要。 [分块复验](visual/clean_visual_chunk_smoke_evidence.json)
