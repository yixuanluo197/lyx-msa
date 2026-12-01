# V2 说话人定位专项审计

本轮把说话人定位、有效视觉行以及情绪编码器的可用性分别检查。IEMOCAP 的 V2 入口在 16 个独立样本上直接执行了原始 RGB 解码和目标栏裁剪。MELD 的 V2 前端复用按 SHA-256 锁定的 V1 YuNet、关联轨迹和音画启发式，因而在同一份原始画面参考上复核了这套定位逻辑。两项核验均只用 Canonical Train 和 Validation。 [IEMOCAP 视觉实现](IEMOCAP_3DCNN_RECONSTRUCTION.md) · [MELD 视觉实现](MELD_DENSENET_RECONSTRUCTION.md)

## 独立参考

- 固定种子按话语键散列排序，每个对话最多一条。IEMOCAP 每个划分 8 条，MELD 每个划分 12 条。每条在解码后取 25%、50%、75% 三处帧索引，短片重复索引去重，合计 **40 条话语、119 个原始帧锚点**。抽样没有用检测成功状态、参考角色可见性或情绪标签。 [固定抽样协议](speaker/protocol.json)
- 审阅原始帧时不显示预测框、音画分数或接受状态。以 IEMOCAP 官方话语角色和原始画面中演员／动捕装备为参照，以 MELD 公开说话人角色和可识别画面为参照。同一说话人的可见面部记录近似中心坐标。切到反打镜头、脸被道具挡住或无可见人物时，明确记为目标脸不可见。远景和背侧面证据不充分时，记为不可判。40 条中共记录了 100 个可见目标、10 个目标脸不可见和 9 个不可判锚点。参考由本轮助手逐帧审阅，未安排第二位标注员。 [IEMOCAP 发布说明](https://sail.usc.edu/iemocap/iemocap_release.htm) · [MELD 论文第 3、4 节](https://aclanthology.org/P19-1050/) · [独立参考坐标](speaker/blind_reference_annotations.json)
- 在写好参考坐标后重放冻结匹配器。接受轨迹在可判锚点有框时，以框是否包含目标面部中心为判据。目标脸不可见时仍有选中脸框记为错误。算法拒绝、无重叠锚点或参考不可判单独统计。坐标由原始片中近似读取。框边界包含率和逐人身份正确率是不同测量。 [审计入口](speaker/audit_matching.py)

## IEMOCAP 双栏定位

语料说明每段对话的两位演员各有影像，指定一人佩戴面部动捕标记。V2 分别用对话 ID 和话语 ID 的 F/M 位确定佩戴者和本句发言者，再确认中缝。根据独立帧观察确认的布局，把佩戴者映射到左栏、另一位对话者映射到右栏。左右栏内保留 RGB 头部和身体运动区域供 3D-CNN 使用。边距及裁剪高度源于本项目预先固定的实现。 [语料说明和录制方法](https://sail.usc.edu/iemocap/Busso_2008_iemocap.pdf) · [V2 面板实现](iemocap/native_3dcnn.py)

| 划分 | V2 双栏通过／样本 | 人脸中心落在实际 V2 裁剪区域 | V1 选中人脸轨迹／样本 | V1 框严格包含参照中心 |
| --- | ---: | ---: | ---: | ---: |
| Train | 8/8 | 24/24 | 8/8 | 21/22 |
| Validation | 8/8 | 24/24 | 3/8 | 6/9 |

V2 两份候选配置的原视频尺寸、时序采样和裁剪完全相同，面板审计未初始化编码器。V1 历史实现另要求独立稳定的人脸轨迹。Validation 里五条拒绝时仍可见目标演员，其中四条同栏候选歧义、一条没有稳定目标轨迹。V1 四个未包含参照中心的点均在相应检测框边缘附近。这个结果可解释严格几何判据的差异，尚不足以判定演员身份错误。面板包含率也不等于裁剪后编码器达到有效权重条件。 [V2 面板运行证据](speaker/iemocap_v2_panels_evidence.json) · [V1 对照明细](speaker/matching_audit_evidence.json)

## MELD 多人脸与音画同步

固定视频坐标后，由 YuNet 检出五点并对齐人脸，依据交并比和上脸外观把相邻检测关联成轨迹。对单一合格轨迹检查嘴部运动。多条合格轨迹将嘴部运动和同一 MP4 音轨的能量包络进行时间对齐，应用相关和领先幅度门槛。Canonical 说话人角色用于事后对照，无基于角色的人脸认证器。镜头切换、台词者离镜或反应镜头会令单人活动规则接受另一个角色。 [冻结匹配器实现](../extractor_reconstruction/visual/extract_visual.py#L160) · [MELD 多人语料论文](https://aclanthology.org/P19-1050/)

| 划分 | 匹配器接受／样本 | 接受且可判锚点正确 | 接受且可判话语中全通过 | 接受但无可核锚点 | 目标可见但拒绝 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 10/12 | 24/27 | 8/9 | 1 | 2 |
| Validation | 8/12 | 16/19 | 6/7 | 1 | 1 |

Train 有一例 Ross 被标为说话人，单活动轨迹却框到画面另一侧的 Rachel。Validation 有一例只有 Monica 的反打镜头，目标 Ross 的脸不可见，单活动规则仍接受。各错误在该条话语的三个锚点上均可复核。同期 V1 的全部 MELD Train/Validation 视觉特征有效率分别为 6,945/9,989 和 761/1,109。有效率只反映处理通过率，表里的条件正确率也只描述可比的小样本。复跑没有依据这批 Validation 结果调整阈值。 [预测框和失败案例](speaker/matching_audit_evidence.json) · [V1 全量覆盖审计](../extractor_reconstruction/MISSING_MODALITY_AUDIT.md)

## 复核命令

使用实验环境中的固定 V1 视觉解释器执行下面两步。第一步只解码原始帧生成本地帧拼图和源索引，第二步使用独立参考复算冻结匹配器。两次评分产生逐字节相等的 JSON。发布文件只含审计坐标、ID、摘要和结果。

```bash
V1_PY=features_reconstructed/assets/visual/venv/bin/python
V2_SPEAKER=extractor_reconstruction_v2/speaker
AUDIT_DIR=features_reconstructed_v2/speaker/new_reference_check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$V1_PY" -B "$V2_SPEAKER/audit_matching.py" \
  prepare --output "$AUDIT_DIR"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$V1_PY" -B "$V2_SPEAKER/audit_matching.py" score \
  --inventory "$AUDIT_DIR/reference_inventory.json" \
  --reference "$V2_SPEAKER/blind_reference_annotations.json" --output "$AUDIT_DIR/results.json"
```

IEMOCAP 的 V2 复核另使用 PyTorch 的环境，向 `speaker/audit_iemocap_panel_v2.py` 提供 `--manifest features_reconstructed/train_validation_input_manifest.jsonl`、已核验的同一 FFmpeg 路径和独立 `--output`。该脚本核对 16 个原视频和两路配置摘要，再使用 V2 模块实际裁剪，并用固定参考坐标计数。 [V2 面板审计入口](speaker/audit_iemocap_panel_v2.py)
