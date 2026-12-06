# LYX Validation 正式干扰执行

以冻结正式协议 `21e3c0b64a64ab41855c3c74bc40b56a16e04b02` 为依据，运行两库的单模态条件和登记的 TA/TV/AV/TAV。各编辑链先生成签名私有资产。冻结原有 M³Net、CMERC 和 E1 用于只读推理。双人审核状态为 `PENDING_HUMAN_REVIEW`，继承标签上的下游正确性仅作 `PROVISIONAL` 诊断。 [正式协议](../reports/formal_perturbation_protocol/FINAL_PROTOCOL.md)

## 运行

1. 在原运行环境中对两库使用 `text run`、`audio` 和 `visual` 入口。文本调用原服务器的冻结 Fairseq/COSMIC 工件。音频使用正式 CPU TensorFlow 环境及已签名的 Praat、FFmpeg、OpenSMILE。视觉沿用 IEMOCAP 原 AVI Clean 轨迹和 MELD 签名 Clean 裁剪，分别使用原 GPU/CPU DenseFace 环境。各入口的 `--help` 显示所需参数。
2. 用原下游 PyTorch 环境启动 `run_validation`，将 `--gpus` 设为已核验的本地健康卡编号，将 `--audio-python` 指向冻结 CPU TensorFlow Python。脚本按宿主机 GPU UUID 绑定进程。单模态在各特征清单发布后进入队列，十份数据集 × Seed 单模态收据全部签名后组装联合小样本。MELD 独立重算音频完整 Dialogue，随后使用 Seed 20261203 运行两库四个联合条件。两库的验收均通过后才启动完整共同队列的五 Seed 前向。
3. 使用 `python -B -m formal_modality_interference.report` 独立核验冻结概率、E1、版本、分母和所有执行收据后生成公开汇总。 [报告目录](../reports/formal_modality_interference/FINAL_REPORT.md)

`local/` 保留媒体、像素、输入清单、完整预测、对话图输出的签名，以及逐样本身份、继承标签和待审核文件。公开报告包含聚合数据和文件摘要。
