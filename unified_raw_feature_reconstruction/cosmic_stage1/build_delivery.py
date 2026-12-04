"""Build the public Stage 1 reports from the verified runtime receipts."""

import argparse
import json
from pathlib import Path

from verify_checkpoints import file_record


DATASETS = ("IEMOCAP", "MELD")
SOURCES = "https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction"
RUNTIME = "~/lyx_cosmic_official_20261204"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_evidence(stage, dataset, exported):
    run = stage / "runs" / dataset
    training = read(run / "TRAINING_RECEIPT.json")
    verified = read(run / "checkpoint_verification.json")
    config = read(run / "TRAINING_CONFIG.json")
    features = exported["datasets"][dataset]
    bos_path = stage / "text_stage1" / "full" / dataset / "BOS_EXPORT_RECEIPT.json"
    bos = read(bos_path)
    training_digest = file_record(run / "TRAINING_RECEIPT.json")["sha256"]
    if (verified["completed_epochs"] != 30 or verified["checkpoints"]["last"]["epoch"] != 30
            or bos["checkpoint_best_sha256"] != verified["checkpoints"]["best"]["sha256"]
            or bos["training_receipt_sha256"] != training_digest
            or file_record(bos_path) != features["receipt"]):
        raise ValueError(f"Training and final text shard evidence do not agree for {dataset}")
    checkpoints = {
        kind: {key: value for key, value in checkpoint.items() if key != "configuration"}
        for kind, checkpoint in verified["checkpoints"].items()
    }
    return {
        "completed_epochs": verified["completed_epochs"],
        "selection_metric": verified["selection_metric"],
        "selection_tie_rule": verified["selection_tie_rule"],
        "runtime_directory": f"biggpu:{RUNTIME}/runs/{dataset}/",
        "base_model_sha256": config["base_model_sha256"],
        "official_source_sha256": config["source_sha256"],
        "preparation_receipt_sha256": config["preparation_receipt_sha256"],
        "data_bin_sha256": config["data_bin_sha256"],
        "launcher_snapshot_sha256": config["wrapper_sha256"],
        "scheduler": config["scheduler"],
        "iterator": {key: value for key, value in config["iterator"].items() if key != "effective_config"},
        "training_environment": {"host": config["host"], "python": config["python"], "packages": config["packages"]},
        "attempts": [{key: item[key] for key in ("gpu", "resume", "returncode", "seconds", "script_sha256", "log_sha256")}
                     for item in training["attempts"]],
        "training_logs": verified["training_logs"],
        "validation_by_epoch": verified["validation_history"],
        "checkpoints": checkpoints,
        "receipt_files": [file_record(run / name) for name in (
            "TRAINING_CONFIG.json", "TRAINING_RECEIPT.json", "checkpoint_verification.json",
            "TRAINING_ATTEMPTS.json", "UPSTREAM_COMPATIBILITY.patch", f"roberta_train_{dataset.lower()}.sh",
        )],
        "text_export": {
            **features,
            "runtime_directory": f"biggpu:{RUNTIME}/text_stage1/full/{dataset}/",
            "execution": bos["execution"],
            "tokenizer_and_upstream_extraction_sha256": bos["official_cosmic_and_tokenizer_sha256"],
            "input_sha256": bos["input_sha256"],
            "exporter_sha256": bos["exporter_sha256"],
        },
    }


def render_training(dataset, evidence):
    best, last = (evidence["checkpoints"][key] for key in ("best", "last"))
    scheduler = evidence["scheduler"]
    counts = evidence["iterator"]["supervised_rows"]
    classes, lr, dropout = (6, "1e-6", "0.2") if dataset == "IEMOCAP" else (7, "1e-5", "0.1")
    short = dataset.lower()
    rows = []
    for role, record in evidence["text_export"]["roles"].items():
        n = record["utterances"]
        rows.append(f"| {role} | {record['dialogues']:,} | `{n:,} × 4 × 1024` | {record['supervision_disabled_rows']:,} | {record['repeat_utterances']} 条逐位一致 |")
    environment = evidence["training_environment"]["packages"]
    return f"""# {dataset} COSMIC RoBERTa-Large 微调收据

在 `biggpu` 完成 30 轮，Seed 为 `1`。Validation Accuracy 最高为 **{best['validation_accuracy_percent']:.1f}%（第 {best['epoch']} 轮）**，第 30 轮为 {last['validation_accuracy_percent']:.1f}%。模型由 Meta 发布的 RoBERTa-Large 基础权重初始化，本次任务权重属于 LYX 重新微调版本。选模只使用 Canonical Validation。 [逐轮结果及 SHA-256](COSMIC_CHECKPOINT_SHA256.json)

## 生效训练配置

训练使用 COSMIC `roberta_train_{short}.sh` 和原 `train.py`，{classes} 分类，LR `{lr}`，Dropout `{dropout}`，attention dropout `0.1`，FP32，batch size `8`，update frequency `4`，max positions `512`，max tokens `5000`。优化器为 Adam，betas `(0.9, 0.98)`，epsilon `1e-6`，weight decay `0.1`。Fairseq `{environment['fairseq']}`、PyTorch `{environment['torch']}`、Hydra `{environment['hydra-core']}`、OmegaConf `{environment['omegaconf']}`。 [COSMIC 上游脚本]({SOURCES}/roberta_train_{short}.sh) · [执行入口](run_official_train.py)

Canonical 有监督样本为 Train {counts['train']:,} 条、Validation {counts['valid']:,} 条。根据同版本 Fairseq 迭代器，每轮 {evidence['iterator']['updates_per_epoch']} 次优化器更新。Polynomial decay 的总更新从 {scheduler['upstream_total_num_updates']:,} 调整为 {scheduler['total_num_updates']:,}，warmup 从 {scheduler['upstream_warmup_updates']} 调整为 {scheduler['warmup_updates']}，沿用 6% 计算规则。其余适配为输入／模型／输出路径、CUDA 设备绑定和 JSON 日志。正式进程结束后用独立收据程序按 Fairseq v2 迭代器的「下一轮」语义核对权重保存轮次。 [划分对齐](CANONICAL_SPLIT_ALIGNMENT.md) · [权重核验入口](verify_checkpoints.py)

## 冻结权重与四层 BOS

| 权重 | 轮次 | 优化器更新 | SHA-256 |
|---|---:|---:|---|
| `checkpoint_best.pt` | {best['epoch']} | {best['updates']:,} | `{best['sha256']}` |
| `checkpoint_last.pt` | {last['epoch']} | {last['updates']:,} | `{last['sha256']}` |

以 eval 模式冻结模型。沿用 COSMIC 的对话内批处理，并按 `[-1, -2, -3, -4]` 保存 BOS 的四层特征。以下是独立阶段的 `float32` 文本分片，覆盖全部 Canonical 话语。逐键和 SHA-256 复查均通过。Test 仅在两套权重和四条复用链验收后前向，所有 Test 的监督位均封存。 [COSMIC 四层提取脚本]({SOURCES}/roberta_feature_extract_{short}.py) · [导出入口](export.py)

| 角色 | Dialogue | 输出形状 | 屏蔽监督条数 | 冻结后对话重复推理 |
|---|---:|---|---:|---|
{chr(10).join(rows)}

完整日志、训练收据、兼容补丁、环境和检查点位于 `{evidence['runtime_directory']}`。文本分片位于 `{evidence['text_export']['runtime_directory']}`。
"""


def render_readiness(datasets):
    scores = []
    for dataset, evidence in datasets.items():
        best = evidence["checkpoints"]["best"]
        scores.append(f"| {dataset} | 30 | {best['epoch']} | {best['validation_accuracy_percent']:.1f}% | 3 |")
    return f"""# 统一原始特征重建第一阶段验收

**`READY_FOR_UNIFIED_CLEAN_GENERATION`。** 两套 COSMIC 文本模型完成微调、选模和冻结。原四条音频／视觉链通过资产、配置、环境和 SHA-256 复核。文本六个阶段验收分片均通过 Canonical 话语逐键复核、维度、`float32`、有限值、有效性及对话样本逐位重复推理。 [六链复核](SIX_PIPELINE_FREEZE_AUDIT.md) · [权重及文本分片验收清单](COSMIC_CHECKPOINT_SHA256.json)

| 数据集 | 完成轮次 | 最佳轮次 | Validation Accuracy | 第一阶段文本分片 |
|---|---:|---:|---:|---:|
{chr(10).join(scores)}

统一配方的逐话语接口为 IEMOCAP `4 × 1024 / 1582 / 100` 和 MELD `4 × 1024 / 300 / 342`，顺序为文本、音频、视觉。第一阶段文本采同一条冻结推理入口，保留原话语键、顺序和有效性。IEMOCAP 的 52 条未知标签在原位输出文本特征并屏蔽监督。Test 标签未参与训练、选模或导出。 [Canonical 验收](CANONICAL_SPLIT_ALIGNMENT.md) · [IEMOCAP 训练](IEMOCAP_COSMIC_ROBERTA_TRAINING.md) · [MELD 训练](MELD_COSMIC_ROBERTA_TRAINING.md)

两套任务权重是从 Meta 基础权重经 COSMIC 官方脚本重新微调得到的 LYX 版本。Canonical 的输入路径、监督掩码及调度步数依据本项目实际样本确定。IEMOCAP C100 与 MELD 自训练 DenseNet 沿用上一阶段登记的重建配方。后续统一 Clean 生成应复用本清单的冻结权重、源输入绑定和处理配置。 [统一原始输入配方](../UNIFIED_RAW_FEATURE_PIPELINE.md)

本次产物限于第一阶段的六个文本分片及六链验收。最终 18 份统一 Clean 分片、M³Net、CMERC 和原始输入干扰属于后续阶段。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage = args.stage
    exported = read(stage / "VERIFIED_TEXT_EXPORTS.json")
    freeze_path = stage / "text_forward_freeze.json"
    freeze = read(freeze_path)
    if (exported["test_labels_used"] is not False or freeze["status"] != "FROZEN_FOR_STAGE1_TEXT_FORWARD"
            or exported["freeze"] != file_record(freeze_path)
            or freeze["non_text_freeze_audit_sha256"] != file_record(stage / "code" / "SIX_PIPELINE_FREEZE_AUDIT.md")["sha256"]):
        raise ValueError("Final report requires complete frozen text verification")
    datasets = {dataset: training_evidence(stage, dataset, exported) for dataset in DATASETS}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "READY_FOR_UNIFIED_CLEAN_GENERATION",
        "provenance_base": "df2272d5bad9144925d7b4b111a3b418e096984a",
        "cosmic_upstream_commit": "6128ca20e9c736605cce7e99d5d95db0356c35f5",
        "canonical_sha256": exported["canonical_manifest"]["sha256"],
        "freeze": exported["freeze"],
        "non_text_freeze_audit_sha256": freeze["non_text_freeze_audit_sha256"],
        "full_text_verification": file_record(stage / "VERIFIED_TEXT_EXPORTS.json"),
        "test_labels_used": False,
        "datasets": datasets,
    }
    files = {f"{dataset}_COSMIC_ROBERTA_TRAINING.md": render_training(dataset, evidence) for dataset, evidence in datasets.items()}
    files["FINAL_UNIFIED_EXTRACTOR_READINESS.md"] = render_readiness(datasets)
    files["COSMIC_CHECKPOINT_SHA256.json"] = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    for name, content in files.items():
        with (args.output / name).open("x", encoding="utf-8") as stream:
            stream.write(content)


if __name__ == "__main__":
    main()
