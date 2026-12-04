"""Publish de-identified metrics and exact local artifact lineage after the final Test barrier."""

import argparse
import csv
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json

from . import downstream as experiment
from .verify_release import file_record


START = "<!-- FORMAL_RESULTS_START -->"
END = "<!-- FORMAL_RESULTS_END -->"
OUTPUTS = {"validation": "AUDIO_VISUAL_VALIDATION_ABLATION.csv", "test": "AUDIO_VISUAL_TEST_COMPARISON.csv"}


def summaries(path, role):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    arms = {}
    scores = {}
    for row in rows:
        if row["role"] != role:
            raise ValueError(f"Unexpected reporting role in {path}")
        key = tuple(row[field] for field in ("dataset", "model", "cohort", "arm"))
        if row["aggregate"] == "per_seed" and row["cohort"] == "all_known":
            scores[key[0], key[1], key[3], int(row["seed"])] = row
        if row["aggregate"] == "arm_mean":
            if int(row["n_seeds"]) != len(experiment.SEEDS) or key in arms:
                raise ValueError(f"Missing or duplicate five-seed result in {path}")
            arms[key] = row
    required = set(product(experiment.DATASETS, experiment.MODELS, experiment.ARMS, experiment.SEEDS))
    if set(scores) != required:
        raise ValueError(f"Expected a complete independent roster of 80 {role} runs")
    return arms, scores


def best_arm(arms, dataset, model, cohort):
    return max(experiment.ARMS, key=lambda arm: float(arms[dataset, model, cohort, arm]["weighted_f1"]))


def format_row(row):
    return f"{float(row['weighted_f1']):.2f} ± {float(row['weighted_f1_sd']):.2f}"


def report_tables(validation, test):
    result = ["以下为五 Seed W-F1 百分比，`±` 后为样本标准差。"]
    for title, arms in (("Validation", validation), ("锁定后 Test", test)):
        result.extend(["", f"### {title}", "",
                       "| 数据集 | 模型 | 评分集合 | 话语数 | A 发布 A/V | B 重建音频 | C 重建视觉 | D 重建 A/V |",
                       "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for dataset, model, cohort in product(experiment.DATASETS, experiment.MODELS, ("all_known", "common_visual_known")):
            group = [arms[dataset, model, cohort, arm] for arm in experiment.ARMS]
            full_name = "M³Net" if model == "m3net" else "CMERC"
            scope = "已知标签" if cohort == "all_known" else "共同有效视觉且标签已知"
            result.append("| " + " | ".join([dataset, full_name, scope, group[0]["rows"], *(format_row(row) for row in group)]) + " |")
    result += ["", "以 Validation 全部已知标签的五 Seed 平均 W-F1 排名。"]
    for dataset in experiment.DATASETS:
        result.append(f"- {dataset} 的 M³Net 最高为 {best_arm(validation, dataset, 'm3net', 'all_known')}，"
                      f"CMERC 最高为 {best_arm(validation, dataset, 'cmerc', 'all_known')}。")
    result.extend(["", "以同 Seed、同已知标签话语的发布音视频 A 组为参照，计算 Validation W-F1 的平均差（百分点）。", "",
                   "| 数据集 | 模型 | B−A 音频 | C−A 视觉 | D−A 音频及视觉 |",
                   "| --- | --- | ---: | ---: | ---: |"])
    for dataset, model in product(experiment.DATASETS, experiment.MODELS):
        values = {arm: float(validation[dataset, model, "all_known", arm]["weighted_f1"]) for arm in experiment.ARMS}
        model_name = "M³Net" if model == "m3net" else "CMERC"
        result.append(f"| {dataset} | {model_name} | " + " | ".join(f"{values[arm]-values['A']:+.2f}" for arm in "BCD") + " |")
    result.extend(["", "六条冻结链和 18 个 Canonical 分片已通过验收。D 可用于全原始媒体研究及后续同提取器配对实验。"
                   "逐 Seed 数据另给出配对差值标准差、Macro-F1、Accuracy 和校准统计。 "
                   "[Validation 全量指标](AUDIO_VISUAL_VALIDATION_ABLATION.csv) · [独立 Test 结果](AUDIO_VISUAL_TEST_COMPARISON.csv)"
                   " · [六链与分片清单](UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json)"])
    return "\n".join(result)


def formal_evidence(stage, validation, test, feature_manifest):
    root, aligned = stage / "formal", stage / "formal/aligned"
    lock_path, labels = root / experiment.LOCK_NAME, root / experiment.LABEL_NAME
    lock_sha = lock_path.with_suffix(".sha256").read_text().strip()
    args = SimpleNamespace(root=root, aligned=aligned, lock_sha256=lock_sha)
    with experiment.inherited_trainer():
        lock = experiment.verify_barrier(args, check_all=True)
    permit_path = stage / "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE.json"
    permit = read_json(permit_path)
    if (permit["downstream_selections"] != lock["checkpoints"]
            or not permit_path.stat().st_mtime_ns <= lock_path.stat().st_mtime_ns <= labels.stat().st_mtime_ns
            or labels.stat().st_mode & 0o077 or sha256(labels) != labels.with_suffix(".sha256").read_text().strip()):
        raise ValueError("Test target access ordering or file integrity failed")
    published = {}
    for arm, dataset, model, seed in experiment.roster():
        key = experiment.key_for(arm, dataset, model, seed)
        receipt = lock["checkpoints"][key]
        output = experiment.run_dir(args, "evaluation", arm, dataset, model, seed)
        result = read_json(output / "test_metrics.json")
        tabular = validation[1][dataset, model, arm, seed], test[1][dataset, model, arm, seed]
        if (any(row["checkpoint_sha256"] != receipt["checkpoint_sha256"] for row in tabular)
                or result["lock_sha256"] != lock_sha or result["predictions_sha256"] != sha256(output / "test_predictions.npz")
                or result["target_sha256"] != labels.with_suffix(".sha256").read_text().strip()):
            raise ValueError(f"Evaluation lineage mismatch: {key}")
        checkpoint, selection = experiment.selected(args, arm, dataset, model, seed)
        effective_path = checkpoint.parent / "effective.json"
        effective = read_json(effective_path)
        if (selection["epochs_completed"] != effective["epochs"] or selection["test_labels_read"] is not False
                or effective["precision"] != "float32" or sha256(effective_path) != receipt["effective_config_sha256"]):
            raise ValueError(f"Formal FP32 epoch budget or fit scope does not match its receipt: {key}")
        published[key] = {**receipt, "artifact_directory": str(checkpoint.parent.relative_to(stage)),
                          "evaluation_receipt_sha256": sha256(output / "test_metrics.json"),
                          "test_predictions_sha256": result["predictions_sha256"], "epochs_completed": selection["epochs_completed"],
                          "training_seconds": selection["elapsed_seconds"], "training_gpu": effective["gpu"],
                          "evaluation_gpu": result["gpu"], "torch": effective["torch"], "precision": effective["precision"]}
    manifest = {**feature_manifest, "status": "READY_FOR_UNIFIED_RAW_FEATURE_RESEARCH",
                "comparison_protocol": file_record(Path(__file__).with_name("COMPARISON_PROTOCOL.json")),
                "training_base_revision": "f880336", "canonical_sha256": CANONICAL_SHA,
                "training_snapshot_hashes": file_record(stage / "FORMAL_CODE.sha256"),
                "raw_source_hashes": file_record(stage / "RAW_EXECUTION_CODE.sha256"),
                "formal_input_manifest": file_record(aligned / "AV_COMPARISON_INPUTS.json"),
                "runtime_directory": str(stage),
                "global_test_lock_sha256": lock_sha, "private_test_target_seal_sha256": sha256(labels),
                "formal_training_and_evaluation_count": len(published), "runs": published}
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    stage, out = args.stage.resolve(), args.out.resolve()
    if not (stage / "TEST_STAGES_COMPLETE").is_file():
        raise ValueError("Formal Test evaluation is still pending")
    targets = {role: stage / name for role, name in OUTPUTS.items()}
    validation, test = (summaries(targets[role], role) for role in OUTPUTS)
    manifest = formal_evidence(stage, validation, test, read_json(stage / "VERIFIED_RAW_FEATURE_SHARDS.json"))
    for role, filename in OUTPUTS.items():
        (out / filename).write_bytes(targets[role].read_bytes().replace(b"\r\n", b"\n"))
    manifest["reports"] = {role: file_record(out / name) for role, name in OUTPUTS.items()}
    document = out / "FINAL_AUDIO_VISUAL_RECONSTRUCTION_DECISION.md"
    text = document.read_text(encoding="utf-8")
    start, found, rest = text.partition(START)
    if not found or rest.count(END) != 1:
        raise ValueError("The decision report has no unique results section")
    tables = report_tables(validation[0], test[0])
    document.write_text(f"{start}{START}\n{tables}\n{END}{rest.split(END, 1)[1]}", encoding="utf-8")
    manifest["published_file_sha256"] = {path.relative_to(out).as_posix(): sha256(path)
                                        for path in sorted(out.rglob("*")) if path.is_file()
                                        and path.suffix in {".md", ".py", ".json", ".csv"}
                                        and path.name != "UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json"}
    write_json(out / "UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json", manifest)
    print("Verified 80 complete model evaluations and 18 raw-feature shards", flush=True)


if __name__ == "__main__":
    main()
