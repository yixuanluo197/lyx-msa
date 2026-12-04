"""Verify sealed metric receipts and publish the A/B/C comparison."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from downstream_v2 import metrics
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256


DATASETS = ("IEMOCAP", "MELD")
MODELS = ("m3net", "cmerc")
ROLES = ("validation", "test")
COHORTS = ("raw_known", "official_cache")
SEEDS = tuple(range(20261203, 20261208))
C_SEEDS = SEEDS[:3]
XP04_SEEDS = (42, 1475, 2024, 3407, 67137)
DATA = REPO / "features_reconstructed_v2"
REFERENCE_IEMOCAP = REPO / "official_iemocap_reproduction"
REFERENCE_XP04 = REPO / "experiment_records/04_xp_mainline_validation"
REFERENCE_V2 = REPO / "downstream_v2"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
INPUT_COUNTS = {"IEMOCAP": {"validation": 647, "test": 1623}, "MELD": {"validation": 1109, "test": 2610}}

CLASSIFICATION = ("accuracy", "weighted_f1", "macro_f1")
PER_CLASS = ("precision", "recall", "f1", "support")
CALIBRATION = ("ece", "mce", "nll", "brier_multiclass", "brier_correctness", "auroc_correctness", "auprc_correctness")
CAL_COLUMNS = ("cel_probability", "cel_reference_logp", *CALIBRATION)
COMMON_COLUMNS = ("arm", "dataset", "model", "role", "label_cohort", "comparison", "statistic", "seed",
                  "selected_epoch", "n_seeds", "labeled_rows", "checkpoint_sha256", "evidence_sha256")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(path, expected):
    actual = sha256(path)
    require(actual == expected, f"Artifact digest mismatch: {path}")
    return actual


@dataclass(frozen=True)
class Score:
    arm: str
    dataset: str
    model: str
    role: str
    cohort: str
    seed: int
    epoch: int
    result: dict
    checkpoint_sha: str
    evidence_sha: str
    cohort_sha: str | None = None
    identity_sha: str | None = None

    @property
    def labeled(self):
        return self.result["classification"]["labeled_rows"]


def validate_score(score):
    names = metrics.CLASSES[score.dataset]
    cls = score.result["classification"]
    cal = score.result["calibration"]
    rows = INPUT_COUNTS[score.dataset][score.role]
    excluded = int(score.dataset == "IEMOCAP" and score.cohort == "raw_known")
    require(score.labeled == rows - excluded and cls["excluded_rows"] == excluded,
            f"Unexpected scoring denominator for {score.dataset}/{score.role}/{score.cohort}")
    counts = np.asarray(cls["confusion_matrix"])
    require(counts.shape == (len(names), len(names)) and counts.dtype.kind in "iu" and (counts >= 0).all()
            and counts.sum() == score.labeled and len(cls["classwise"]) == len(names), "Invalid confusion counts")
    supports, detections, correct = counts.sum(1), counts.sum(0), counts.diagonal()
    f1 = []
    for i, entry in enumerate(cls["classwise"]):
        p = 100 * correct[i] / detections[i] if detections[i] else 0.0
        r = 100 * correct[i] / supports[i] if supports[i] else 0.0
        value = 2 * p * r / (p + r) if p + r else 0.0
        f1.append(value)
        require((entry["class_id"], entry["class_name"], entry["support"]) == (i, names[i], supports[i]) and
                all(math.isclose(entry[key], target, abs_tol=1e-8)
                    for key, target in zip(PER_CLASS[:3], (p, r, value))), "Per-class scores do not match confusion counts")
    expected = (100 * correct.sum() / score.labeled, np.average(f1, weights=supports), mean(f1))
    require(all(math.isclose(cls[key], target, abs_tol=1e-8) for key, target in zip(CLASSIFICATION, expected)),
            "Aggregate classification does not match confusion counts")
    require(cal["n_bins"] == 15 and 0 <= cal["ece"] <= cal["mce"] <= 100,
            "Unexpected confidence binning")
    for key in ("cel", "cel_reference_logp"):
        term = cal[key]
        require(set(term["by_removal"]) == set(metrics.VIEWS) and
                all(math.isfinite(value) and value >= 0 for value in term["by_removal"].values()) and
                math.isclose(term["total"], sum(term["by_removal"].values()), abs_tol=1e-8), "Invalid five-view CEL")
    for key in CALIBRATION:
        value = cal[key]
        require(value is None or (math.isfinite(value) and value >= 0), f"Invalid calibration value {key}")
    return score


def hash_keys(keys):
    return hashlib.sha256(json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def read_prediction_rows(path, expected, flag):
    digest(path, expected)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["dialogue_id"], row["utterance_id"]) for row in rows]
    require(len(keys) == len(set(keys)) and all(row[flag] in ("0", "1") for row in rows),
            f"Duplicate keys or invalid supervision flag in {path}")
    return rows


def unordered_identity(rows, flag=None):
    keys = ((item["dialogue_id"], item["utterance_id"]) for item in rows if flag is None or item[flag] == "1")
    return hash_keys(sorted(keys))


def read_current_scores(runtime, lock_sha, lock, official_index):
    for dataset, model, seed in product(DATASETS, MODELS, SEEDS):
        arms = ("A", "B") if dataset == "IEMOCAP" else ("B",)
        for arm, role in product(arms, ROLES):
            directory = runtime / "evaluation" / arm / f"{model}_{dataset}_{seed}"
            path = directory / f"{role}_metrics.json"
            value = read_json(path)
            checkpoint_sha = value["checkpoint_sha256"]
            require((value["arm"], value["dataset"], value["model"], value["seed"], value["role"]) ==
                    (arm, dataset, model, seed, role) and value["rows"] == INPUT_COUNTS[dataset][role],
                    f"Metric identity differs from run roster: {path}")
            require(value["final_lock_sha256"] == lock_sha and
                    (value["label_seal_sha256"] is not None) == (role == "test"),
                    f"Test receipt missing the final barrier: {path}")
            section = "historical_IEMOCAP_reference_checkpoints" if arm == "A" else "checkpoints"
            locked = lock[section][f"{arm}/{dataset}/{model}/{seed}"]
            require(all(value[key] == locked[key] for key in ("checkpoint_sha256", "selection_sha256", "selected_epoch")),
                    f"Wrong frozen checkpoint: {path}")
            if arm == "A":
                entry = official_index["runs"][f"official_cache/{model}/{seed}"]
                require((checkpoint_sha, value["selection_sha256"]) == (entry["best"], entry["selection"]),
                        f"Wrong historical official checkpoint: {path}")
            prediction = read_prediction_rows(directory / f"{role}_predictions.csv", value["prediction_sha256"], "raw_known")
            require(len(prediction) == value["rows"] and all((row["dataset"], row["split"]) == (dataset, role)
                    for row in prediction), f"Invalid prediction row identity: {path}")
            digest(directory / f"{role}_evaluation.npz", value["evaluation_npz_sha256"])
            evidence = sha256(path)
            for cohort in COHORTS:
                key_sha = value[f"{cohort}_keys_sha256"]
                flag = "raw_known" if cohort == "raw_known" else None
                yield validate_score(Score(arm, dataset, model, role, cohort, seed, value["selected_epoch"],
                                           value[cohort], checkpoint_sha, evidence, key_sha, unordered_identity(prediction, flag)))


def read_c_scores(v2_runtime, index):
    require(index["canonical_sha256"] == CANONICAL_SHA and tuple(index["seeds"]) == C_SEEDS,
            "Historical rebuilt reference does not match Canonical or the recorded seeds")
    for dataset, model, seed, role in product(DATASETS, MODELS, C_SEEDS, ROLES):
        key = f"{model}/{dataset}/{seed}"
        path = v2_runtime / "evaluation" / f"{model}_{dataset}_{seed}" / f"{role}_metrics.json"
        evidence = digest(path, index["evaluation_receipts"][f"{key}/{role}"])
        value = read_json(path)
        checkpoint = index["training"][key]["checkpoint_best.pt"]["sha256"]
        require((value["dataset"], value["model"], value["seed"], value["role"], value["checkpoint_sha256"],
                 value["final_selection_lock_sha256"]) == (dataset, model, seed, role, checkpoint,
                                                            index["selection_lock_sha256"]),
                f"Historical rebuilt receipt mismatch: {path}")
        prediction_path = f"PER_UTTERANCE_PREDICTIONS/{key}/{role}.csv"
        prediction_index = index["predictions"][prediction_path]
        require(prediction_index["checkpoint_sha256"] == checkpoint, f"Historical prediction checkpoint drift: {key}")
        prediction = read_prediction_rows(REFERENCE_V2 / prediction_path, prediction_index["sha256"], "label_mask")
        require(len(prediction) == prediction_index["rows"], f"Historical prediction row count drift: {key}")
        yield validate_score(Score("C", dataset, model, role, "raw_known", seed, value["selected_epoch"], value,
                                   checkpoint, evidence, identity_sha=unordered_identity(prediction, "label_mask")))


def meld_test_targets(runtime, lock_sha):
    """Use the newly sealed official targets to verify the archival MELD row map."""
    seal = runtime / "FINAL_TEST_LABELS.json"
    seal_sha = digest(seal, (runtime / "FINAL_TEST_LABELS.sha256").read_text().split()[0])
    require(seal.stat().st_mode & 0o077 == 0, "The Test label seal must stay private")
    value = read_json(seal)
    require(value["lock_sha256"] == lock_sha, "The Test labels belong to a different lock")
    target = value["datasets"]["MELD"]
    directory = runtime / "evaluation" / "B" / f"m3net_MELD_{SEEDS[0]}"
    receipt = read_json(directory / "test_metrics.json")
    require(receipt["label_seal_sha256"] == seal_sha, "MELD evaluation used a different Test label seal")
    rows = read_prediction_rows(directory / "test_predictions.csv", receipt["prediction_sha256"], "raw_known")
    keys = [(int(row["dialogue_id"]), int(row["utterance_id"]), int(row["source_utterance_index"])) for row in rows]
    require(hash_keys(keys) == target["keys_sha256"] and len(keys) == len(target["cache"]) == INPUT_COUNTS["MELD"]["test"],
            "The MELD seal and published source keys differ")
    keyed = {(str(dialogue), offset): label for (dialogue, _, offset), label in zip(keys, target["cache"])}
    require(len(keyed) == len(keys), "Duplicate source utterance positions in the MELD Test seal")
    return keyed


def read_meld_xp04(backup, canonical, targets):
    """Called only after verifying the current global Test barrier."""
    acceptance = read_json(REFERENCE_XP04 / "results/acceptance.json")
    accepted = {(item["variant"], item["seed"]): item for item in acceptance["runs"] if item["dataset"] == "MELD"}
    specs = canonical["datasets"]["MELD"]
    expected_ids = {str(item) for item in specs["splits"]["test"]["dialogue_ids"]}
    for model, seed in product(MODELS, XP04_SEEDS):
        variant = "baseline" if model == "m3net" else model
        entry = accepted[(variant, seed)]
        # The directory name records the checkpoint selector; these files evaluate the final Test split.
        relative = Path("results") / variant / "MELD" / "validation" / f"seed{seed}"
        summary_path = REFERENCE_XP04 / relative / "metrics.json"
        hashes = entry["artifact_sha256"]
        digest(summary_path, hashes["independent_metrics.json"])
        archived = read_json(summary_path)
        provenance = archived["provenance"]
        require(all(provenance["split"][f"{role}_ids"] == specs["splits"][role]["dialogue_ids"]
                    for role in ("train", *ROLES)) and archived["selection_protocol"] == "validation",
                "XP04 MELD checkpoint selector or Canonical identities differ")
        for name in ("MELD_features_raw1.pkl", "meld_features_roberta.pkl"):
            require(provenance["data"][f"data/{name}"] == specs["source_files"][name]["sha256"],
                    f"XP04 used a different published MELD file: {name}")
        prediction = backup / relative / "predictions.npz"
        evidence = digest(prediction, hashes["predictions.npz"])
        with np.load(prediction, allow_pickle=False) as arrays:
            ids = [str(item) for item in arrays["dialogue_ids"]]
            offsets = arrays["utterance_indices"].tolist()
            keys = list(zip(ids, offsets))
            require(set(ids) == expected_ids and set(keys) == set(targets)
                    and len(ids) == len(offsets) == INPUT_COUNTS["MELD"]["test"], "Wrong XP04 Test coverage")
            require(arrays["labels"].tolist() == [targets[key] for key in keys], "XP04 cached targets differ by key")
            value = metrics.evaluate(arrays["labels"], arrays["probabilities"], dataset="MELD",
                                     log_probabilities=arrays["log_probabilities"], removed_log_probabilities={
                                         view: arrays[f"removed_{view}_log_probabilities"] for view in metrics.VIEWS})
        require(all(math.isclose(value["classification"][key], archived[key], abs_tol=1e-8)
                    for key in CLASSIFICATION) and value["classification"]["classwise"] == archived["per_class"]
                and math.isclose(value["calibration"]["cel_reference_logp"]["total"], archived["cel"]["total"], abs_tol=1e-8),
                f"XP04 re-scoring failed frozen metric checks: {prediction}")
        checkpoint = entry["checkpoint_checks"]["best.pt"]["sha256"]
        yield validate_score(Score("A", "MELD", model, "test", "official_cache", seed, archived["selected_epoch"], value,
                                   checkpoint, evidence))


def values(score):
    cls = score.result["classification"]
    cal = score.result["calibration"]
    overall = {key: cls[key] for key in CLASSIFICATION}
    class_rows = {"ALL": overall, **{item["class_name"]: {key: item[key] for key in PER_CLASS}
                                      for item in cls["classwise"]}}
    calibration = {"cel_probability": cal["cel"]["total"], "cel_reference_logp": cal["cel_reference_logp"]["total"],
                   **{key: cal[key] for key in CALIBRATION}}
    return class_rows, calibration


def summary(rows, statistic):
    operation = mean if statistic == "mean" else stdev
    minimum = 1 if statistic == "mean" else 2
    return {key: operation(numbers) if len(numbers) >= minimum else "" for key in rows[0]
            for numbers in [[row[key] for row in rows if row[key] is not None]]}


def subtract(left, right):
    return {key: left[key] - right[key] if None not in (left[key], right[key]) else None for key in left}


def group_rows(metadata, scores, reference=None):
    per_seed = []
    for score in scores:
        classes, cal = values(score)
        if reference is not None:
            previous = reference[score.seed]
            require(score.labeled == previous.labeled and (score.cohort_sha is None or previous.cohort_sha is None
                    or score.cohort_sha == previous.cohort_sha) and (score.identity_sha is None or previous.identity_sha is None
                    or score.identity_sha == previous.identity_sha), "The common scoring cohort changed in a paired comparison")
            old_classes, old_cal = values(previous)
            classes = {label: subtract(row, old_classes[label]) for label, row in classes.items()}
            cal = subtract(cal, old_cal)
        per_seed.append((classes, cal))
        row = {**metadata, "statistic": "seed", "seed": score.seed, "n_seeds": 1, "labeled_rows": score.labeled}
        if reference is None:
            row.update(selected_epoch=score.epoch, checkpoint_sha256=score.checkpoint_sha, evidence_sha256=score.evidence_sha)
        yield row, classes, cal
    for statistic in ("mean", "sample_sd"):
        row = {**metadata, "statistic": statistic, "n_seeds": len(scores), "labeled_rows": scores[0].labeled}
        classes = {name: summary([item[0][name] for item in per_seed], statistic) for name in per_seed[0][0]}
        cal = summary([item[1] for item in per_seed], statistic)
        yield row, classes, cal


def comparison_rows(grouped):
    for (arm, dataset, model, role, cohort), by_seed in sorted(grouped.items()):
        metadata = {"arm": arm, "dataset": dataset, "model": model, "role": role, "label_cohort": cohort,
                    "comparison": "absolute"}
        yield from group_rows(metadata, list(by_seed.values()))
        if arm != "B":
            continue
        for left in ("A", "C"):
            reference = grouped.get((left, dataset, model, role, cohort), {})
            common = sorted(reference.keys() & by_seed.keys())
            if common:
                yield from group_rows({**metadata, "comparison": f"B_minus_{left}_paired"},
                                      [by_seed[seed] for seed in common], reference)


def write_csvs(out, grouped):
    cls_path, cal_path = (out / f"HYBRID_{name}_METRICS.csv" for name in ("CLASSIFICATION", "CALIBRATION"))
    with cls_path.open("x", newline="", encoding="utf-8") as cls_stream, cal_path.open("x", newline="", encoding="utf-8") as cal_stream:
        cls = csv.DictWriter(cls_stream, (*COMMON_COLUMNS, "emotion", *CLASSIFICATION, *PER_CLASS), lineterminator="\n")
        cal = csv.DictWriter(cal_stream, (*COMMON_COLUMNS, *CAL_COLUMNS), lineterminator="\n")
        cls.writeheader()
        cal.writeheader()
        for metadata, class_rows, calibration in comparison_rows(grouped):
            cls.writerows({**metadata, "emotion": label, **row} for label, row in class_rows.items())
            cal.writerow({**metadata, **calibration})


def fixed(group, metric="weighted_f1"):
    return {seed: score.result["classification"][metric] for seed, score in group.items()}


def formatted(scores, *, signed=False):
    numbers = list(scores)
    direction = "+" if signed else ""
    return f"{mean(numbers):{direction}.2f} ± {stdev(numbers):.2f}（n={len(numbers)}）"


def paired(left, right):
    return [left[seed] - right[seed] for seed in sorted(left.keys() & right.keys())]


def reference_replay_drift(grouped, official_index):
    name = "OFFICIAL_IEMOCAP_CLASSIFICATION.csv"
    path = REFERENCE_IEMOCAP / name
    digest(path, official_index["release_sha256"][name])
    with path.open(newline="", encoding="utf-8") as stream:
        records = {(row["model"], row["role"], row["scoring_labels"], int(row["seed"])): row
                   for row in csv.DictReader(stream) if row["arm"] == "official_cache"
                   and row["role"] in ROLES and row["summary"] == "seed"}
    differences = []
    for model, role, cohort, seed in product(MODELS, ROLES, COHORTS, SEEDS):
        historical = records[(model, role, cohort, seed)]
        replay = grouped[("A", "IEMOCAP", model, role, cohort)][seed]
        cls = replay.result["classification"]
        require(int(historical["rows_scored"]) == replay.labeled
                and all(int(historical[f"{entry['class_name']}_support"]) == entry["support"] for entry in cls["classwise"]),
                "IEMOCAP A replay class support differs from its frozen scoring cohort")
        differences.append(abs(cls["weighted_f1"] - float(historical["weighted_f1"])))
    return max(differences)


def comparison_markdown(grouped, lock_sha, replay_drift):
    lines = [
        "# LYX RoBERTa 与官方文本特征对照", "",
        "B 使用 LYX COSMIC RoBERTa，音频和视觉均来自 CMERC 官方缓存。IEMOCAP A 复用 `901e1dd` 同 Seed 的官方兼容检查点，并在本次全局锁定后复算分类及校准指标。MELD A 采用 XP04 的官方三模态冻结结果，Train／Validation／Test ID 与 Canonical 一致。XP04 的训练实现、外部课程难度和 Seed 与 B 有差异。", "",
        f"20 个 B 检查点完成 Validation 选模后锁定，锁摘要为 `{lock_sha}`。IEMOCAP A 使用历史 V100 训练产物，B 使用本地 Titan Xp。两轮 IEMOCAP A/B 的比较共享五个 Seed 和官方兼容前向。A 重放与历史 Validation/Test 的最大 W-F1 差为 {replay_drift:.4f} 个百分点。C 复用原始 V2 的三个历史 Seed，采用原始标签屏蔽和观测掩码。其与 B 的差值反映整套输入和协议差异。", "",
        "## 最终 Test Weighted-F1", "",
        "| 数据集 | 模型 | A 官方三模态 | B 混合输入 | B − A | C 全重建 | B − C |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, model in product(DATASETS, MODELS):
        def test(arm, cohort):
            return fixed(grouped[(arm, dataset, model, "test", cohort)])
        a = test("A", "official_cache")
        b = test("B", "official_cache")
        b_common = test("B", "raw_known")
        c = test("C", "raw_known")
        delta_a = formatted(paired(b, a), signed=True) if a.keys() & b.keys() else f"{mean(b.values()) - mean(a.values()):+.2f}（独立均值差）"
        delta_c = formatted(paired(b_common, c), signed=True)
        name = "M³Net" if model == "m3net" else "CMERC"
        lines.append(f"| {dataset} | {name} | {formatted(a.values())} | {formatted(b.values())} | {delta_a} | {formatted(c.values())} | {delta_c} |")
    lines.extend([
        "", "均值后的波动为样本标准差。A/B 的 IEMOCAP 主表使用官方缓存标签。B/C 的差值按双方共有三个 Seed 及原始已知标签计算，IEMOCAP Test 的该比较覆盖 1,622 条话语。MELD A/B 无共同 Seed，差值仅作描述。逐类结果、Validation 指标、两种标签口径和逐 Seed 配对差见 CSV。 [分类指标](HYBRID_CLASSIFICATION_METRICS.csv) · [校准指标](HYBRID_CALIBRATION_METRICS.csv)",
        "", "## 指标与适用范围", "",
        "分类指标和 ECE、MCE、AUROC、AUPRC 采用百分数。CEL 汇总五路移除后的真实类别正向置信度差，报告论文概率尺度及作者代码的 log 概率尺度。ECE 和 MCE 使用 15 个等宽分箱。AUROC 和 AUPRC 以顶类置信度给预测正确性排序。NLL 和多分类 Brier 使用全部分类概率，正确性 Brier 单列。 [指标实现](../downstream_v2/metrics.py)",
        "", "LYX 文本链已有冻结权重、原句到四层 BOS 的前向流程和逐话语核验，具备在同一提取链上研究修改文本的技术条件。本轮比较仅使用干净特征，表中的干净基线差值可用于判断后续实验的起点。 [文本冻结验收](../unified_raw_feature_reconstruction/cosmic_stage1/FINAL_UNIFIED_EXTRACTOR_READINESS.md)",
        "", "[IEMOCAP A 历史记录](../official_iemocap_reproduction/OFFICIAL_RUN_SHA256.json) · [MELD A 历史记录](../experiment_records/04_xp_mainline_validation/reports/XP_MAINLINE_REPRODUCTION.md) · [V2 C 历史记录](../downstream_v2/DOWNSTREAM_ARTIFACT_SHA256.json)", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--v2-runtime", type=Path, default=DATA / "downstream_20261203")
    parser.add_argument("--xp04-backup", type=Path)
    args = parser.parse_args()
    lock_path = args.root / "FINAL_TEST_ONLY.json"
    lock_sha = digest(lock_path, args.lock_sha256)
    require((args.root / "FINAL_TEST_ONLY.sha256").read_text().split()[0] == lock_sha, "Test barrier digest sidecar changed")
    digest(CANONICAL, CANONICAL_SHA)
    lock = read_json(lock_path)
    require(lock["phase"] == "FINAL_TEST_ONLY" and lock["test_labels_opened_at_lock"] is False
            and lock["canonical_sha256"] == CANONICAL_SHA and
            set(lock["checkpoints"]) == {f"B/{d}/{m}/{s}" for d, m, s in product(DATASETS, MODELS, SEEDS)} and
            set(lock["historical_IEMOCAP_reference_checkpoints"]) == {f"A/IEMOCAP/{m}/{s}" for m, s in product(MODELS, SEEDS)},
            "All 20 hybrid selections must be locked before reporting Test")
    official_index = read_json(REFERENCE_IEMOCAP / "OFFICIAL_RUN_SHA256.json")
    v2 = read_json(REFERENCE_V2 / "DOWNSTREAM_ARTIFACT_SHA256.json")
    backup = args.xp04_backup or Path(read_json(REFERENCE_XP04 / "provenance/large_artifact_backup.json")["backup_root"])
    all_scores = [*read_current_scores(args.root, lock_sha, lock, official_index), *read_c_scores(args.v2_runtime, v2),
                  *read_meld_xp04(backup, read_json(CANONICAL), meld_test_targets(args.root, lock_sha))]
    grouped = {}
    for score in all_scores:
        key = (score.arm, score.dataset, score.model, score.role, score.cohort)
        by_seed = grouped.setdefault(key, {})
        require(score.seed not in by_seed, f"Repeated score for {key}/{score.seed}")
        by_seed[score.seed] = score
    args.out.mkdir(parents=True, exist_ok=True)
    replay_drift = reference_replay_drift(grouped, official_index)
    write_csvs(args.out, grouped)
    with (args.out / "OFFICIAL_VS_LYX_TEXT_COMPARISON.md").open("x", encoding="utf-8") as handle:
        handle.write(comparison_markdown(grouped, lock_sha, replay_drift))


if __name__ == "__main__":
    main()
