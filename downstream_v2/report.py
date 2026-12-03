"""Validate the locked downstream evaluation and publish label-free results."""
import argparse
from bisect import bisect_left
from collections import Counter
import csv
from itertools import product
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from extractor_reconstruction_v2.full_generation.store import open_gate, read_json, sha256, write_json

from .metrics import CLASSES, VIEWS


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROTOCOL = HERE / "protocol.json"
FEATURES = REPO / "features_reconstructed_v2/full_generation"
MANIFEST = REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
RUNTIME = REPO / "features_reconstructed_v2/downstream_20261203"
MODELS = ("m3net", "cmerc")
DATASETS = ("IEMOCAP", "MELD")
ROLES = ("validation", "test")
PREDICTIONS = "PER_UTTERANCE_PREDICTIONS"
CLASSIFICATION = "CLASSIFICATION_METRICS.csv"
CALIBRATION = "CALIBRATION_METRICS.csv"
PUBLICATION = "DOWNSTREAM_ARTIFACT_SHA256.json"
MODEL_TITLE = {"m3net": "M³Net Baseline", "cmerc": "CMERC"}
CLASS_SCORES = ("accuracy", "weighted_f1", "macro_f1")
CAL_SCORES = (
    "cel_probability", "cel_reference_logp", "ece", "mce", "rmsce",
    "rmse_correctness", "auroc_correctness", "auprc_correctness", "nll",
    "brier_multiclass", "brier_correctness",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, tolerance=1e-8):
    return math.isclose(a, b, rel_tol=0, abs_tol=tolerance)


def selected_training(runtime, roster, entry, plan, feature_sha, source_rows, require_weights):
    model, dataset, seed = roster
    job = f"{model}_{dataset}_{seed}"
    directory = runtime / "runs" / job
    receipt_path = directory / "selection.json"
    config_path = directory / "effective.json"
    history_path = directory / "epochs.jsonl"
    receipt = read_json(receipt_path)
    effective = read_json(config_path)
    count = plan["dataset"][dataset]["epochs"]
    require(
        (receipt["model"], receipt["dataset"], receipt["seed"]) == roster
        and receipt["test_labels_read"] is False
        and receipt["criterion"] == "validation_weighted_f1"
        and receipt["feature_manifest_sha256"] == feature_sha
        and receipt["epochs_completed"] == count
        and (effective["model"], effective["dataset"], effective["seed"]) == roster
        and effective["test_labels_read"] is False,
        f"{job}: incompatible training receipt or unexpected Test use",
    )
    require(
        entry["sha256"] == receipt["checkpoint_sha256"]
        and entry["selection_receipt_sha256"] == sha256(receipt_path)
        and entry["selected_epoch"] == receipt["selected_epoch"]
        and receipt["epochs_sha256"] == sha256(history_path)
        and receipt["effective_config_sha256"] == sha256(config_path),
        f"{job}: selection lock, config or epoch history hash mismatch",
    )
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    require([row["epoch"] for row in history] == list(range(1, count + 1)), f"{job}: epochs are not complete and ordered")
    best = max(history, key=lambda row: row["validation"]["weighted_f1"])
    require(
        best["epoch"] == receipt["selected_epoch"]
        and best["validation"]["weighted_f1"] == receipt["selected_validation_weighted_f1"],
        f"{job}: checkpoint was not selected by the fixed Validation criterion",
    )
    total_utterances = len(source_rows)
    total_dialogues = len({row["dialogue_id"] for row in source_rows})
    for row in history:
        expected_ratio = 1.0 if model == "m3net" else min(1.0, round(plan["dataset"][dataset]["course_ratio"] * row["epoch"], 2))
        require(
            row["course_ratio"] == expected_ratio
            and all(math.isfinite(value) for value in row["train"].values()),
            f"{job}: invalid curriculum ratio or training loss",
        )
        if expected_ratio == 1:
            require(
                row["train_dialogues"] == total_dialogues and row["train_utterances"] == total_utterances,
                f"{job}: complete Train epochs did not retain the Canonical dialogues and utterances",
            )
    artifacts = {}
    for filename, digest in (
        ("checkpoint_best.pt", receipt["checkpoint_sha256"]),
        ("checkpoint_last.pt", receipt["last_checkpoint_sha256"]),
    ):
        local = directory / filename
        rehashed = local.is_file()
        require(not require_weights or rehashed, f"{job}: {filename} missing from requested byte re-verification")
        if rehashed:
            require(sha256(local) == digest, f"{job}: {filename} checksum changed")
        artifacts[filename] = {"sha256": digest, "bytes_rehashed": rehashed}
    for path in (receipt_path, config_path, history_path):
        artifacts[path.name] = {"sha256": sha256(path), "bytes_rehashed": True}
    console = runtime / "logs" / f"train_{job}.log"
    if console.is_file():
        artifacts["training_console"] = {"sha256": sha256(console), "bytes_rehashed": True}
    launch = console.with_suffix(".command")
    if launch.is_file():
        artifacts["launch_command"] = {"sha256": sha256(launch), "bytes_rehashed": True}
    return receipt, artifacts


def verify_difficulty(runtime, roster, receipt, teacher, source_rows, feature_sha):
    _, dataset, seed = roster
    path = runtime / "difficulty" / dataset / f"{seed}.json"
    record = read_json(path)
    expected = list(dict.fromkeys(row["dialogue_id"] for row in source_rows))
    expected_sizes = Counter(row["dialogue_id"] for row in source_rows)
    require(
        (record["model"], record["dataset"], record["seed"], record["role"]) == ("m3net", dataset, seed, "train")
        and record["test_labels_read"] is False and record["dialogue_batch_size"] == 1
        and record["feature_manifest_sha256"] == feature_sha
        and record["m3net_checkpoint_sha256"] == teacher["checkpoint_best.pt"]["sha256"]
        and record["m3net_validation_selection_sha256"] == teacher["selection.json"]["sha256"]
        and receipt["difficulty"]["teacher_sha256"] == record["m3net_checkpoint_sha256"]
        and receipt["difficulty"]["sha256"] == sha256(path)
        and [row["id"] for row in record["dialogues"]] == expected
        and all(
            row["utterances"] == expected_sizes[row["id"]]
            and math.isfinite(row["difficulty"])
            and row["difficulty"] >= 0
            for row in record["dialogues"]
        ),
        f"{dataset}/{seed}: Train difficulty is not bound to the newly selected M³Net",
    )
    return {
        "sha256": sha256(path),
        "teacher_checkpoint_sha256": record["m3net_checkpoint_sha256"],
        "dialogues": len(expected),
        "utterances": len(source_rows),
    }


def verify_classification(result, classes, counts):
    confusion = result["confusion_matrix"]
    require(len(confusion) == len(classes) and all(len(row) == len(classes) for row in confusion),
            "Unexpected confusion matrix shape")
    require(all(type(n) is int and n >= 0 for row in confusion for n in row), "Invalid confusion count")
    support = [sum(row) for row in confusion]
    predicted = [sum(row[i] for row in confusion) for i in range(len(classes))]
    diagonal = [confusion[i][i] for i in range(len(classes))]
    known = result["labeled_rows"]
    require(sum(support) == known and predicted == counts and known > 0,
            "Published predictions disagree with confusion margins")
    f1s = []
    for i, (name, row) in enumerate(zip(classes, result["classwise"], strict=True)):
        p = 100 * diagonal[i] / predicted[i] if predicted[i] else 0.0
        r = 100 * diagonal[i] / support[i] if support[i] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        require(
            row["class_id"] == i and row["class_name"] == name and row["support"] == support[i]
            and close(row["precision"], p) and close(row["recall"], r) and close(row["f1"], f1),
            f"{name}: per-class metrics disagree with confusion",
        )
        f1s.append(f1)
    require(
        close(result["accuracy"], 100 * sum(diagonal) / known)
        and close(result["weighted_f1"], sum(n * f for n, f in zip(support, f1s)) / known)
        and close(result["macro_f1"], mean(f1s)),
        "Overall classification metrics disagree with confusion",
    )
    return support


def verify_calibration(result, accuracy, known, published_confidences):
    bins = result["bins"]
    counts = [row["count"] for row in bins]
    correct = sum(row["count"] * row["accuracy"] for row in bins)
    gaps = [abs(row["confidence"] - row["accuracy"]) for row in bins]
    edges = [index / 15 for index in range(1, 16)]
    observed = {}
    for confidence in published_confidences:
        observed.setdefault(bisect_left(edges, confidence), []).append(confidence)
    require(
        result["n_bins"] == 15 and bins and sum(counts) == known
        and set(observed) == {row["index"] for row in bins}
        and all(row["count"] == len(observed[row["index"]])
                and close(row["confidence"], mean(observed[row["index"]])) for row in bins)
        and close(correct / known, accuracy / 100)
        and all(close(row["gap"], gap) for row, gap in zip(bins, gaps))
        and close(result["ece"], 100 * sum(n * gap for n, gap in zip(counts, gaps)) / known)
        and close(result["mce"], 100 * max(gaps))
        and close(result["rmsce"], 100 * math.sqrt(sum(n * gap**2 for n, gap in zip(counts, gaps)) / known))
        and close(result["rmse_correctness"], 100 * math.sqrt(result["brier_correctness"])),
        "Calibration aggregates disagree with bins or correctness Brier",
    )
    for name in ("cel", "cel_reference_logp"):
        item = result[name]
        require(
            item is not None and set(item["by_removal"]) == set(VIEWS)
            and all(math.isfinite(value) and value >= 0 for value in item["by_removal"].values())
            and close(item["total"], sum(item["by_removal"].values())),
            f"Invalid {name} or missing original removal view",
        )


def verified_evaluation(runtime, roster, role, selection, source_rows, lock_sha):
    model, dataset, seed = roster
    directory = runtime / "evaluation" / f"{model}_{dataset}_{seed}"
    metrics = read_json(directory / f"{role}_metrics.json")
    predictions = directory / f"{role}_predictions.csv"
    classes = CLASSES[dataset]
    require(
        (metrics["model"], metrics["dataset"], metrics["seed"], metrics["role"]) == (*roster, role)
        and metrics["rows"] == len(source_rows)
        and metrics["selected_epoch"] == selection["selected_epoch"]
        and metrics["checkpoint_sha256"] == selection["checkpoint_sha256"]
        and metrics["final_selection_lock_sha256"] == lock_sha
        and metrics["prediction_sha256"] == sha256(predictions),
        f"{directory.name}/{role}: evaluation and locked checkpoint differ",
    )
    classification = metrics["classification"]
    known = classification["labeled_rows"]
    excluded = classification["excluded_rows"]
    audit = metrics["label_audit"]
    if role == "test":
        count_dialogues = len({row["dialogue_id"] for row in source_rows})
        require(
            audit["phase"] == "FINAL_TEST_ONLY" and audit["token_sha256"] == lock_sha
            and audit["dataset"] == dataset and audit["canonical_dialogues"] == count_dialogues
            and audit["known_labels"] == known and audit["unknown_labels"] == excluded
            and bool(audit["source_files_sha256"]),
            f"{directory.name}: Test evaluation did not use the final release gate",
        )
    else:
        require(audit is None, f"{directory.name}: Validation unexpectedly used Test label sources")
    fields = ["dialogue_id", "utterance_id", "utterance_index", "label_mask", "predicted_class", *[f"p_{name}" for name in classes]]
    counts = Counter()
    eligibility = []
    confidence = []
    with predictions.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == fields, "Prediction file must contain keys, predictions, probabilities and mask only")
        for actual, source in zip(reader, source_rows, strict=True):
            keys = ("dialogue_id", "utterance_id", "utterance_index")
            require(
                set(actual) == set(fields)
                and all(actual[name] == str(source[name]) for name in keys)
                and actual["label_mask"] in ("0", "1"),
                "Prediction CSV does not retain signed Canonical order or mask",
            )
            active = actual["label_mask"] == "1"
            eligibility.append(active)
            if role == "validation":
                require(active == source["label_mask"], "Validation supervision mask changed")
            scores = [float(actual[f"p_{name}"]) for name in classes]
            expected = classes[max(range(len(classes)), key=scores.__getitem__)]
            require(
                all(math.isfinite(value) and 0 <= value <= 1 for value in scores)
                and close(sum(scores), 1, tolerance=2e-6)
                and expected == actual["predicted_class"],
                "Prediction CSV contains invalid probabilities or class predictions",
            )
            if active:
                counts[expected] += 1
                confidence.append(max(scores))
    require(sum(eligibility) == known and known + excluded == len(source_rows), "Metric and prediction label-mask counts differ")
    support = verify_classification(classification, classes, [counts[name] for name in classes])
    verify_calibration(metrics["calibration"], classification["accuracy"], known, confidence)
    if role == "validation":
        require(
            close(classification["weighted_f1"], 100 * selection["selected_validation_weighted_f1"]),
            f"{directory.name}: final Validation prediction disagrees with selected epoch",
        )
    return metrics, predictions, (eligibility, support)


def classify(result):
    cls = result["classification"]
    yield "ALL", {**{f"{key}_percent": cls[key] for key in CLASS_SCORES},
                  "labeled_rows": cls["labeled_rows"], "excluded_rows": cls["excluded_rows"]}
    for row in cls["classwise"]:
        yield row["class_name"], {**{f"{key}_percent": row[key] for key in ("precision", "recall", "f1")},
                                  "support": row["support"]}


def calibrate(result):
    cal = result["calibration"]
    row = {
        "cel_probability": cal["cel"]["total"],
        "cel_reference_logp": cal["cel_reference_logp"]["total"],
        "nll": cal["nll"], "brier_multiclass": cal["brier_multiclass"], "brier_correctness": cal["brier_correctness"],
        "n_bins": cal["n_bins"], "labeled_rows": result["classification"]["labeled_rows"],
        **{f"{key}_percent": cal[key] for key in CAL_SCORES[2:-3]},
    }
    for prefix, key in (("cel_probability", "cel"), ("cel_reference_logp", "cel_reference_logp")):
        row.update({f"{prefix}_{view}": cal[key]["by_removal"][view] for view in VIEWS})
    yield None, row


def collect_rows(evaluations, extractor, seeds):
    for model, dataset, role in product(MODELS, DATASETS, ROLES):
        groups = {}
        for seed in seeds:
            result = evaluations[(model, dataset, seed, role)]
            for emotion, fields in extractor(result):
                groups.setdefault(emotion, []).append(fields)
                row = {"model": model, "dataset": dataset, "role": role, "statistic": "seed", "seed": seed,
                       "selected_epoch": result["selected_epoch"], "n_seeds": 1}
                if emotion is not None:
                    row["emotion"] = emotion
                yield {**row, **fields}
        for emotion, members in groups.items():
            for statistic, reducer in (("mean", mean), ("sample_sd", stdev)):
                row = {"model": model, "dataset": dataset, "role": role, "statistic": statistic, "n_seeds": len(seeds)}
                if emotion is not None:
                    row["emotion"] = emotion
                row.update({key: reducer([member[key] for member in members])
                            for key in members[0] if all(member[key] is not None for member in members)})
                yield row


def write_csv(path, rows):
    materialized = list(rows)
    fields = list(dict.fromkeys(key for row in materialized for key in row))
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)


def scores(result):
    calibration = result["calibration"]
    return {**{key: result["classification"][key] for key in CLASS_SCORES},
            **{key: calibration[key] for key in CAL_SCORES[2:]},
            "cel_probability": calibration["cel"]["total"], "cel_reference_logp": calibration["cel_reference_logp"]["total"]}


def display(values):
    if any(value is None for value in values):
        return "—"
    return f"{mean(values):.3f} ± {stdev(values):.3f}"


def model_report(model, evaluations, receipts, artifacts, seeds):
    title = MODEL_TITLE[model]
    lines = [f"# {title} 正式训练报告", "",
             f"在 LYX V2 冻结特征上完成 IEMOCAP 和 MELD 各三个 Seed。IEMOCAP 每个 Seed 训练 80 轮，MELD 每个 Seed 训练 40 轮。"
             "最佳检查点按 Validation Weighted-F1 选择，同分取最早轮次。全部 12 份选模收据锁定后，才读取最终 Test 标签。 [协议](original_protocol.md)",
             ""]
    if model == "m3net":
        lines += ["保留发布的 GRU、超图与多频图融合主干。IEMOCAP 的视觉输入使用 C100。缺失音频或视觉从投影、图交互和融合传播中排除，"
                  "仍保留原话语、说话人和时间槽位。 [M³Net 掩码实现](M3NET_MASK_IMPLEMENTATION.md)", ""]
    else:
        lines += ["使用同数据集、同 Seed 的新 M³Net Validation 最佳权重逐对话重算 Canonical Train 难度。"
                  "CMERC 主网络遵循发布训练脚本独立初始化，使用该难度安排课程，并计算原始 HSCL 和置信度约束。 [原始协议](original_protocol.md)", ""]
    lines += ["| 数据集 | Seed | 最佳轮 | Validation Acc. | Validation W-F1 | Test Acc. | Test W-F1 | Test CEL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, seed in product(DATASETS, seeds):
        key = (model, dataset, seed)
        val = scores(evaluations[(*key, "validation")])
        test = scores(evaluations[(*key, "test")])
        selected = receipts[key]["selected_epoch"]
        lines.append(f"| {dataset} | {seed} | {selected} | {val['accuracy']:.3f} | {val['weighted_f1']:.3f} | "
                     f"{test['accuracy']:.3f} | {test['weighted_f1']:.3f} | {test['cel_probability']:.3f} |")
    lines += ["", "## 产物校验", "",
              "| 数据集 | Seed | 最佳权重 SHA-256 | 日志 SHA-256 | Train 难度 SHA-256 |",
              "|---|---:|---|---|---|"]
    for dataset, seed in product(DATASETS, seeds):
        key = (model, dataset, seed)
        item = artifacts[key]
        diff = item.get("difficulty", {}).get("sha256", "—")
        lines.append(f"| {dataset} | {seed} | `{item['checkpoint_best.pt']['sha256']}` | "
                     f"`{item['epochs.jsonl']['sha256']}` | `{diff}` |")
    lines += ["", "权重、逐轮日志、有效配置和带标签的最终评价归档留在独立实验目录。发布逐话语 CSV 保存 ID、"
              "顺序、监督掩码、预测类别和各类概率。 [产物索引](DOWNSTREAM_ARTIFACT_SHA256.json) · "
              "[分类指标](CLASSIFICATION_METRICS.csv) · [校准指标](CALIBRATION_METRICS.csv) · "
              "[逐话语预测](PER_UTTERANCE_PREDICTIONS/README.md)"]
    return "\n".join(lines) + "\n"


def comparison(evaluations, seeds):
    axes = {"accuracy": "Accuracy (%)", "weighted_f1": "Weighted-F1 (%)", "macro_f1": "Macro-F1 (%)",
            "cel_probability": "论文 CEL", "cel_reference_logp": "源码 CEL (log-p)",
            "ece": "ECE (%)", "mce": "MCE (%)", "rmsce": "RMSCE (%)", "rmse_correctness": "正确性 RMSE (%)",
            "auroc_correctness": "正确性 AUROC (%)", "auprc_correctness": "正确性 AUPRC (%)",
            "nll": "多分类 NLL", "brier_multiclass": "多分类 Brier", "brier_correctness": "正确性 Brier"}
    lines = ["# LYX V2 M³Net 与 CMERC 最终比较", "",
             "两套模型均使用同一 Canonical 划分和 V2 冻结特征。各数据集的三个 Seed 一一配对。"
             "MELD 低视觉覆盖通过显式观测掩码处理，IEMOCAP 视觉维度为 100。 [输入审计](DOWNSTREAM_INPUT_ADAPTER_AUDIT.md) · "
             "[MELD 缺失模态适配](MISSING_MODALITY_INTEGRATION_REPORT.md)", "",
             "表中采用最终 Test 的三 Seed 均值 ± 样本标准差。差值按同 Seed 的 CMERC 减 M³Net 计算。"
             "三个 Seed 共享同一语料和切分，波动描述运行稳定性。 [分类指标](CLASSIFICATION_METRICS.csv) · [校准指标](CALIBRATION_METRICS.csv)", ""]
    for dataset in DATASETS:
        lines += [f"## {dataset}", "", "| 指标 | M³Net Baseline | CMERC | 配对差值 |",
                  "|---|---:|---:|---:|"]
        result = {model: [scores(evaluations[(model, dataset, seed, "test")]) for seed in seeds] for model in MODELS}
        deltas = {}
        for field, name in axes.items():
            x = [row[field] for row in result["m3net"]]
            y = [row[field] for row in result["cmerc"]]
            diff = [b - a if a is not None and b is not None else None for a, b in zip(x, y)]
            deltas[field] = diff
            lines.append(f"| {name} | {display(x)} | {display(y)} | {display(diff)} |")
        win_count = sum(value > 0 for value in deltas["weighted_f1"])
        ece_win_count = sum(value < 0 for value in deltas["ece"])
        lines += ["", f"CMERC 的 Weighted-F1 在 {win_count}/{len(seeds)} 个配对 Seed 中更高，ECE 在 "
                  f"{ece_win_count}/{len(seeds)} 个配对 Seed 中更低。", ""]
    lines += ["## 指标解释", "",
              "论文 CEL 使用五个原始移除视图的真实类别正向概率增益和。另报告发布实现使用的 log-probability 尺度。"
              "NLL 与多分类 Brier 使用完整类别概率。ECE、MCE、RMSCE、正确性 RMSE、正确性 Brier 及 AUROC／AUPRC "
              "将顶类预测正确性作为二分类结果。原本缺失的模态槽在对应 CEL 视图的直接贡献设为零。 [指标定义](original_protocol.md)", "",
              "结果对应 V2 重建特征、固定 Canonical 划分和观测掩码适配。实验范围为冻结特征上的两个下游方法、原始难度课程和原始 CMERC 损失。"
              "Test 在全部模型选定后仅作最终评价。 [M³Net 训练报告](M3NET_TRAINING_REPORT.md) · [CMERC 训练报告](CMERC_TRAINING_REPORT.md) · "
              "[产物索引](DOWNSTREAM_ARTIFACT_SHA256.json)"]
    return "\n".join(lines) + "\n"


def publish(runtime, features, manifest, output, require_weights):
    plan = read_json(PROTOCOL)
    feature_sha = sha256(manifest)
    require(feature_sha == plan["feature_manifest_sha256"], "Accepted V2 feature manifest SHA-256 changed")
    gate, groups = open_gate(features)
    seeds = tuple(plan["seeds"])
    roster = list(product(MODELS, DATASETS, seeds))
    lock_path = runtime / "FINAL_TEST_ONLY.json"
    lock_sha = sha256(lock_path)
    lock = read_json(lock_path)
    lock_keys = {f"{model}/{dataset}/{seed}" for model, dataset, seed in roster}
    require(
        (runtime / "FINAL_TEST_ONLY.sha256").read_text().strip().split()[0] == lock_sha
        and lock["phase"] == "FINAL_TEST_ONLY" and lock["feature_manifest_sha256"] == feature_sha
        and lock["canonical_sha256"] == gate["canonical_sha256"]
        and lock["test_labels_opened_at_lock"] is False and set(lock["checkpoints"]) == lock_keys,
        "Final Test evaluation requires the complete 12-checkpoint selection lock",
    )
    receipts, artifacts, evaluations, predictions, masks = {}, {}, {}, {}, {}
    for model, dataset, seed in roster:
        key = (model, dataset, seed)
        receipt, artifact = selected_training(
            runtime, key, lock["checkpoints"][f"{model}/{dataset}/{seed}"], plan, feature_sha,
            groups[(dataset, "train")], require_weights,
        )
        if model == "cmerc":
            artifact["difficulty"] = verify_difficulty(
                runtime, key, receipt, artifacts[("m3net", dataset, seed)], groups[(dataset, "train")], feature_sha,
            )
        else:
            require(receipt["difficulty"] is None, "M³Net must remain uncalibrated")
        receipts[key], artifacts[key] = receipt, artifact
        for role in ROLES:
            result, prediction_path, support = verified_evaluation(
                runtime, key, role, receipt, groups[(dataset, role)], lock_sha
            )
            if (dataset, role) in masks:
                require(masks[(dataset, role)] == support, "Evaluation masks or class support differ between seeds")
            masks[(dataset, role)] = support
            evaluations[(*key, role)] = result
            predictions[(*key, role)] = prediction_path
    output.mkdir(parents=True, exist_ok=True)
    names = (PREDICTIONS, CLASSIFICATION, CALIBRATION, PUBLICATION, "M3NET_TRAINING_REPORT.md",
             "CMERC_TRAINING_REPORT.md", "FINAL_BASELINE_COMPARISON.md")
    require(not any((output / name).exists() for name in names), "Publication destination already has a result from a prior run")
    with TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging)
        manifest_rows = {}
        for (model, dataset, seed, role), original in predictions.items():
            relative = Path(PREDICTIONS, model, dataset, str(seed), f"{role}.csv")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
            result = evaluations[(model, dataset, seed, role)]
            manifest_rows[relative.as_posix()] = {"sha256": sha256(destination), "rows": result["rows"],
                                                  "checkpoint_sha256": result["checkpoint_sha256"]}
        readme = target / PREDICTIONS / "README.md"
        n_rows = sum(row["rows"] for row in manifest_rows.values())
        readme.write_text(
            "# LYX V2 逐话语预测\n\n"
            f"12 个锁定检查点的 Validation 与 Test 共 24 份 CSV、{n_rows:,} 行。"
            "每个文件按照 Canonical 对话与话语顺序保存 ID、序号、监督掩码、预测类别和所有类别的概率。"
            "监督目标保存在隔离评价目录。 [逐文件 SHA-256](../DOWNSTREAM_ARTIFACT_SHA256.json)\n", encoding="utf-8",
        )
        write_csv(target / CLASSIFICATION, collect_rows(evaluations, classify, seeds))
        write_csv(target / CALIBRATION, collect_rows(evaluations, calibrate, seeds))
        for model, name in (("m3net", "M3NET_TRAINING_REPORT.md"), ("cmerc", "CMERC_TRAINING_REPORT.md")):
            (target / name).write_text(model_report(model, evaluations, receipts, artifacts, seeds), encoding="utf-8")
        (target / "FINAL_BASELINE_COMPARISON.md").write_text(comparison(evaluations, seeds), encoding="utf-8")
        published = [name for name in names if name not in (PUBLICATION, PREDICTIONS)]
        published.append(f"{PREDICTIONS}/README.md")
        write_json(target / PUBLICATION, {
            "feature_manifest_sha256": feature_sha, "canonical_sha256": gate["canonical_sha256"],
            "protocol_sha256": sha256(PROTOCOL), "selection_lock_sha256": lock_sha,
            "feature_inference_index_sha256": gate["inference_input_sha256"],
            "seeds": seeds,
            "runtimes": {"biggpu": "~/lyx_v2_downstream_20261203", "artifact_locator": "runs/{model}_{dataset}_{seed}"},
            "training": {f"{model}/{dataset}/{seed}": rows for (model, dataset, seed), rows in artifacts.items()},
            "evaluation_receipts": {
                f"{model}/{dataset}/{seed}/{role}": sha256(path.with_name(f"{role}_metrics.json"))
                for (model, dataset, seed, role), path in predictions.items()
            },
            "predictions": manifest_rows,
            "reports": {name: {"sha256": sha256(target / name)} for name in published},
            "prediction_files_include_supervision_targets": False,
        })
        for name in names:
            shutil.move(str(target / name), str(output / name))
    print(f"Verified and published {len(roster)} selections, {len(predictions)} prediction files and {n_rows:,} Canonical rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--features-runtime", type=Path, default=FEATURES)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--require-checkpoint-bytes", action="store_true")
    args = parser.parse_args()
    publish(args.runtime, args.features_runtime, args.manifest, args.output, args.require_checkpoint_bytes)


if __name__ == "__main__":
    main()
