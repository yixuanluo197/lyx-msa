"""Audit and report matched and full-denominator IEMOCAP face-crop runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from plan_runs import checked_run, digest, read, score


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / "features_reconstructed_v2/iemocap_face_crop"
CANONICAL_SHA = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
MODEL_SHA = "afc397c6bd91aaf7d72cb50d2eed12f438a2229c745899b2176cc6ad46e093b1"
CLASSES = ("hap", "sad", "neu", "ang", "exc", "fru")
METRICS = ("accuracy", "macro_f1", "weighted_f1")
ROLES = ("train", "validation")
VIEWS = ("A", "B", "C")
VIEW_ZH = {"A": "整半栏视频", "B": "目标人脸", "C": "人脸和上下文"}
WIDTHS = (100, 512)
ARTIFACTS = ("effective.json", "epochs.jsonl", "checkpoint_best.pt", "checkpoint_last.pt", "selected_weights.npz")
CSV_NAME = "IEMOCAP_VISUAL_INPUT_ABLATION.csv"
REPORT_NAME = "IEMOCAP_3DCNN_FACE_CROP_MULTISEED.md"


def safe_ratio(numerator, count):
    return numerator / count if count else 0.0


def derived_scores(confusion, support):
    """Abstentions contribute to support and recall, but never to predictions."""
    n = len(CLASSES)
    if (len(confusion) != n or any(len(row) != n for row in confusion)
            or any(type(count) is not int or count < 0 for row in confusion for count in row)
            or len(support) != n or any(type(count) is not int or count <= 0 for count in support)):
        raise ValueError("Invalid six-class validation matrix or support")
    accepted = [sum(row) for row in confusion]
    abstained = [full - seen for full, seen in zip(support, accepted)]
    if min(abstained) < 0:
        raise ValueError("Predictions exceed the registered class support")
    predicted = [sum(column) for column in zip(*confusion)]
    tp = [confusion[i][i] for i in range(n)]
    precision = [safe_ratio(correct, seen) for correct, seen in zip(tp, predicted)]
    recall = [correct / count for correct, count in zip(tp, support)]
    f1 = [2 * correct / (expected + seen) for correct, expected, seen in zip(tp, support, predicted)]
    total = sum(support)
    return {
        "accuracy": sum(tp) / total,
        "macro_f1": mean(f1),
        "weighted_f1": sum(metric * count for metric, count in zip(f1, support)) / total,
        "precision": precision, "recall": recall, "class_f1": f1,
        "support": support, "predicted": predicted, "confusion": confusion,
        "abstained_per_class": abstained, "coverage": sum(accepted) / total,
    }


def check_scores(row, support, key, operational=False):
    actual = derived_scores(row["confusion"], support)
    if not operational and any(actual["abstained_per_class"]):
        raise ValueError(f"{key} has abstention on the matched cohort")
    integer_fields = ("support", "predicted") + (("abstained_per_class",) if operational else ())
    if any(row[field] != actual[field] for field in integer_fields):
        raise ValueError(f"{key} counts disagree with the confusion matrix")
    numeric_fields = METRICS + (("coverage",) if operational else ())
    for field in numeric_fields + ("precision", "recall", "class_f1"):
        values, expected = row[field], actual[field]
        values = values if isinstance(values, list) else [values]
        expected = expected if isinstance(expected, list) else [expected]
        if len(values) != len(expected) or any(not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
                                               for a, b in zip(values, expected)):
            raise ValueError(f"{key} metric differs from counts: {field}")
    if any(not math.isfinite(row[field]) or row[field] < 0 for field in ("loss", "weighted_loss")):
        raise ValueError(f"{key} invalid cross-entropy")
    return {**row, **actual}


def majority(train_support, validation_support):
    label = max(range(len(CLASSES)), key=lambda index: train_support[index])
    confusion = [[count if predicted == label else 0 for predicted in range(len(CLASSES))]
                 for count in validation_support]
    return {"prediction": CLASSES[label], "fit_support": train_support,
            **derived_scores(confusion, validation_support)}


def verify_cohort(runtime):
    path = runtime / "cohort.json"
    cohort = read(path)
    if (digest(ROOT / "canonical_split/canonical_split_manifest.json") != CANONICAL_SHA
            or cohort["canonical_sha256"] != CANONICAL_SHA or cohort["test_used"] is not False
            or cohort["roles"] != list(ROLES) or set(cohort["cache_receipts"]) != set(VIEWS)):
        raise ValueError("Expected the frozen Canonical Train/Validation cohort")
    canonical = read(ROOT / "canonical_split/canonical_split_manifest.json")["datasets"]["IEMOCAP"]["splits"]
    expected = [(role, key) for role in ROLES for key in canonical[role]["dialogue_ids"]]
    if [(row["role"], row["dialogue_id"]) for row in cohort["dialogues"]] != expected:
        raise ValueError("Cohort dialogue order or membership changed")
    for role in ROLES:
        selected = [row for dialogue in cohort["dialogues"] if dialogue["role"] == role
                    for row in dialogue["utterances"]]
        if len(selected) != canonical[role]["utterance_count"] or len({row["id"] for row in selected}) != len(selected):
            raise ValueError(f"Canonical {role} utterance count or uniqueness differs")
        if any(type(row["label"]) is not int or not -1 <= row["label"] < len(CLASSES) for row in selected):
            raise ValueError(f"{role}: cohort labels differ from the six-class protocol")
        labelled = [row for row in selected if row["label"] >= 0]
        common = [row for row in labelled if row["common"]]
        known = cohort["summary"][role]
        if (known["utterances"] != len(selected) or known["labeled"] != len(labelled)
                or known["common"] != len(common)
                or sum(len(row["common"]) for row in common) != known["common_windows"]):
            raise ValueError(f"{role}: cohort summary disagrees with registered window counts")
        for name, rows in (("full_support", labelled), ("common_support", common)):
            if known[name] != [sum(row["label"] == label for row in rows) for label in range(len(CLASSES))]:
                raise ValueError(f"{role}: registered support disagrees with labels")
        for row in labelled:
            intersection = sorted(set(row["windows"]["A"]) & set(row["windows"]["B"]) & set(row["windows"]["C"]))
            if intersection != row["common"]:
                raise ValueError(f"{role}: window matching is not the registered intersection")
        for view in VIEWS:
            data = known["views"][view]
            if (data["labeled_available"] != sum(bool(row["windows"][view]) for row in labelled)
                    or data["labeled_windows"] != sum(len(row["windows"][view]) for row in labelled)):
                raise ValueError(f"{role}/{view}: operational denominator differs")
            cache_path = runtime / "cache" / view / "receipt.json"
            if cache_path.is_file() and digest(cache_path) != cohort["cache_receipts"][view]:
                raise ValueError(f"{view}: local cache receipt has drifted")
    return cohort, digest(path)


def verify_run(runtime, name, stage, view, width, seed, cohort, cohort_sha, protocol, verify_weights):
    receipt = checked_run(runtime, name, cohort_sha, verify_weights)
    result = receipt["effective"]
    root = runtime / "runs" / name
    pinned = {
        "protocol_sha256": digest(HERE / "protocol.json"), "trainer_sha256": digest(HERE / "train.py"),
        "training_primitives_sha256": digest(HERE.parent / "iemocap_optimization/train_native.py"),
        "model_sha256": MODEL_SHA, "canonical_sha256": CANONICAL_SHA,
        "cache_receipt_sha256": cohort["cache_receipts"][view],
    }
    if any(result[key] != value for key, value in pinned.items()):
        raise ValueError(f"{name} source, protocol or cache hash mismatch")
    actual = {"stage": stage, "view": view, "width": width, "seed": seed, **protocol["base"],
              "epochs": protocol[stage]["epochs"], "min_epochs": protocol[stage]["minimum_epochs"],
              "patience": protocol[stage]["patience"]}
    support = {role: cohort["summary"][role]["common_support"] for role in ROLES}
    if (any(result[key] != value for key, value in actual.items()) or result["matched_support"] != support
            or result["class_order"] != list(CLASSES) or result != read(root / "effective.json")
            or set(receipt["sha256"]) != set(ARTIFACTS) or result["test_used"] is not False):
        raise ValueError(f"{name} effective protocol mismatch")
    epochs = [json.loads(line) for line in (root / "epochs.jsonl").read_text().splitlines()]
    if [epoch["epoch"] for epoch in epochs] != list(range(1, len(epochs) + 1)):
        raise ValueError(f"{name} unordered or missing epochs")
    for epoch in epochs:
        prefix = f"{name}/epoch{epoch['epoch']}"
        check_scores(epoch["train"], support["train"], f"{prefix}/train")
        check_scores(epoch["validation_matched"], support["validation"], f"{prefix}/matched")
        if (epoch["train"]["windows"] != sum(support["train"])
                or epoch["validation_matched"]["windows"] != cohort["summary"]["validation"]["common_windows"]):
            raise ValueError(f"{prefix}: temporal windows differ from cohort")
    operational = check_scores(receipt["validation_operational"], cohort["summary"]["validation"]["full_support"],
                                f"{name}/operational", operational=True)
    observed = cohort["summary"]["validation"]["views"][view]
    if (sum(operational["predicted"]) != observed["labeled_available"]
            or operational["windows"] != observed["labeled_windows"]):
        raise ValueError(f"{name} operational predictions differ from availability")
    evidence = {
        **pinned, "experiment_config_sha256": result["config_sha256"],
        "receipt_sha256": digest(root / "training_receipt.json"),
        "train_log_sha256": digest(runtime / "logs" / (name + ".log")),
        "artifacts": receipt["sha256"], "verified_checkpoint_bytes": verify_weights,
    }
    return {**receipt, "validation_operational": operational, "evidence": evidence}


def expected_specs(protocol, stage, views):
    seeds = [protocol["screen"]["seed"]] if stage == "screen" else protocol["confirmation"]["seeds"]
    return [(f"{stage}_{view}{width}_{seed}", stage, view, width, seed)
            for seed in seeds for view in views for width in WIDTHS]


def verify_plan(runtime, stage, specs, cohort_sha):
    manifest = read(runtime / f"{stage}_plan.json")
    if (manifest["stage"] != stage or manifest["cohort_sha256"] != cohort_sha
            or manifest["jobs"] != [spec[0] for spec in specs]):
        raise ValueError(f"{stage} registered jobs differ from the declared protocol")
    return manifest


def mean_sd(values):
    return {"mean": mean(values), "sample_sd": stdev(values), "n": len(values)}


def average_metrics(runs, field):
    return {metric: mean(run["best"]["validation_matched"][metric] if field == "validation_matched"
                         else run[field][metric] for run in runs) for metric in METRICS}


def survey_confirmation(runs, baseline, width, view, seeds):
    selected = {run["effective"]["seed"]: run for run in runs
                if run["effective"]["width"] == width and run["effective"]["view"] == view}
    if set(selected) != set(seeds):
        raise ValueError(f"Missing paired seeds for {view}{width}")
    by_seed = {}
    for seed in seeds:
        entry = selected[seed]
        best = entry["best"]
        oper = entry["validation_operational"]
        by_seed[seed] = {
            "name": entry["effective"]["name"], "best_epoch": best["epoch"], "epochs_completed": entry["completed_epochs"],
            "train_online": best["train"], "validation_matched": best["validation_matched"],
            "validation_operational": oper, "operational_beats_majority_on_all_metrics":
                all(oper[metric] > baseline[metric] for metric in METRICS),
        }
    group = {
        "view": view, "width": width, "by_seed": by_seed,
        "numerical_readiness": all(run["operational_beats_majority_on_all_metrics"] for run in by_seed.values()),
        "online_minus_matched": {
            field: mean_sd([by_seed[seed]["train_online"][field] - by_seed[seed]["validation_matched"][field]
                            for seed in seeds]) for field in METRICS},
    }
    for field in ("train_online", "validation_matched", "validation_operational"):
        group[field] = {metric: mean_sd([by_seed[seed][field][metric] for seed in seeds]) for metric in METRICS}
        if field != "train_online":
            group[field]["per_class_f1"] = {
                label: mean_sd([by_seed[seed][field]["class_f1"][i] for seed in seeds]) for i, label in enumerate(CLASSES)}
    return group


def paired_deltas(groups, face, seeds, screen_seed):
    fresh = [seed for seed in seeds if seed != screen_seed]
    result = {}
    for field in ("validation_matched", "validation_operational"):
        comparisons = {}
        for width in WIDTHS:
            target, reference = [groups[f"{view}{width}"]["by_seed"] for view in (face, "A")]
            comparisons[f"{face}{width}_minus_A{width}"] = (target, reference)
        for view in ("A", face):
            comparisons[f"{view}512_minus_{view}100"] = tuple(groups[f"{view}{width}"]["by_seed"] for width in reversed(WIDTHS))
        result[field] = {}
        for name, (target, reference) in comparisons.items():
            by_seed = {seed: {metric: target[seed][field][metric] - reference[seed][field][metric] for metric in METRICS}
                       for seed in seeds}
            result[field][name] = {
                "by_seed": by_seed,
                "mean_sd": {metric: mean_sd([by_seed[seed][metric] for seed in seeds]) for metric in METRICS},
                "fresh_seeds": {metric: mean_sd([by_seed[seed][metric] for seed in fresh]) for metric in METRICS},
            }
    return result


def json_cell(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def split_columns(prefix, metrics=None):
    scalar_fields = (*METRICS, "coverage")
    vector_fields = ("support", "predicted", "precision", "recall", "class_f1", "confusion", "abstained_per_class")
    metrics = metrics or {}
    row = {f"{prefix}_{key}": metrics.get(key) for key in scalar_fields}
    row.update({f"{prefix}_{key}": json_cell(metrics[key]) if key in metrics else None for key in vector_fields})
    row.update({f"{prefix}_ce_when_observed": metrics.get("loss"), f"{prefix}_windows": metrics.get("windows")})
    return row


def csv_rows(runs, baselines):
    for name, label in (("majority_matched", "matched"), ("majority_full", "operational")):
        yield {
            "run": name, "stage": "baseline", "view": None, "width": None, "seed": None,
            "epochs_completed": 0, "best_epoch": None, "parameters": None, "majority_label": baselines[label]["prediction"],
            **split_columns("train_online"), **split_columns("validation_matched", baselines["matched"] if label == "matched" else None),
            **split_columns("validation_operational", baselines["operational"] if label == "operational" else None),
            "online_minus_matched_accuracy_pp": None, "online_minus_matched_macro_f1_pp": None,
            "online_minus_matched_weighted_f1_pp": None, "amp_skips": None, "receipt_sha256": None,
            "epochs_sha256": None, "weights_sha256": None,
        }
    for run in runs:
        config, best = run["effective"], run["best"]
        train, matched = best["train"], best["validation_matched"]
        yield {
            "run": config["name"], "stage": config["stage"], "view": config["view"], "width": config["width"],
            "seed": config["seed"], "epochs_completed": run["completed_epochs"], "best_epoch": best["epoch"],
            "parameters": config["parameters"], "majority_label": None,
            **split_columns("train_online", {**train, "coverage": 1.0}),
            **split_columns("validation_matched", {**matched, "coverage": 1.0}),
            **split_columns("validation_operational", run["validation_operational"]),
            **{f"online_minus_matched_{metric}_pp": 100 * (train[metric] - matched[metric]) for metric in METRICS},
            "amp_skips": run["amp_skips"], "receipt_sha256": run["evidence"]["receipt_sha256"],
            "epochs_sha256": run["sha256"]["epochs.jsonl"], "weights_sha256": run["sha256"]["selected_weights.npz"],
        }


def as_pct(value):
    return f"{100 * value:.2f}%"


def formatted_score(result):
    return " / ".join(as_pct(result[metric]) for metric in METRICS)


def formatted_group(result):
    return " / ".join(f"{100 * result[metric]['mean']:.2f} ± {100 * result[metric]['sample_sd']:.2f}" for metric in METRICS)


def markdown(summary, screen_runs):
    cohort, bases, screen = summary["cohort"], summary["baselines"], summary["screen"]
    lines = [
        "# IEMOCAP 原生 3D-CNN 人脸输入复验",
        "",
        f"固定 Canonical Train 和 Validation。A 为整半栏，B 为对齐目标人脸，C 为同一目标人脸和头肩上下文。"
        f"三路对照共享同一批话语和原始时间窗，输入均为 48×48 RGB、8 FPS、16 帧、步长 8 帧。"
        f"匹配 Train 有 {cohort['train']['common']}/{cohort['train']['labeled']} 条有标签话语，"
        f"匹配 Validation 有 {cohort['validation']['common']}/{cohort['validation']['labeled']} 条，"
        f"分别使用 {cohort['train']['common_windows']} 和 {cohort['validation']['common_windows']} 个可用原始窗。"
        "训练时每条话语每轮抽一个共同窗。选模对每条 Validation 话语平均共同窗 logits，"
        "先取最高 Macro-F1，平分取较高 Weighted-F1，再取较早轮次。 [固定协议](protocol.json)",
        "",
        "选中轮另用各输入自身有效窗评估全部有标签 Validation。缺失行弃权，计入准确率分母和对应类的召回分母，"
        "预测类别的支持数来自实际预测。运行统计按 Accuracy／Macro-F1／Weighted-F1 顺序展示。"
        "交叉熵只对有预测的行计算。Train 在线指标来自参数更新中的抽样窗口，"
        "和 Validation 的固定权重全窗指标之间的差距用作泛化诊断。 [逐运行指标与混淆矩阵](" + CSV_NAME + ")",
        "",
        "| 多数类口径 | Train 得到的类别 | Validation 话语 | Accuracy／Macro-F1／Weighted-F1 |",
        "|---|---|---:|---|",
        f"| 匹配分母 | `{bases['matched']['prediction']}` | {sum(bases['matched']['support'])} | {formatted_score(bases['matched'])} |",
        f"| 完整 Canonical 分母 | `{bases['operational']['prediction']}` | {sum(bases['operational']['support'])} | "
        f"{formatted_score(bases['operational'])} |",
        "",
        "## A／B／C 固定种子筛选",
        "",
        f"种子 `{screen['seed']}` 的六项训练各使用 12 轮预算。"
        f"在两种读出宽度上对匹配 Validation Macro-F1 取均值，B 为 {as_pct(screen['means']['B']['macro_f1'])}，"
        f"C 为 {as_pct(screen['means']['C']['macro_f1'])}，因此保留 {screen['face_view']} 与 A 作同预算复验。",
        "",
        "| 输入／读出 | 选中轮 | Train 在线 | 匹配 Validation | 全量 Validation，缺失计弃权 | 全量有效预测 |",
        "|---|---:|---|---|---|---:|",
    ]
    for run in screen_runs:
        cfg, best, oper = run["effective"], run["best"], run["validation_operational"]
        lines.append(f"| {cfg['view']}{cfg['width']} {VIEW_ZH[cfg['view']]} | {best['epoch']} | {formatted_score(best['train'])} | "
                     f"{formatted_score(best['validation_matched'])} | {formatted_score(oper)} | "
                     f"{sum(oper['predicted'])}/{sum(oper['support'])} |")
    if not summary["confirmation"]:
        lines.extend(["", "本报告仅包含已校验的筛选阶段。"])
        return "\n".join(lines) + "\n"
    groups = summary["confirmation"]["groups"]
    face = screen["face_view"]
    lines.extend([
        "",
        "## 配对三种子复验",
        "",
        "A 与胜出的脸部输入分别训练 100 和 512 维，每组运行三个种子。最多 40 轮，"
        "从第 20 轮起按 10 轮耐心值早停。表中的排名由配对对比和覆盖率共同解释。"
        "均值按百分比，样本标准差按 n−1 计算并用百分点表示。种子 20261201 也参与初筛。"
        "只看两项新增种子的差值可检查筛选种子对结论的影响。多个种子仍共享同一个固定验证集。B 的证据来自固定种子筛选。",
        "",
        "| 输入／读出 | 匹配 Validation 均值 ± SD | 全量 Validation 均值 ± SD | 全量三指标超多数类的种子 |",
        "|---|---|---|---:|",
    ])
    for key, group in groups.items():
        passed = sum(row["operational_beats_majority_on_all_metrics"] for row in group["by_seed"].values())
        lines.append(f"| {key} | {formatted_group(group['validation_matched'])} | "
                     f"{formatted_group(group['validation_operational'])} | {passed}/3 |")
    lines.extend([
        "",
        "| 输入／读出 | Train 在线减匹配 Validation 差距，均值 ± SD（百分点） |",
        "|---|---|",
    ])
    for key, group in groups.items():
        lines.append(f"| {key} | {formatted_group(group['online_minus_matched'])} |")
    lines.extend([
        "",
        "| 输入／读出 | 种子 | 选中／完成轮 | Train 在线 | 匹配 Validation | 全量 Validation | 预测／全量 |",
        "|---|---:|---:|---|---|---|---:|",
    ])
    for key, group in groups.items():
        for seed, row in group["by_seed"].items():
            oper = row["validation_operational"]
            lines.append(f"| {key} | {seed} | {row['best_epoch']}／{row['epochs_completed']} | "
                         f"{formatted_score(row['train_online'])} | {formatted_score(row['validation_matched'])} | "
                         f"{formatted_score(oper)} | {sum(oper['predicted'])}/{sum(oper['support'])} |")
    lines.extend([
        "",
        "| 配对差值 | 匹配 Macro-F1，三种子均值 ± SD | 匹配 Macro-F1，两个新种子均值 ± SD | 全量 Macro-F1，三种子均值 ± SD | 全量 Macro-F1，两个新种子均值 ± SD |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, matched in summary["paired"]["validation_matched"].items():
        full = summary["paired"]["validation_operational"][name]
        results = (matched["mean_sd"], matched["fresh_seeds"], full["mean_sd"], full["fresh_seeds"])
        columns = [f"{100 * result['macro_f1']['mean']:+.2f} ± {100 * result['macro_f1']['sample_sd']:.2f}"
                   for result in results]
        lines.append(f"| {name.replace('_minus_', ' − ')} | {' | '.join(columns)} |")
    lines.extend([
        "",
        "### 逐类表现",
        "",
        "| 输入／读出与口径 | hap | sad | neu | ang | exc | fru |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key, group in groups.items():
        for field, label in (("validation_matched", "匹配"), ("validation_operational", "全量")):
            columns = [as_pct(group[field]["per_class_f1"][category]["mean"]) for category in CLASSES]
            lines.append(f"| {key} {label}平均 F1 | {' | '.join(columns)} |")
    matching = max(groups, key=lambda key: groups[key]["validation_matched"]["macro_f1"]["mean"])
    operational = max(groups, key=lambda key: groups[key]["validation_operational"]["macro_f1"]["mean"])
    numerical = [key for key, group in groups.items() if group["numerical_readiness"]]
    eligibility = "、".join(numerical) if numerical else "无"
    lines.extend([
        "",
        f"匹配口径的平均 Macro-F1 最高为 {matching}，全量口径的最高为 {operational}。"
        f"在每个种子上同时超过全部三项全量多数类指标的配置为{eligibility}。"
        "正式发布还需核对人工质量证据和原视频重复推理。 [质量审计](FACE_CROP_QUALITY_AUDIT.md) · [最终判定](IEMOCAP_VISUAL_FINAL_READINESS.md)",
        "",
        f"目录内的指标来自 {len(screen_runs)} 项筛选和 {len(summary['confirmation']['run_names'])} 项独立复验。"
        "逐运行 SHA-256 与训练输出路径见最终配置。本轮的拟合、选模与评估记录均限定在 Train 或 Validation。"
        " [配置与证据](IEMOCAP_VISUAL_FINAL_CONFIG.json)",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("screen", "all"), default="all")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--verify-weights", action="store_true")
    args = parser.parse_args()
    protocol = read(HERE / "protocol.json")
    if (protocol["roles"] != list(ROLES) or protocol["views"] != list(VIEWS)
            or protocol["widths"] != list(WIDTHS)):
        raise ValueError("Public protocol is inconsistent with the reporting task")
    cohort, cohort_sha = verify_cohort(args.runtime)
    counts = cohort["summary"]
    baselines = {
        "matched": majority(counts["train"]["common_support"], counts["validation"]["common_support"]),
        "operational": majority(counts["train"]["full_support"], counts["validation"]["full_support"]),
    }
    specs = expected_specs(protocol, "screen", VIEWS)
    verify_plan(args.runtime, "screen", specs, cohort_sha)
    screen_runs = [verify_run(args.runtime, *spec, cohort, cohort_sha, protocol, args.verify_weights) for spec in specs]
    means = {view: average_metrics([run for run in screen_runs if run["effective"]["view"] == view], "validation_matched")
             for view in VIEWS}
    face = max(("B", "C"), key=lambda view: score(means[view]))
    summary = {
        "roles": list(ROLES), "class_order": list(CLASSES), "test_used": False,
        "canonical_sha256": CANONICAL_SHA, "cohort_sha256": cohort_sha, "cohort": counts,
        "cache_receipt_sha256": cohort["cache_receipts"], "baselines": baselines,
        "screen": {"face_view": face, "seed": protocol["screen"]["seed"], "means": means,
                   "run_names": [spec[0] for spec in specs]},
        "confirmation": {}, "paired": {},
    }
    followup = []
    if args.stage == "all":
        specs = expected_specs(protocol, "confirmation", ("A", face))
        registered = verify_plan(args.runtime, "confirmation", specs, cohort_sha)
        if registered["face_view"] != face or registered["screen_means"] != {view: means[view] for view in ("B", "C")}:
            raise ValueError("Face-view selection differs from audited screening")
        followup = [verify_run(args.runtime, *spec, cohort, cohort_sha, protocol, args.verify_weights) for spec in specs]
        seeds = protocol["confirmation"]["seeds"]
        groups = {f"{view}{width}": survey_confirmation(followup, baselines["operational"], width, view, seeds)
                  for view in ("A", face) for width in WIDTHS}
        leaders = {field: max(groups, key=lambda key: groups[key][field]["macro_f1"]["mean"])
                   for field in ("validation_matched", "validation_operational")}
        numeric_gate = [key for key, group in groups.items() if group["numerical_readiness"]]
        summary["confirmation"] = {
            "groups": groups, "run_names": [spec[0] for spec in specs], "seeds": seeds,
            "mean_macro_f1_leaders": leaders, "numerical_gate_passed": numeric_gate,
        }
        summary["paired"] = paired_deltas(groups, face, seeds, protocol["screen"]["seed"])
    runs = screen_runs + followup
    for run in runs:
        path = args.runtime / "runs" / run["effective"]["name"] / "epochs.jsonl"
        run["amp_skips"] = sum(json.loads(line)["train"]["amp_skips"] for line in path.read_text().splitlines())
    summary["run_evidence"] = {run["effective"]["name"]: run["evidence"] for run in runs}
    report_dir = args.output or (args.runtime / "screen_preview" if args.stage == "screen" else HERE)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv_rows(runs, baselines))
    with (report_dir / CSV_NAME).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (report_dir / REPORT_NAME).write_text(markdown(summary, screen_runs), encoding="utf-8")
    output = args.summary or args.runtime / ("screen_summary.json" if args.stage == "screen" else "summary.json")
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(screen_runs)} screen and {len(followup)} confirmation runs; selected face input {face}")


if __name__ == "__main__":
    main()
