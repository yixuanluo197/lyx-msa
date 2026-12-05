"""Render Clean Baseline V1 reports from verified aggregate records only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
from io import StringIO
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "confidence_calibration/clean_e1"
OUT = ROOT / "reports/clean_e1_confidence_calibration"
DATASETS = ("IEMOCAP", "MELD")
MODELS = {"m3net": "M³Net", "cmerc": "CMERC"}
SEEDS = tuple(range(20261203, 20261208))
GROUPS = tuple(product(DATASETS, MODELS))
COUNTS = {"IEMOCAP": {"validation": 646, "test": 1622, "folds": 12},
          "MELD": {"validation": 1109, "test": 2610, "folds": 114}}
METHODS = ("E0", "E1")
METRICS = {"ece": "ECE", "mce": "MCE", "rmsce": "RMSCE", "binary_brier": "Binary Brier",
           "binary_nll": "Binary NLL", "auroc": "AUROC", "auprc": "AUPRC"}
FRACTION = frozenset(("ece", "mce", "rmsce", "auroc", "auprc", "mean_confidence", "accuracy", "signed_gap"))
ERRORS = ("ece", "mce", "rmsce", "binary_brier", "binary_nll")
CLASS = ("accuracy", "weighted_f1", "macro_f1")
RANK_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def check_metric_bundle(value, count):
    for name in (*METRICS, "mean_confidence", "accuracy"):
        number = value[name]
        if name in ("auroc", "auprc") and number is None:
            continue
        require(type(number) in (int, float) and isfinite(number) and number >= 0
                and (number <= 1 + 1e-13 or name == "binary_nll"),
                f"Invalid aggregate metric {name}")
    bins = value["bins"]
    indices, coverage = set(), 0
    for item in bins:
        index, size = item["index"], item["count"]
        require(type(index) is int and 0 <= index < 15 and index not in indices
                and type(size) is int and size > 0, "Malformed or repeated reliability bin")
        indices.add(index)
        coverage += size
        require(all(isfinite(item[k]) and 0 <= item[k] <= 1 + 1e-13
                    for k in ("confidence", "accuracy")), "Invalid reliability bin centroid")
        require(index / 15 - 1e-13 <= item["confidence"] <= (index + 1) / 15 + 1e-13,
                "Reliability centroid falls outside the fixed bin")
    require(coverage == count, "Reliability bin coverage differs from the evaluation cohort")
    for key in ("mean_confidence", "accuracy"):
        metric_key = "confidence" if key == "mean_confidence" else key
        weighted = sum(row["count"] * row[metric_key] for row in bins) / count
        require(isclose(weighted, value[key], rel_tol=0, abs_tol=1e-12),
                f"Per-bin and full-data {key} disagree")


def fold_count(value):
    return len(value) if isinstance(value, list) else value


def validate(results, parameters):
    expected = {f"{dataset}/{model}/{seed}" for (dataset, model), seed in product(GROUPS, SEEDS)}
    runs, fitted = results["runs"], parameters["calibrators"]
    require(set(runs) == expected and set(fitted) == expected, "Incomplete or unexpected 20-run roster")
    for key, run in runs.items():
        dataset, model, seed = key.split("/")
        counts, cfg = COUNTS[dataset], fitted[key]
        require((run["dataset"], run["model"], int(run["seed"])) == (dataset, model, int(seed)),
                "Run identifier disagrees with its contents")
        require(cfg["fit_status"] in ("success", "fitted", "converged", "ok")
                and cfg["validation_samples"] == counts["validation"]
                and cfg["validation_correct"] > 0 and cfg["validation_incorrect"] > 0
                and cfg["validation_correct"] + cfg["validation_incorrect"] == counts["validation"]
                and 0 < cfg["n_iter"] <= 2000
                and all(is_digest(cfg[field]) for field in ("checkpoint_sha256", "validation_predictions_sha256"))
                and all(isfinite(cfg[k]) for k in ("a", "b")), "Missing or invalid Logistic fit provenance")
        test, oof = run["test"], run["oof"]
        require(oof["total_folds"] == counts["folds"]
                and fold_count(oof["successful_folds"]) + fold_count(oof["failed_folds"]) == counts["folds"]
                and 0 <= oof["covered_rows"] <= cfg["validation_samples"], "OOF counts differ from LODO design")
        require((fold_count(oof["failed_folds"]) == 0) == (oof["covered_rows"] == cfg["validation_samples"]),
                "OOF fold success and evaluated sample coverage disagree")
        for role, size in ((test, counts["test"]), (oof, oof["covered_rows"])):
            if size:
                for method in METHODS:
                    check_metric_bundle(role[method], size)
                require(role["E0"]["accuracy"] == role["E1"]["accuracy"], "Paired correctness targets changed")
        require(all(0 <= test["classification"][k] <= 100 for k in CLASS)
                and isclose(100 * test["E0"]["accuracy"], test["classification"]["accuracy"],
                            rel_tol=0, abs_tol=1e-10), "Frozen classification snapshot disagrees with binary target")
    return runs, fitted


def values(metrics, name):
    if name == "signed_gap":
        return metrics["mean_confidence"] - metrics["accuracy"]
    return metrics[name]


def scale(name, value):
    return None if value is None else value * (100 if name in FRACTION else 1)


def delta(left, right):
    return None if left is None or right is None else right - left


def paired_list(runs, role, name):
    return [(scale(name, values(r[role]["E0"], name)), scale(name, values(r[role]["E1"], name)))
            for r in runs if role != "oof" or r[role]["covered_rows"]]


def by_group(runs, dataset, model):
    return [runs[f"{dataset}/{model}/{seed}"] for seed in SEEDS]


def stats(series):
    values_present = [v for v in series if v is not None]
    return (mean(values_present), stdev(values_present) if len(values_present) > 1 else None) if values_present else (None, None)


def twin_summary(pairs):
    first = [p[0] for p in pairs]
    second = [p[1] for p in pairs]
    differences = [delta(a, b) for a, b in pairs]
    first_mean, first_sd = stats(first)
    second_mean, second_sd = stats(second)
    diff_mean, diff_sd = stats(differences)
    return {"n_e0": sum(v is not None for v in first), "n_e1": sum(v is not None for v in second),
            "n_paired": sum(v is not None for v in differences),
            "e0_mean": first_mean, "e0_sample_sd": first_sd, "e1_mean": second_mean, "e1_sample_sd": second_sd,
            "e1_minus_e0_mean": diff_mean, "e1_minus_e0_sample_sd": diff_sd,
            "n_lower": sum(v is not None and v < -RANK_TOLERANCE for v in differences),
            "n_tied": sum(v is not None and abs(v) <= RANK_TOLERANCE for v in differences),
            "n_higher": sum(v is not None and v > RANK_TOLERANCE for v in differences)}


def write_csv(fields, rows):
    body = StringIO(newline="")
    writer = csv.DictWriter(body, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return body.getvalue()


def units(name):
    return "percent" if name in FRACTION or name.startswith("classification_") else "unitless"


def test_seed_csv(runs, fitted):
    names = (*METRICS, "mean_confidence", "accuracy", "signed_gap")
    fields = ["dataset", "model", "seed", "test_rows", "checkpoint_sha256", "validation_predictions_sha256",
              *[f"classification_{name}_pct" for name in CLASS]]
    fields += [f"{method}_{name}_{units(name)}" for name, method in product(names, (*METHODS, "E1_minus_E0"))]
    rows = []
    for dataset, model in GROUPS:
        for seed in SEEDS:
            key = f"{dataset}/{model}/{seed}"
            run, cfg = runs[key], fitted[key]
            row = {"dataset": dataset, "model": model, "seed": seed, "test_rows": COUNTS[dataset]["test"],
                   **{field: cfg[field] for field in ("checkpoint_sha256", "validation_predictions_sha256")},
                   **{f"classification_{name}_pct": run["test"]["classification"][name] for name in CLASS}}
            for name in names:
                a, b = paired_list([run], "test", name)[0]
                label = f"{name}_{units(name)}"
                row.update({f"E0_{label}": a, f"E1_{label}": b, f"E1_minus_E0_{label}": delta(a, b)})
            rows.append(row)
    return write_csv(fields, rows)


def oof_seed_csv(runs):
    names = (*METRICS, "mean_confidence", "accuracy", "signed_gap")
    fields = ["dataset", "model", "seed", "validation_rows", "oof_rows", "total_folds",
              "successful_folds", "failed_folds"]
    fields += [f"{method}_{name}_{units(name)}" for name, method in product(names, (*METHODS, "E1_minus_E0"))]
    rows = []
    for group in GROUPS:
        dataset, model = group
        for run in by_group(runs, *group):
            oof = run["oof"]
            row = {"dataset": dataset, "model": model, "seed": run["seed"],
                   "validation_rows": COUNTS[dataset]["validation"], "oof_rows": oof["covered_rows"],
                   "total_folds": oof["total_folds"],
                   **{name: fold_count(oof[name]) for name in ("successful_folds", "failed_folds")}}
            if oof["covered_rows"]:
                for name in names:
                    a, b = paired_list([run], "oof", name)[0]
                    label = f"{name}_{units(name)}"
                    row.update({f"E0_{label}": a, f"E1_{label}": b, f"E1_minus_E0_{label}": delta(a, b)})
            rows.append(row)
    return write_csv(fields, rows)


def summary_csv(runs):
    rows = []
    for dataset, model in GROUPS:
        cohort = by_group(runs, dataset, model)
        for role in ("test", "oof"):
            for name in (*METRICS, "mean_confidence", "accuracy", "signed_gap"):
                rows.append({"dataset": dataset, "model": model, "role": role, "metric": name, "unit": units(name),
                             **twin_summary(paired_list(cohort, role, name))})
        for name in CLASS:
            pairs = [(value, value) for r in cohort for value in [r["test"]["classification"][name]]]
            rows.append({"dataset": dataset, "model": model, "role": "test", "metric": f"classification_{name}",
                         "unit": "percent", **twin_summary(pairs)})
    return write_csv(list(rows[0]), rows)


def fmt(value, digits=2, signed=False):
    if value is None:
        return "N/A"
    sign = "+" if signed else ""
    if abs(value) < 0.5 * 10**(-digits):
        value = 0.0
    return f"{value:{sign}.{digits}f}"


def mean_sd(average, sd, name, signed=False):
    digits = 4 if name.startswith("binary_") else 2
    return "N/A" if average is None else f"{fmt(average, digits, signed)} ± {fmt(sd, digits)}"


def detail_table(dataset, runs):
    text = [f"# {dataset} Clean Test 逐 Seed 对比", "",
            "ECE、MCE、RMSCE、AUROC、AUPRC 用百分数。Δ 是同 Seed 的 E1−E0，百分数指标的 Δ 用百分点。"
            f"每行对应 {COUNTS[dataset]['test']:,} 条已知标签的同一批 Test 话语。", ""]
    for model, title in MODELS.items():
        text += [f"## {title}", "",
                 "| Seed | 状态 | " + " | ".join(METRICS.values()) + " |",
                 "| ---: | --- | " + " | ".join(["---:"] * len(METRICS)) + " |"]
        for r in by_group(runs, dataset, model):
            pair = {name: paired_list([r], "test", name)[0] for name in METRICS}
            for state, index in (("E0", 0), ("E1", 1), ("Δ", 2)):
                formatted = [fmt(p[index] if index < 2 else delta(*p), 4 if name.startswith("binary_") else 2,
                                 index == 2) for name, p in pair.items()]
                text.append(f"| {r['seed']} | {state} | " + " | ".join(formatted) + " |")
        text.append("")
    text += ["[完整逐 Seed CSV](PER_SEED_TEST_METRICS.csv) · [五 Seed 汇总与解释](FINAL_REPORT.md)", ""]
    return "\n".join(text)


def reliability_svg(runs):
    width, height, pad, span = 960, 790, 76, 257
    output = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
              '<title id="title">Clean Baseline V1 reliability on Test</title>',
              '<desc id="description">Four panels compare raw confidence and validation-fitted logistic confidence across the five frozen seeds. Bin centers are occupancy-weighted descriptive averages.</desc>',
              '<rect width="960" height="790" fill="#fff"/>',
              '<g font-family="system-ui,Arial,sans-serif" fill="#17293a">',
              '<text x="32" y="38" font-size="25" font-weight="650">Clean Test reliability</text>',
              '<text x="33" y="62" font-size="14" fill="#415466">15 equal-width bins · observed correctness vs. confidence · five-seed bin counts</text>']
    for i, (dataset, model) in enumerate(GROUPS):
        x, y = pad + (i % 2) * 463, 105 + (i // 2) * 315
        output += [f'<text x="{x}" y="{y - 12}" font-size="16" font-weight="600">{escape(dataset + " — " + MODELS[model])}</text>',
                   f'<rect x="{x}" y="{y}" width="{span}" height="{span}" fill="#fbfcfd" stroke="#d2dce4"/>']
        for tick in range(6):
            point = tick / 5
            sx, sy = x + span * point, y + span * (1 - point)
            output += [f'<path d="M{sx} {y}v{span} M{x} {sy}h{span}" stroke="#e2e8ee"/>',
                       f'<text x="{sx}" y="{y+span+16}" text-anchor="middle" font-size="11">{point:g}</text>',
                       f'<text x="{x-8}" y="{sy+4}" text-anchor="end" font-size="11">{point:g}</text>']
        output += [f'<path d="M{x} {y+span}l{span} -{span}" stroke="#7b8b9a" stroke-dasharray="5 4"/>',
                   f'<text x="{x+span/2}" y="{y+span+33}" font-size="12" text-anchor="middle">Mean confidence</text>',
                   f'<text x="{x-36}" y="{y+span/2}" font-size="12" text-anchor="middle" transform="rotate(-90 {x-36} {y+span/2})">Observed accuracy</text>']
        cohort = by_group(runs, dataset, model)
        for method, color in (("E0", "#17668a"), ("E1", "#ae501e")):
            pooled = defaultdict(list)
            for r in cohort:
                for b in r["test"][method]["bins"]:
                    pooled[b["index"]].append(b)
            points = []
            for bins in (pooled[index] for index in sorted(pooled)):
                n = sum(b["count"] for b in bins)
                q, correct = (sum(b["count"] * b[name] for b in bins) / n for name in ("confidence", "accuracy"))
                points.append((x + span * q, y + span * (1 - correct)))
            output.append(f'<polyline points="{" ".join(f"{qx:.3f},{qy:.3f}" for qx, qy in points)}" fill="none" stroke="{color}" stroke-width="1.6"/>')
            for qx, qy in points:
                if method == "E0":
                    output.append(f'<circle cx="{qx:.3f}" cy="{qy:.3f}" r="3.5" fill="{color}" stroke="#fff" stroke-width=".6"/>')
                else:
                    output.append(f'<path d="M{qx:.3f} {qy-4.5:.3f}l4.5 4.5 -4.5 4.5 -4.5 -4.5z" fill="{color}" stroke="#fff" stroke-width=".6"/>')
    output += ['<circle cx="47" cy="748" r="4" fill="#17668a"/>',
               '<text x="58" y="753" font-size="14">E0 raw confidence</text>',
               '<path d="M241 743l5 5 -5 5 -5 -5z" fill="#ae501e"/>',
               '<text x="254" y="753" font-size="14">E1 logistic confidence</text>',
               '<path d="M473 748h32" stroke="#7b8b9a" stroke-dasharray="5 4"/>',
               '<text x="515" y="753" font-size="14">Ideal calibration</text>',
               '</g></svg>', ""]
    return "\n".join(output)


def write_report(runs, fitted):
    summaries = {(dataset, model): {name: twin_summary(paired_list(by_group(runs, dataset, model), "test", name))
                                    for name in (*METRICS, "signed_gap")}
                 for dataset, model in GROUPS}
    lines = ["# Clean Baseline V1　原始置信度 Logistic 校准", "",
             "[独立指标与来源审计](INDEPENDENT_AUDIT.md)", "",
             "IEMOCAP D 与 MELD MinMax B 各使用五个原 Validation-selected Seed。20 个独立校准器均拟合成功。"
             "E0 使用 Top-1 Softmax 置信度，E1 仅以该置信度拟合预测正确概率。"
             "模型、分类预测和 Test 评价样本在两种状态间保持一致。参数由完整 Clean Validation 拟合并封存后，"
             "再应用于签名 Test 预测。 [冻结参数](../../confidence_calibration/clean_e1/E1_PARAMETERS.json)", "",
             "| 数据集 | 原模型组 | Validation 计分话语 | 分组 OOF 折数 / Seed | Test 计分话语 |",
             "| --- | --- | ---: | ---: | ---: |",
             "| IEMOCAP | D 全重建 | 646 | 12 | 1,622 |",
             "| MELD | MinMax B | 1,109 | 114 | 2,610 |", "",
             "## Test 校准结果", "",
             "下表每格为五 Seed 均值 ± 样本标准差。百分数指标的 Δ 使用百分点。Binary Brier 和 Binary NLL 在正确性二分类上计算，保留原量纲。ECE、MCE、RMSCE 共用 15 个等宽置信度区间。AUROC 和 AUPRC 衡量正确性排序。", "",
             "| 数据集 | 模型 | 指标 | E0 | E1 | E1−E0 |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for group, summary in summaries.items():
        dataset, model = group
        for name, title in METRICS.items():
            fields = summary[name]
            a, b, change = (mean_sd(fields[f"{key}_mean"], fields[f"{key}_sample_sd"], name, key == "e1_minus_e0")
                            for key in ("e0", "e1", "e1_minus_e0"))
            lines.append(f"| {dataset} | {MODELS[model]} | {title} | {a} | {b} | {change} |")
    lines += ["", "### 原始置信度与实际正确率", "",
              "以平均置信度减去观测正确率作为总体有符号差。正值表示总体过置信，负值表示总体欠置信，"
              "这个差可以抵消不同区间的偏差。原始置信度的正确性排序用 AUROC 衡量，概率偏差用 15-bin 校准误差衡量。", "",
              "| 数据集 | 模型 | E0 AUROC | E0 总体差（百分点） | E1 总体差（百分点） | E0 总体方向 | E0 过置信 Seed |",
              "| --- | --- | ---: | ---: | ---: | --- | ---: |"]
    for group, summary in summaries.items():
        gap = summary["signed_gap"]
        counts = sum(a > RANK_TOLERANCE for a, _ in paired_list(by_group(runs, *group), "test", "signed_gap"))
        direction = "总体过置信" if gap["e0_mean"] > RANK_TOLERANCE else "总体欠置信"
        if abs(gap["e0_mean"]) <= RANK_TOLERANCE:
            direction = "总体接近一致"
        lines.append(f"| {group[0]} | {MODELS[group[1]]} | {fmt(summary['auroc']['e0_mean'])} | "
                     f"{mean_sd(gap['e0_mean'], gap['e0_sample_sd'], 'signed_gap', True)} | "
                     f"{mean_sd(gap['e1_mean'], gap['e1_sample_sd'], 'signed_gap', True)} | {direction} | {counts}/5 |")
    auc_values = [s["auroc"]["e0_mean"] for s in summaries.values()]
    require(all(value is not None for value in auc_values), "Missing Test correctness ranking")
    rank_conclusion = ("四组的原始 AUROC 均高于 50%，原始置信度在这个 Test 上提供了正确性排序信号。"
                       if min(auc_values) > 50 else
                       "各组 AUROC 显示原始置信度的正确性排序能力并不一致。")
    lines += ["", rank_conclusion, "", "### 跨数据集和模型的改善", "",
              "以下按五 Seed 平均 Δ ECE 和校准后的绝对 ECE 比较模型。两项度量分别回答改善幅度和最终误差。", ""]
    for dataset in DATASETS:
        changes = {model: summaries[dataset, model]["ece"]["e1_minus_e0_mean"] for model in MODELS}
        remaining = {model: summaries[dataset, model]["ece"]["e1_mean"] for model in MODELS}
        directions = "，".join(f"{MODELS[model]} Δ ECE {fmt(changes[model], signed=True)}、E1 ECE {fmt(remaining[model])}%" for model in MODELS)
        change_model, final_model = min(changes, key=changes.get), min(remaining, key=remaining.get)
        change_tied = abs(changes['m3net'] - changes['cmerc']) <= RANK_TOLERANCE
        remaining_tied = abs(remaining['m3net'] - remaining['cmerc']) <= RANK_TOLERANCE
        change_fact = "两种模型的 Δ ECE 相同。" if change_tied else f"{MODELS[change_model]} 的 ECE 降幅更大。"
        final_fact = "两种模型的 E1 ECE 相同。" if remaining_tied else f"{MODELS[final_model]} 的最终 ECE 更低。"
        lines.append(f"- {dataset} 上，{directions}。{change_fact}{final_fact}")
    study_delta = {dataset: mean(summaries[dataset, model]["ece"]["e1_minus_e0_mean"] for model in MODELS)
                   for dataset in DATASETS}
    differences = {dataset: mean(summaries[dataset, model]["binary_nll"]["e1_minus_e0_mean"] for model in MODELS)
                   for dataset in DATASETS}
    lines += ["", f"对两种模型等权，IEMOCAP 的平均 Δ ECE 为 {fmt(study_delta['IEMOCAP'], signed=True)} 个百分点，"
              f"MELD 为 {fmt(study_delta['MELD'], signed=True)} 个百分点。Δ Binary NLL 分别为 "
              f"{fmt(differences['IEMOCAP'], 4, True)} 和 {fmt(differences['MELD'], 4, True)}。",
              "", "### Seed 稳定性", "",
              "下表每格是该指标降低的 Seed 数。恰好相同或升高的每个 Seed 可在逐 Seed 表中核对。"
              "这些是固定五 Seed 的描述性结果。", "",
              "| 数据集 | 模型 | ECE | MCE | RMSCE | Binary Brier | Binary NLL |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for group, summary in summaries.items():
        lines.append(f"| {group[0]} | {MODELS[group[1]]} | " + " | ".join(f"{summary[m]['n_lower']}/5" for m in ERRORS) + " |")
    unchanged = all(s[m]["n_tied"] == 5 for s in summaries.values() for m in ("auroc", "auprc"))
    lines += ["", ("20 组 E0/E1 的 AUROC 与 AUPRC 在数值精度内相同。"
                   if unchanged else "排序变化保留在逐 Seed 表中，单独核对斜率符号和概率并列。"),
              "", "## 冻结分类性能", "",
              "同一批 Top-1 类别用于 E0 与 E1。下表分类分数在两种状态间完全相同。", "",
              "| 数据集 | 模型 | Accuracy | Weighted-F1 | Macro-F1 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for group in GROUPS:
        cohort = by_group(runs, *group)
        measures = [mean_sd(*stats([r["test"]["classification"][name] for r in cohort]), name) for name in CLASS]
        lines.append(f"| {group[0]} | {MODELS[group[1]]} | " + " | ".join(measures) + " |")
    lines += ["", "## Logistic 系数与 Validation OOF", "",
              "每个 Dataset × Model × Seed 独立拟合。L2 Logistic 的正则强度、优化器和停止条件保持固定。"
              "拦截非有限参数，并检查每个 Seed 的收敛状态。", "",
              "| 数据集 | 模型 | 截距 a 均值 ± SD [范围] | 斜率 b 均值 ± SD [范围] | 求解迭代范围 |",
              "| --- | --- | --- | --- | ---: |"]
    def parameter_range(cohort, name):
        sample = [x[name] for x in cohort]
        return f"{fmt(mean(sample), 3)} ± {fmt(stdev(sample), 3)} [{fmt(min(sample), 3)}, {fmt(max(sample), 3)}]"
    for dataset, model in GROUPS:
        cohort = [fitted[f"{dataset}/{model}/{seed}"] for seed in SEEDS]
        iterations = [v["n_iter"] for v in cohort]
        lines.append(f"| {dataset} | {MODELS[model]} | {parameter_range(cohort, 'a')} | "
                     f"{parameter_range(cohort, 'b')} | {min(iterations)}–{max(iterations)} |")
    slopes = [k for k, cfg in fitted.items() if cfg["b"] <= 0]
    statement = ("20 个 b 都为正，因此拟合的数学映射严格单调递增。"
                 if not slopes else f"{len(slopes)} 组 b 非正，逐 Seed 系数在冻结 JSON 中列出。")
    lines += ["", statement, "", "Validation 按 Dialogue ID 留一对话生成 OOF 置信度。OOF 只用于泛化诊断。"
              "凡拟合失败的折都从 E0/E1 配对的 OOF 分母中同时排除。", "",
              "| 数据集 | 模型 | 成功折 / 总折（五 Seed） | 覆盖话语 / Seed | OOF ECE E0 | OOF ECE E1 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for group in GROUPS:
        cohort = by_group(runs, *group)
        fold_ok = sum(fold_count(row["oof"]["successful_folds"]) for row in cohort)
        total = sum(row["oof"]["total_folds"] for row in cohort)
        covered = [r["oof"]["covered_rows"] for r in cohort]
        summary = twin_summary(paired_list(cohort, "oof", "ece"))
        count = str(covered[0]) if len(set(covered)) == 1 else f"{min(covered)}–{max(covered)}"
        lines.append(f"| {group[0]} | {MODELS[group[1]]} | {fold_ok}/{total} | {count} | "
                     f"{mean_sd(summary['e0_mean'], summary['e0_sample_sd'], 'ece')} | "
                     f"{mean_sd(summary['e1_mean'], summary['e1_sample_sd'], 'ece')} |")
    lines += ["", "## 可靠性图与后续使用", "",
              "图中先按固定 15 bins 分组，再按每个 bin 的样本数合成五个 Seed 的置信度和正确率。"
              "图用于描述固定 Test 上的总体形状。上表数值仍先按 Seed 计算，再做等权汇总。", "",
              "[Test 可靠性图](RELIABILITY_DIAGRAM.svg) · [IEMOCAP 逐 Seed](IEMOCAP_TEST_E0_E1.md) · "
              "[MELD 逐 Seed](MELD_TEST_E0_E1.md) · [逐 Seed CSV](PER_SEED_TEST_METRICS.csv) · "
              "[汇总 CSV](SUMMARY_METRICS.csv) · [Validation OOF CSV](VALIDATION_OOF_DIAGNOSTICS.csv)", "",
              "后续人为干扰输入应使用同一 Dataset、Model、Seed 和 Checkpoint SHA 对应的冻结 E1 参数进行对照。"
              "MELD 视觉干扰仍须先通过原有配对推理验收。 [配对推理验收](../paired_inference_acceptance/FINAL_ACCEPTANCE.md)", ""]
    return "\n".join(lines)


def render(results, parameters, output):
    runs, fitted = validate(results, parameters)
    publication = {
        "IEMOCAP_TEST_E0_E1.md": detail_table("IEMOCAP", runs),
        "MELD_TEST_E0_E1.md": detail_table("MELD", runs),
        "PER_SEED_TEST_METRICS.csv": test_seed_csv(runs, fitted),
        "SUMMARY_METRICS.csv": summary_csv(runs),
        "VALIDATION_OOF_DIAGNOSTICS.csv": oof_seed_csv(runs),
        "RELIABILITY_DIAGRAM.svg": reliability_svg(runs),
        "FINAL_REPORT.md": write_report(runs, fitted),
    }
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in publication),
            "A report already exists. Use a separate output directory for replay.")
    for name, content in publication.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    return tuple(sorted(publication))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=WORK / "local/results.json")
    parser.add_argument("--parameters", type=Path, default=WORK / "E1_PARAMETERS.json")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = render(read_json(args.results), read_json(args.parameters), args.output)
    print(f"Rendered {len(output)} reports from the twenty aggregate Clean-E1 records")


if __name__ == "__main__":
    main()
