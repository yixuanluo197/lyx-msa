"""Publish aligned aggregate evidence for Clean CMERC behavioral calibration."""

from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from numbers import Real
from pathlib import Path
from statistics import mean, stdev

import matplotlib
import numpy as np

from cmerc_behavior_indicator_screening.cv import reliability_bins
from cmerc_behavior_indicator_screening.protocol import SEEDS

MODEL = "CMERC"
SOURCE = "https://proceedings.mlr.press/v306/jawad26a.html"
MANUSCRIPT = "https://arxiv.org/html/2606.05799v1"
TAGS = {"PRIMARY_MODEL": MODEL, "target": "clean_top1_correct", "split": "validation",
        "corrupted_label_preservation": "PENDING_HUMAN_REVIEW"}
KEYS = ("dataset", "cohort", "severity")
METRICS = ("brier", "nll", "ece", "auroc", "auprc", "up_rate", "down_rate", "unchanged_rate",
           "over_gap", "under_gap", "e0_over_bin_abs_error", "e0_under_bin_abs_error",
           "mean_confidence", "clean_accuracy")
CALIDIST_DIAGNOSTICS = ("negative_delta_count", "zero_or_near_zero_delta_count",
                       "lambda_below_zero_before_clip", "lambda_above_ten_before_clip")
REFERENCES = ("e0", "e1_existing_oof", "logit_bias")
LABELS = {
    "e0": "E0 raw",
    "e1_existing_oof": "E1 existing OOF",
    "logit_bias": "Logit Bias",
    "calidist_signed": "CaliDist-form signed δ",
    "calidist_absolute": "CaliDist absolute δ",
    "calidist_absolute_grid": "CaliDist absolute δ grid",
    "bidirectional_equal": "E2 equal weights",
    "bidirectional_shared": "E2 learned weights",
    "bidirectional_independent": "E2 modality-specific coefficients",
    "bidirectional_joint": "E2 joint only",
    "bidirectional_fusion": "E2 single + joint",
    "bidirectional_mu_delta": "E2 μ + δ",
    "bidirectional_mu_only": "E2 μ only",
    "bidirectional_delta_only": "E2 δ only",
    "bidirectional_mu_delta_js": "E2 μ + δ + JS",
    "bidirectional_mu_delta_d": "E2 μ + δ + D",
}


def grouped(rows, fields):
    values = defaultdict(list)
    for row in rows:
        values[tuple(row[key] for key in fields)].append(row)
    return values


def moments(values):
    known = [float(value) for value in values if value is not None]
    return {
        "mean": mean(known) if known else None,
        "sd": stdev(known) if len(known) > 1 else None,
    }


def paired_changes(rows, reference, fields):
    matched = {int(row["seed"]): row for row in reference}
    if set(matched) != {int(row["seed"]) for row in rows}:
        raise ValueError("Paired comparison requires identical seeds")
    changes = {}
    for row in rows:
        baseline = matched[int(row["seed"])]
        if any(row[key] != baseline[key] for key in ("n_utterances", "n_dialogues")):
            raise ValueError("Calibration candidates do not share the same cohort counts")
        for field in fields:
            a, b = row.get(field), baseline.get(field)
            if a is not None and b is not None:
                changes.setdefault(field, []).append(float(a) - float(b))
    return changes


def summarize(metrics):
    by_scope = grouped(metrics, KEYS)
    results = []
    for scope, scope_rows in sorted(by_scope.items()):
        by_method = {key[0]: rows for key, rows in grouped(scope_rows, ("method",)).items()}
        if "e0" not in by_method:
            raise ValueError("Each reported cohort must include raw Clean confidence")
        for method, rows in sorted(by_method.items()):
            if len(rows) != len(SEEDS) or {int(row["seed"]) for row in rows} != set(SEEDS):
                raise ValueError(f"Missing or duplicated seed in {scope}/{method}")
            result = {
                **TAGS, **dict(zip(KEYS, scope)), "method": method, "seed_count": len(rows),
                "n_utterances_min": min(row["n_utterances"] for row in rows),
                "n_utterances_max": max(row["n_utterances"] for row in rows),
                "n_dialogues_min": min(row["n_dialogues"] for row in rows),
                "n_dialogues_max": max(row["n_dialogues"] for row in rows),
            }
            for field in METRICS:
                result.update({f"{field}_{name}": value for name, value in moments(
                    [row.get(field) for row in rows]
                ).items()})
            for field in CALIDIST_DIAGNOSTICS:
                if any(field in row for row in rows):
                    result.update({f"{field}_{name}": value for name, value in moments(
                        [row.get(field) for row in rows]
                    ).items()})
            for reference in REFERENCES:
                if reference not in by_method:
                    continue
                changes = paired_changes(rows, by_method[reference], METRICS)
                for field, values in changes.items():
                    result.update({f"{field}_delta_vs_{reference}_{name}": value
                                   for name, value in moments(values).items()})
                    if field in ("brier", "nll"):
                        result[f"{field}_better_seeds_vs_{reference}"] = sum(v < -1e-12 for v in values)
            results.append(result)
    return results


def summarize_weights(records):
    keys = (*KEYS, "method", "modality")
    detailed_methods = {"bidirectional_equal", "bidirectional_shared", "bidirectional_independent",
                        "bidirectional_fusion"}
    results = [
        {**TAGS, **row, "record_type": "fold"} for row in records
        if row["severity"] == "primary" and row["cohort"] in ("common", "joint")
        and row["method"] in detailed_methods
    ]
    for source, folds in sorted(grouped(records, keys).items()):
        seed_values = []
        within_sds = []
        for (seed,), items in sorted(grouped(folds, ("seed",)).items()):
            if len({r["fold"] for r in items}) != len(items):
                raise ValueError("Duplicate learned-weight fold")
            values = [row["weight"] for row in items]
            stats = moments(values)
            seed_values.append(stats["mean"])
            if stats["sd"] is not None:
                within_sds.append(stats["sd"])
            results.append({**TAGS, **dict(zip(keys, source)), "seed": seed, "record_type": "seed_folds",
                            "n_folds": len(items), "weight_mean": stats["mean"], "weight_sd_within_seed": stats["sd"]})
        stats = moments(seed_values)
        results.append({**TAGS, **dict(zip(keys, source)), "record_type": "five_seed_summary",
                        "n_folds": len(folds), "seed_count": len(seed_values),
                        "weight_mean": stats["mean"], "weight_sd_seed_means": stats["sd"],
                        "mean_weight_sd_within_seed": mean(within_sds) if within_sds else None,
                        "weight_min": min(r["weight"] for r in folds),
                        "weight_max": max(r["weight"] for r in folds)})
    return results


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as writer:
        out = csv.DictWriter(writer, fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def dump_json(path, content, *, compact=False):
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, **options) + "\n", encoding="utf-8")


def plot_reliability(path, curves):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = [
        ("e0", "E0 raw", "#6d6d6d", "o"),
        ("e1_existing_oof", "E1 existing OOF", "#8a6e4b", "v"),
        ("logit_bias", "Logit Bias", "#404040", "x"),
        ("calidist_absolute", "CaliDist absolute δ", "#6679ad", "s"),
        ("calidist_absolute_grid", "CaliDist absolute δ", "#6679ad", "s"),
        ("bidirectional_shared", "E2 learned weights", "#008477", "D"),
        ("bidirectional_fusion", "E2 single + joint", "#154c79", "^"),
    ]
    with plt.rc_context({
        "svg.hashsalt": "cm-reliability-validation", "svg.fonttype": "none", "font.size": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
        legend = {}
        for axis, (dataset, cohort) in zip(
            axes.flat, ((d, c) for d in ("IEMOCAP", "MELD") for c in ("common", "joint")), strict=True
        ):
            seeds = curves.get((dataset, cohort), [])
            if not seeds:
                raise ValueError(f"Missing reliability chart values for {dataset}/{cohort}")
            n = {len(labels) for labels, _ in seeds}
            if len(n) != 1 or len(seeds) != len(SEEDS):
                raise ValueError("Reliability pools seeds on identical cohort sizes")
            y = np.concatenate([labels for labels, _ in seeds])
            axis.plot([0, 1], [0, 1], color="#a0a0a0", linestyle=":", linewidth=0.8)
            for method, label, color, marker in styles:
                if not all(method in predictions for _, predictions in seeds):
                    continue
                if method == "calidist_absolute_grid" and all("calidist_absolute" in p for _, p in seeds):
                    continue
                p = np.concatenate([predictions[method] for _, predictions in seeds])
                occupied = [b for b in reliability_bins(y, p, np.ones_like(y)) if b["weight"]]
                handle, = axis.plot([b["mean_probability"] for b in occupied],
                                    [b["fraction_correct"] for b in occupied],
                                    color=color, marker=marker, markersize=3, linewidth=1, label=label)
                legend[label] = handle
            name = "T/A/V common" if cohort == "common" else "joint"
            axis.set_title(f"{dataset} · {name} · {n.pop()} utterances per seed", fontsize=8)
            axis.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
            axis.set_xticks([0, .25, .5, .75, 1], labels=["0", ".25", ".50", ".75", "1"])
            axis.set_yticks([0, .25, .5, .75, 1], labels=["0", ".25", ".50", ".75", "1"])
            axis.grid(alpha=0.17, linewidth=0.5)
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.20, top=0.87, wspace=0.21, hspace=0.24)
        fig.suptitle("PRIMARY_MODEL=CMERC · Clean correctness · Validation", fontsize=11, y=0.98)
        fig.supxlabel("Calibrated probability", y=0.14, fontsize=9)
        fig.supylabel("Observed fraction correct", x=0.02, fontsize=9)
        fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(.5, .012))
        stream = io.StringIO()
        fig.savefig(stream, format="svg", metadata={"Date": None})
        path.write_text("\n".join(line.rstrip() for line in stream.getvalue().splitlines()) + "\n", encoding="utf-8")
        plt.close(fig)


def show(value, *, signed=False):
    if not isinstance(value, Real):
        return "—"
    return f"{float(value):+.5f}" if signed else f"{float(value):.5f}"


def spread(row, field):
    return f"{show(row.get(field + '_mean'))} ± {show(row.get(field + '_sd'))}"


def comparison_table(summary):
    lines = [
        "| 数据集 | 队列 | 方法 | Brier | NLL | ECE | AUROC | AUPRC | 上调比例 | 下调比例 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        method = row["method"]
        if row["severity"] != "primary" or row["cohort"] not in ("common", "joint") or method.endswith("_only"):
            continue
        cells = [row["dataset"], row["cohort"], LABELS.get(method, method)]
        cells += [spread(row, field) for field in ("brier", "nll", "ece", "auroc", "auprc", "up_rate", "down_rate")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ablation_table(metrics):
    comparisons = [
        ("bidirectional_mu_delta", "logit_bias"),
        ("bidirectional_mu_only", "logit_bias"),
        ("bidirectional_delta_only", "logit_bias"),
        ("bidirectional_mu_delta_js", "bidirectional_mu_delta"),
        ("bidirectional_mu_delta_d", "bidirectional_mu_delta"),
        ("bidirectional_shared", "bidirectional_equal"),
        ("bidirectional_independent", "bidirectional_shared"),
        ("bidirectional_fusion", "bidirectional_joint"),
        ("bidirectional_fusion", "bidirectional_shared"),
    ]
    lines = [
        "| 数据集 | 队列 | 候选 − 对照 | Δ Brier | Δ NLL | 两项各自下降的 Seed 数 |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for (dataset, cohort, severity), block in sorted(grouped(metrics, KEYS).items()):
        if severity != "primary" or cohort not in ("common", "joint"):
            continue
        by_method = {key[0]: batch for key, batch in grouped(block, ("method",)).items()}
        full = "bidirectional_fusion" if cohort == "joint" else "bidirectional_shared"
        for method, origin in [*comparisons, (full, "bidirectional_mu_delta")]:
            if method not in by_method or origin not in by_method:
                continue
            delta = paired_changes(by_method[method], by_method[origin], ("brier", "nll"))
            counts = [sum(x < -1e-12 for x in delta[metric]) for metric in ("brier", "nll")]
            lines.append(f"| {dataset} | {cohort} | {LABELS[method]} − {LABELS[origin]} | "
                         f"{show(mean(delta['brier']), signed=True)} | {show(mean(delta['nll']), signed=True)} | "
                         f"{counts[0]}/5、{counts[1]}/5 |")
    return "\n".join(lines)


def stable_vs_bias(row):
    return all((row.get(f"{m}_delta_vs_logit_bias_mean") or 0) < 0 and
               row.get(f"{m}_better_seeds_vs_logit_bias", 0) >= 4 for m in ("brier", "nll"))


def decision_rows(summary):
    for (dataset, cohort, severity), rows in sorted(grouped(summary, KEYS).items()):
        if severity != "primary" or cohort not in ("common", "joint"):
            continue
        methods = [r for r in rows if r["method"] in ("bidirectional_equal", "bidirectional_shared",
                    "bidirectional_joint", "bidirectional_fusion")]
        supported = [r for r in methods if stable_vs_bias(r)]
        pool = supported or methods
        if not pool:
            continue
        row = min(pool, key=lambda r: (r["brier_mean"], r["nll_mean"], r["method"]))
        yield row, bool(supported)


def decision_summary(summary):
    lines = [
        "| 数据集 | 队列 | 审视方案 | 过置信缺口 Δ | 欠置信缺口 Δ | 原过置信箱误差 Δ | 原欠置信箱误差 Δ | 相对 Logit Bias 稳定改善 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row, supported in decision_rows(summary):
        lines.append(f"| {row['dataset']} | {row['cohort']} | {LABELS[row['method']]} | "
                     f"{show(row.get('over_gap_delta_vs_e0_mean'), signed=True)} | "
                     f"{show(row.get('under_gap_delta_vs_e0_mean'), signed=True)} | "
                     f"{show(row.get('e0_over_bin_abs_error_delta_vs_e0_mean'), signed=True)} | "
                     f"{show(row.get('e0_under_bin_abs_error_delta_vs_e0_mean'), signed=True)} | "
                     f"{'有' if supported else '未达到'} |")
    return "\n".join(lines)


def weight_table(weights):
    lines = [
        "| 数据集 | 队列 | 模态 | 平均权重 | 五 Seed 均值的标准差 | Seed 内折间标准差均值 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    rows = [r for r in weights if r["record_type"] == "five_seed_summary" and r["severity"] == "primary" and
            ((r["cohort"], r["method"]) in (("common", "bidirectional_shared"), ("joint", "bidirectional_fusion")))]
    for row in sorted(rows, key=lambda r: (r["dataset"], r["cohort"], -r["weight_mean"])):
        lines.append(f"| {row['dataset']} | {row['cohort']} | {row['modality']} | {show(row['weight_mean'])} | "
                     f"{show(row['weight_sd_seed_means'])} | {show(row['mean_weight_sd_within_seed'])} |")
    return "\n".join(lines)


def primary_findings(summary, metrics):
    lines = []
    standard = [r for r in summary if r["severity"] == "primary" and r["cohort"] in ("common", "joint")]
    for (dataset, cohort, _), rows in sorted(grouped(standard, KEYS).items()):
        raw = next(r for r in rows if r["method"] == "e0")
        bias = next(r for r in rows if r["method"] == "logit_bias")
        e1 = next(r for r in rows if r["method"] == "e1_existing_oof")
        behavior = [r for r in rows if r["method"].startswith("bidirectional_")]
        stable = [r for r in behavior if stable_vs_bias(r)]
        best = min(behavior, key=lambda r: (r["brier_mean"], r["nll_mean"]))
        lines.append(
            f"- **{dataset} {cohort}**（每 Seed {raw['n_utterances_min']} 条话语）的 "
            f"E0 过置信和欠置信缺口分别为 {show(raw['over_gap_mean'])}、{show(raw['under_gap_mean'])}。"
            f"E1 Brier/NLL 为 {show(e1['brier_mean'])}/{show(e1['nll_mean'])}，"
            f"Logit Bias 为 {show(bias['brier_mean'])}/{show(bias['nll_mean'])}。"
            f"行为方案中平均 Brier 最低的是 {LABELS[best['method']]}，"
            f"其 Brier/NLL 为 {show(best['brier_mean'])}/{show(best['nll_mean'])}。"
            + ("达到相对 Logit Bias 稳定标准的方案有 " + "、".join(LABELS[r["method"]] for r in stable) + "。"
               if stable else "这一队列的行为方案均未达到相对 Logit Bias 的稳定改善标准。")
        )
    exceptions = [
        r for r in summary if r["cohort"] in ("text", "audio", "visual")
        and r["method"].startswith("bidirectional_") and stable_vs_bias(r)
    ]
    if exceptions:
        lines.append("- **完整单模态队列的探索性例外**。"
                     + "。".join(f"{r['dataset']} {r['severity']} {r['cohort']} 的 {LABELS[r['method']]}，"
                                 f"Δ Brier {show(r['brier_delta_vs_logit_bias_mean'], signed=True)}，"
                                 f"Δ NLL {show(r['nll_delta_vs_logit_bias_mean'], signed=True)}"
                                 for r in exceptions) + "。")
    common_or_joint = [row for row, _ in decision_rows(summary)]
    both = sum(all((row.get(f"e0_{term}_bin_abs_error_delta_vs_e0_mean") or 0) < 0
                   for term in ("over", "under")) for row in common_or_joint)
    lines.append(f"- **双向调整**。主队列代表方案有 {both}/{len(common_or_joint)} 个同时降低"
                 "原过置信箱和原欠置信箱的误差。上调和下调比例分别见校准对照。")
    for (dataset, cohort, severity), rows in sorted(grouped(metrics, KEYS).items()):
        if severity != "primary" or cohort not in ("common", "joint"):
            continue
        methods = {key[0]: records for key, records in grouped(rows, ("method",)).items()}
        if not {"bidirectional_equal", "bidirectional_shared"} <= methods.keys():
            continue
        paired = paired_changes(methods["bidirectional_shared"], methods["bidirectional_equal"], ("brier", "nll"))
        brier, nll = (sum(v < -1e-12 for v in paired[metric]) for metric in ("brier", "nll"))
        lines.append(f"- **{dataset} {cohort} 的学习权重相对等权**。"
                     f"Brier 和 NLL 分别在 {brier}/5 和 {nll}/5 Seed 改善。")
    return "\n".join(lines)


def write_reports(output, summary, metrics, weights):
    header = "`PRIMARY_MODEL=CMERC` · `Validation` · `PENDING_HUMAN_REVIEW`"
    calidist = []
    for scope, rows in sorted(grouped(summary, KEYS).items()):
        dataset, cohort, severity = scope
        by_method = {row["method"]: row for row in rows}
        if severity != "primary" or cohort not in ("common", "joint"):
            continue
        signed = by_method.get("calidist_signed")
        absolute = by_method.get("calidist_absolute") or by_method.get("calidist_absolute_grid")
        if signed is None or absolute is None:
            continue
        calidist.append(
            f"- {dataset} {cohort} 的绝对值版相对有符号版，Δ Brier "
            f"{show(absolute['brier_mean'] - signed['brier_mean'], signed=True)}，Δ NLL "
            f"{show(absolute['nll_mean'] - signed['nll_mean'], signed=True)}。"
            f"相对 E0 的 Brier/NLL 改善 Seed 数，绝对值版为 "
            f"{absolute['brier_better_seeds_vs_e0']}/5、{absolute['nll_better_seeds_vs_e0']}/5，"
            f"有符号版为 {signed['brier_better_seeds_vs_e0']}/5、{signed['nll_better_seeds_vs_e0']}/5。"
        )
    sections = [
        "# CMERC 干扰行为与 Clean 置信度校准", header,
        "监督目标是 Clean Top-1 是否等于数据集原标签，调整对象为同一条话语的 Clean 最大 Softmax 置信度。"
        "被扰动输入用于刻画行为，标签保持性仍待人工审核。E1 独立对照，沿用拟合时排除留出 Dialogue "
        "的已知标签 Clean Validation OOF 分数，并按同一评估键取子集。行为模型按队列训练，"
        "因此拟合样本量可能与 E1 不同。保留冻结的 CMERC 预测和五个 Seed。",
        "## 评估口径",
        "外层每次留出一个 Dialogue，内层按 Dialogue 选择正则化和执行训练折内标准化。五 Seed "
        "共用 Dialogue 归属。固定条件先对真实扰动版本求均值，再在模态内合并条件级指标。"
        "K=1 单独统计。主条件和辅助强度分别汇报，缺失模态从相应联合队列排除。",
        "`text`、`audio`、`visual` 为各自完整有效队列。`common` 为三模态均具备行为指标的交集。"
        "`joint` 使用可比较单模态和联合行为的共同话语。所有成对指标比较保持原评估队列，"
        "表中标准差为五 Seed 样本标准差。",
        "## 行为与校准公式",
        "令 $c_j=\\max p_j$，$y_0$ 为 Clean Top-1。固定条件内用实际 K 个版本计算 "
        "$\\mu=\\operatorname{mean}_j[\\mathbf{1}(\\arg\\max p_j\\neq y_0)c_j]$，"
        "$\\delta=C_0-\\operatorname{mean}_j c_j$，"
        "$JS=\\operatorname{mean}_j JS(p_0,p_j)$，"
        "$D=p_0[y_0]-\\operatorname{mean}_j p_j[y_0]$。"
        "双向方案以训练折标准化后的行为为输入，用 $C_{E2}=\\sigma(\\operatorname{logit}(C_0)+b+"
        "\\sum_m\\alpha_m w^\\top z_m)$ 得到 Clean 正确概率。联合行为作为独立通道参与融合。",
        "## CaliDist 复现",
        "已发表的 CaliDist 正文公式 2 使用绝对值 δ，附录 I.1 使用训练集的 MinMax 拟合界限，"
        "对留出输入应用后截到 [0,10]，并用 100 × 100 个 α、β 候选优化 Brier。本实验以有符号 δ "
        "作为指定的 LYX 主变体，绝对值 δ 作为论文公式对照，ε 固定为 1e−10。"
        "每个 Dialogue 的 α、β 与 MinMax 仅从对应外层训练数据获得。"
        "两版乘法形式的输出均小于等于 Clean 原始置信度。"
        f" [正式论文]({SOURCE}) · [公式 2 与附录 I.1]({MANUSCRIPT})",
        "\n".join(calidist),
        "## 主要发现",
        primary_findings(summary, metrics),
        "## 主条件上的配对评价",
        comparison_table(summary),
        "其他单模态队列、辅助强度和逐 Seed 结果见下方表格。Reliability Diagram 使用 15 个等宽桶，"
        "将每个 Seed 的同队列分数合并，仅作可视化。数值指标先按 Seed 计算再汇总。",
        "[校准对照](CALIBRATION_COMPARISON.csv) · [逐 Seed 指标](PER_SEED_METRICS.csv) · "
        "[CaliDist 复现](CALIDIST_REPRODUCTION.csv) · [行为指标](BEHAVIOR_INDICATOR_SUMMARY.csv) · "
        "[Reliability Diagram](RELIABILITY_DIAGRAM.svg) · [来源 SHA-256](DATA_SOURCE_MANIFEST.json)",
    ]
    decisions = [
        "# E2 双向行为校准设计决策", header,
        "Brier 和 NLL 越低越好。以下对比均为同队列的外层 OOF、同 Seed 差值。"
        "描述性稳定标准要求两项损失的平均值均下降，且各自在至少 4/5 Seed 下降。"
        "五个 Seed 共享 Dialogue，改善数用于描述复现程度。",
        "## μ、δ、JS 和 D 的增量",
        ablation_table(metrics),
        "μ、δ 的成对证据来自相对 Logit Bias 的消融，JS 和 D 的增量来自相对 μ+δ 的消融。"
        "等权、学习权重、模态独立系数和单模态加联合融合的差值使用相同覆盖，"
        "可直接对照其校准收益。单个条件的行为分布见 [行为指标汇总](BEHAVIOR_INDICATOR_SUMMARY.csv)。",
        "## 上调、下调与实际校准缺口",
        "每个队列优先展示达到描述性稳定标准的主要双向方案，其次展示平均 Brier 最低的主要双向方案。"
        "过置信与欠置信缺口为各置信度箱中平均概率和准确率差值正、负部分各自的样本加权和。"
        "四列均以 E0 为参照。原分箱误差列固定 E0 的分箱和过置信或欠置信归类，避免调整后的重新分箱影响判断。"
        "两类原分箱误差均下降时，支持两个方向同步改善。",
        decision_summary(summary),
        "## 模态权重和参数",
        weight_table(weights),
        "IEMOCAP 的 L2 候选为 0.03、0.10、0.30，等权收缩系数为 0.20。MELD 的候选为"
        " 0.003、0.01、0.03，收缩系数为 0.01。两库的训练似然项均为平均 Bernoulli NLL。"
        "等权方案的模态权重按定义固定，性能稳定性应看上表学习 − 等权的逐 Seed 配对结果。"
        "学习方案的折间标准差反映模态权重对训练 Dialogue 的敏感性。权重表示给定标准化及指标"
        "系数后的聚合比例，指标系数的符号会改变各模态行为对概率的调整方向。"
        "跨库共享一组参数的可行性仍待验证。"
        "参数档案保留主条件的队列级外层折模型和辅助条件的共同队列模型。"
        "固定条件 CaliDist 与辅助单模态参数可按相同来源清单及配置复算。"
        "权重逐折行仅保留主条件共同队列和联合队列的等权、共享、独立系数和融合模型。"
        "全部已拟合模态仍有 Seed 内和五 Seed 汇总。",
        "[全部折权重](MODALITY_WEIGHTS.csv) · [折参数](E2_PARAMETERS.json) · [完整比较](CALIBRATION_COMPARISON.csv)",
    ]
    for name, content in (("FINAL_REPORT.md", sections), ("E2_DESIGN_DECISION.md", decisions)):
        (output / name).write_text("\n\n".join(content) + "\n", encoding="utf-8")


def pack_parameters(records):
    """Keep exact floats while sharing fold digests, model descriptions and scalers."""
    table_fields = {
        "folds": ("dataset", "cohort", "severity", "fold", "held_dialogue_sha256",
                  "training_dialogues_sha256", "inner_held_dialogues_sha256"),
        "variants": ("seed", "method", "kind", "modalities", "indicators"),
        "transforms": ("feature_mean", "feature_scale"),
    }
    tables = {table: [] for table in table_fields}
    indexes = {table: {} for table in table_fields}
    behavior_fields = ("fold_index", "variant_index", "transform_index", "intercept", "modality_weights",
                       "indicator_coefficients", "l2_penalty", "equal_weight_shrink")
    calidist_fields = ("fold_index", "variant_index", "alpha", "beta", "lambda_min", "lambda_max",
                       "constant_training_range", "epsilon", "absolute_delta", "clip_inference")
    behavior, calidist = [], []
    omitted = 0
    omitted_auxiliary = 0

    def reference(table, record):
        row = [record.get(field) for field in table_fields[table]]
        key = json.dumps(row, separators=(",", ":"), allow_nan=False)
        index = indexes[table]
        if key not in index:
            index[key] = len(tables[table])
            tables[table].append(row)
        return index[key]

    for record in records:
        is_calidist = record["method"].startswith("calidist_")
        if is_calidist and record["cohort"].startswith("condition:"):
            omitted += 1
            continue
        if record["severity"] == "auxiliary" and record["cohort"] in ("text", "audio", "visual"):
            omitted_auxiliary += 1
            continue
        coordinates = [reference("folds", record), reference("variants", record)]
        if is_calidist:
            calidist.append(coordinates + [record[field] for field in calidist_fields[2:]])
        else:
            coordinates.append(reference("transforms", record))
            behavior.append(coordinates + [record[field] for field in behavior_fields[3:]])
    return {**TAGS, "fit_role": "outer_training_folds_only",
            "index_origin": 0, "omitted_fixed_condition_calidist_fits": omitted,
            "omitted_auxiliary_single_modality_fits": omitted_auxiliary,
            "schema": {**table_fields, "behavior": behavior_fields, "calidist": calidist_fields},
            **tables, "behavior": behavior, "calidist": calidist}


def publish(output, metrics, parameter_records, weight_records, behavior_rows, curves, provenance):
    """Write only aggregate results and fold calibration parameters."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Report output directory is not empty")
    summary = summarize(metrics)
    weights = summarize_weights(weight_records)
    write_csv(output / "CALIDIST_REPRODUCTION.csv", [
        row for row in summary if row["method"].startswith("calidist_")
    ])
    write_csv(output / "BEHAVIOR_INDICATOR_SUMMARY.csv", [{**TAGS, **row} for row in behavior_rows])
    write_csv(output / "MODALITY_WEIGHTS.csv", weights)
    write_csv(output / "CALIBRATION_COMPARISON.csv", summary)
    write_csv(output / "PER_SEED_METRICS.csv", [{**TAGS, **row} for row in metrics])
    dump_json(output / "E2_PARAMETERS.json", pack_parameters(parameter_records), compact=True)
    plot_reliability(output / "RELIABILITY_DIAGRAM.svg", curves)
    write_reports(output, summary, metrics, weights)
    checksums = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir())}
    dump_json(output / "DATA_SOURCE_MANIFEST.json", {**provenance, **TAGS,
              "matplotlib": matplotlib.__version__, "paper": SOURCE, "method_details": MANUSCRIPT,
              "output_sha256": checksums})
