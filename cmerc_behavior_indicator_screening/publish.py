"""Write only aggregate metrics, fold parameters and public run provenance."""

from collections import defaultdict
import csv
import hashlib
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .cv import reliability_bins, risk_coverage
from .protocol import DATASETS, HUMAN_REVIEW, METRICS, METHODS, MODEL, SEEDS, SUPERVISION

TAGS = {"PRIMARY_MODEL": MODEL, "supervision": SUPERVISION, "human_review": HUMAN_REVIEW}
LABELS = {
    "raw": "Raw Corrupted Confidence",
    "confidence": "Confidence-only",
    "confidence_js": "Confidence + JS",
    "confidence_d": "Confidence + D",
    "confidence_js_d": "Confidence + JS + D",
}
KEYS = ("dataset", "scope", "severity", "condition", "fit")


def group(rows, columns):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[c] for c in columns)].append(row)
    return grouped


def summarize(rows):
    result = []
    for keys, batch in group(rows, (*KEYS, "method")).items():
        if sorted(row["seed"] for row in batch) != list(SEEDS):
            raise ValueError("Aggregate is missing a frozen seed")
        fixed = ("n_dialogues", "n_utterances", "n_utterance_conditions", "n_pairs",
                 "weight_sum", "k_multi_utterance_conditions", "k_max")
        if any(len({row[key] for row in batch}) != 1 for key in fixed):
            raise ValueError("Scoring rosters must be identical across seeds")
        row = {**TAGS, **dict(zip((*KEYS, "method"), keys)), "seed_count": len(batch),
               **{key: batch[0][key] for key in fixed}}
        for name in (*METRICS, *(f"delta_{m}" for m in METRICS), "inherited_correctness_rate", "flip_rate",
                     "mean_js", "mean_d", "mean_entropy_change", "mean_margin_change", "calidist_mu", "calidist_delta"):
            values = [seed[name] for seed in batch if seed[name] is not None]
            row[f"{name}_mean"] = mean(values) if values else None
            row[f"{name}_sd"] = stdev(values) if len(values) > 1 else None
        row["brier_improved_seeds"] = sum(seed["delta_brier"] < 0 for seed in batch)
        row["nll_improved_seeds"] = sum(seed["delta_nll"] < 0 for seed in batch)
        result.append(row)
    return result


def paired_layout(rows):
    result = []
    primary = [r for r in rows if r["severity"] == "primary" and r["condition"] == "ALL"]
    for (dataset, scope, method), batch in group(primary, ("dataset", "scope", "method")).items():
        by_seed = group(batch, ("seed",))
        pairs = defaultdict(list)
        for seed in SEEDS:
            fits = {r["fit"]: r for r in by_seed[seed,]}
            a, b = fits["separate"], fits["pooled_primary"]
            if (a["n_pairs"], a["weight_sum"]) != (b["n_pairs"], b["weight_sum"]):
                raise ValueError("Separate and pooled fit must score the same weighted records")
            for metric in METRICS:
                if a[metric] is not None and b[metric] is not None:
                    pairs[metric].append((a[metric], b[metric]))
        record = {**TAGS, "dataset": dataset, "score_scope": scope, "method": method,
                  "n_pairs_per_seed": a["n_pairs"]}
        for metric, values in pairs.items():
            separate, pooled = zip(*values)
            delta = [x - y for x, y in values]
            record.update({
                f"separate_{metric}_mean": mean(separate),
                f"pooled_{metric}_mean": mean(pooled),
                f"separate_minus_pooled_{metric}_mean": mean(delta),
                f"separate_minus_pooled_{metric}_sd": stdev(delta) if len(delta) > 1 else None,
                f"separate_minus_pooled_{metric}_improved_seeds": sum(x < 0 for x in delta),
            })
        result.append(record)
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def plots(output, curves):
    matplotlib.rcParams.update({"svg.hashsalt": "lyx-cmerc-e2-v1", "svg.fonttype": "none"})
    colors = ("#999999", "#0072B2", "#D55E00", "#009E73", "#AA4499")
    for mode, filename in (("reliability", "RELIABILITY_DIAGRAM.svg"), ("risk", "RISK_COVERAGE.svg")):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        for i, dataset in enumerate(DATASETS):
            for j, scope in enumerate(("single", "joint")):
                ax = axes[i, j]
                ax.set_title(f"{dataset} · {scope}")
                y = np.concatenate([ys for ys, _, _ in curves[dataset, scope]])
                w = np.concatenate([ws / ws.sum() for _, ws, _ in curves[dataset, scope]])
                for method, color in zip(METHODS, colors, strict=True):
                    p = np.concatenate([ps[method] for _, _, ps in curves[dataset, scope]])
                    if mode == "reliability":
                        observed = [b for b in reliability_bins(y, p, w) if b["weight"] > 0]
                        ax.plot([b["mean_probability"] for b in observed],
                                [b["fraction_correct"] for b in observed], "o-", ms=3, lw=1.3,
                                label=LABELS[method], color=color)
                    else:
                        coverage, risk = risk_coverage(y, p, w)
                        # Limit rendering density while retaining endpoints, not the numerical AURC.
                        keep = np.unique(np.searchsorted(coverage, np.linspace(0, coverage[-1], 201)))
                        keep = keep[keep < len(coverage)]
                        ax.step(coverage[keep], risk[keep], where="pre", lw=1.2, label=LABELS[method], color=color)
                if mode == "reliability":
                    ax.plot((0, 1), (0, 1), color="#444444", lw=.7, ls=":")
                    ax.set(xlabel="Mean score", ylabel="Inherited-label correctness", xlim=(0, 1), ylim=(0, 1))
                else:
                    ax.set(xlabel="Weighted coverage", ylabel="Weighted error risk", xlim=(0, 1), ylim=(0, 1))
                ax.grid(alpha=.18)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
        fig.suptitle(f"PRIMARY_MODEL={MODEL}\n{SUPERVISION} · Validation OOF · five seeds equally weighted", fontsize=10)
        path = output / filename
        fig.savefig(path, metadata={"Date": None})
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n",
                        encoding="utf-8")
        plt.close(fig)


def compare(rows, method, reference):
    grouped = group(rows, ("method",))
    a = {r["seed"]: r for r in grouped[method,]}
    b = {r["seed"]: r for r in grouped[reference,]}
    return {key: [a[seed][key] - b[seed][key] for seed in SEEDS] for key in ("brier", "nll")}


def stable(deltas):
    return all(mean(values) < 0 and sum(x < 0 for x in values) >= 4 for values in deltas.values())


def recommendation(rows):
    methods = METHODS[2:]
    eligible = [method for method in methods if stable(compare(rows, method, "confidence"))]
    if "confidence_js_d" in eligible and not all(stable(compare(rows, "confidence_js_d", other)) for other in methods[:2]):
        eligible.remove("confidence_js_d")
    return (min(eligible, key=lambda name: mean(compare(rows, name, "confidence")["brier"]))
            if eligible else "confidence")


def write_reports(output, scores, summary, layout):
    scope_results = [r for r in summary if r["severity"] == "primary" and r["condition"] == "ALL" and r["fit"] == "separate"]
    aggregate_table = [
        f'| {r["dataset"]} | {r["scope"]} | {LABELS[r["method"]]} | '
        f'{r["brier_mean"]:.5f} ± {r["brier_sd"]:.5f} | {r["nll_mean"]:.5f} ± {r["nll_sd"]:.5f} | '
        f'{r["delta_brier_mean"]:+.5f} | {r["delta_nll_mean"]:+.5f} | '
        f'{r["brier_improved_seeds"]}/5 | {r["nll_improved_seeds"]}/5 |' for r in scope_results
    ]
    separate = [r for r in scores if r["severity"] == "primary" and r["condition"] == "ALL" and r["fit"] == "separate"]
    cohorts = group(separate, ("dataset", "scope"))
    picks = {cohort: recommendation(rows) for cohort, rows in cohorts.items()}
    combo_vs_components = []
    for (dataset, scope), batch in cohorts.items():
        for ref in ("confidence_js", "confidence_d"):
            delta = compare(batch, "confidence_js_d", ref)
            combo_vs_components.append(
                f"| {dataset} | {scope} | {LABELS[ref]} | {mean(delta['brier']):+.5f} | {mean(delta['nll']):+.5f} | "
                f"{sum(x < 0 for x in delta['brier'])}/5 | {sum(x < 0 for x in delta['nll'])}/5 |"
            )

    decisions = []
    for (dataset, scope), batch in cohorts.items():
        method = picks[dataset, scope]
        js, d = [stable(compare(batch, m, "confidence")) for m in ("confidence_js", "confidence_d")]
        combination = all(stable(compare(batch, "confidence_js_d", r)) for r in METHODS[2:4])
        row = next(r for r in layout if (r["dataset"], r["score_scope"], r["method"]) == (dataset, scope, method))
        decide_split = all(row[f"separate_minus_pooled_{metric}_mean"] < 0
                           and row[f"separate_minus_pooled_{metric}_improved_seeds"] >= 4
                           for metric in ("brier", "nll"))
        decisions.append((dataset, scope, method, js, d, combination, decide_split, row))
    decision_table = [
        f"| {dataset} | {scope} | {'达到' if js else '未达到'} | {'达到' if d else '未达到'} | "
        f"{'达到' if combo else '未达到'} | {LABELS[method]} |"
        for dataset, scope, method, js, d, combo, _, _ in decisions
    ]
    layout_table = [
        f"| {dataset} | {scope} | {LABELS[method]} | {r['separate_minus_pooled_brier_mean']:+.5f} | "
        f"{r['separate_minus_pooled_nll_mean']:+.5f} | {'支持独立拟合' if split else '独立拟合缺少稳定优势'} |"
        for dataset, scope, method, _, _, _, split, r in decisions
    ]
    coverage = [
        f'| {r["dataset"]} | {r["scope"]} | {r["severity"]} | {r["n_dialogues"]} | {r["n_utterances"]} | '
        f'{r["n_utterance_conditions"]} | {r["n_pairs"]} | {r["k_max"]} |'
        for r in summary if r["condition"] == "ALL" and r["fit"] == "separate" and r["method"] == "confidence"
    ]

    by_arm = {(r["dataset"], r["scope"], r["severity"], r["condition"], r["fit"], r["method"]): r
              for r in summary}

    def result(dataset, scope, condition, method, *, severity="primary", fit="separate"):
        return by_arm[dataset, scope, severity, condition, fit, method]

    def change(row):
        return f"Δ Brier {row['delta_brier_mean']:+.5f}、Δ NLL {row['delta_nll_mean']:+.5f}"

    aux_meld = result("MELD", "single", "ALL", "confidence_js_d", severity="auxiliary")
    aux_iemocap = result("IEMOCAP", "single", "ALL", "confidence_js_d", severity="auxiliary")
    meld_text = result("MELD", "single", "Text", "confidence_js_d")
    meld_av = result("MELD", "joint", "AV", "confidence_js")
    iemocap_raw = result("IEMOCAP", "joint", "ALL", "raw")
    iemocap_raw_pooled = result("IEMOCAP", "joint", "ALL", "raw", fit="pooled_primary")
    pooled_cohorts = group([r for r in scores if r["severity"] == "primary"
                            and r["condition"] == "ALL" and r["fit"] == "pooled_primary"],
                           ("dataset", "scope"))
    pooled_joint = []
    for dataset in DATASETS:
        method = recommendation(pooled_cohorts[dataset, "joint"])
        row = result(dataset, "joint", "ALL", method, fit="pooled_primary")
        pooled_joint.append(f"| {dataset} | {LABELS[method]} | {row['brier_mean']:.5f} | {row['nll_mean']:.5f} |")
    header = f"`PRIMARY_MODEL={MODEL}` · `{SUPERVISION}` · `{HUMAN_REVIEW}`"
    report = [
        "# CMERC 行为指标筛选与 E2-V1",
        header,
        "本实验估计干扰后 CMERC Top-1 与数据集原标签一致的概率。监督直接采用继承标签。"
        "Corrupted 标签保持性仍待人工审核，结果为探索性 Validation 证据。",
        "## 样本覆盖",
        "| 数据集 | 范围 | 条件级别 | Dialogue | 独立话语 | 话语 × 条件 | 配对 / Seed | 最大实际 K |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |", *coverage,
        "## 主条件表现",
        "差值为候选 − Confidence-only Logistic。Brier 和 NLL 越低越好，± 为五 Seed 样本标准差。"
        "完整逐条件和辅助强度结果见 [指标比较](INDICATOR_COMPARISON.csv) 与 [逐 Seed 结果](PER_SEED_METRICS.csv)。",
        "| 数据集 | 范围 | 方案 | Brier | NLL | Δ Brier | Δ NLL | Brier 改善 | NLL 改善 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |", *aggregate_table,
        "## 条件与强度",
        f"MELD 单模态增益最明显的是形容词遮蔽。JS+D 的 {change(meld_text)}。"
        "单模态合计的增益不代表每种干扰均有改善。Timbre 在两个库均未显示行为指标改善。",
        f"MELD 的 TA、TV、TAV 加入 JS 后均至少在 4/5 Seed 降低两项误差。AV 的 {change(meld_av)}，"
        "将联合范围的总体结论应用到 AV 尚缺少证据。",
        f"辅助强度用主条件模型评价。MELD 的 JS+D 在五 Seed 均降低两项误差（{change(aux_meld)}）。"
        f"IEMOCAP 的 JS+D 平均变化较小（{change(aux_iemocap)}），两指标均仅在 2/5 Seed 各自改善。",
        "## 实验口径",
        "两库分别以 Dialogue 分配外层 5 折，每个外层训练集再按 Dialogue 分配内层 3 折。"
        "同一库的五 Seed、全部条件和物理版本共用分组。单模态主条件和联合条件各自拟合，"
        "辅助强度仅使用对应外层的单模态主条件模型进行敏感性评价。",
        "每话语同一固定条件下的每个有效版本权重为 1/K。各条件相加时，话语会按其有效条件数计入。"
        "Scaler 和带权 L2 Logistic 仅在该次训练折拟合，内层按加权 Binary NLL 选 C∈{0.1, 1, 10}，同分取较小 C。"
        "外层预测拼接后计算 Brier、NLL、15-bin ECE、AUROC、AUPRC 和 AURC。"
        "NLL 使用两端 1e−15 截断。AUPRC 为按召回率增量积分的 Average Precision。"
        "Risk–Coverage 以相同分数为一个接受块。ECE 对 15 个等宽区间加权，区间边界归入左侧箱，首箱包含 0。",
        "Flip Rate、熵与 Margin 仅作描述。CaliDist μ、δ 仅在同一固定条件 K≥2 的话语上计算。"
        "不同 Seed 不是不同物理版本。",
        "E1 仅保留独立的 [Clean-E1 基线](../clean_e1_confidence_calibration/FINAL_REPORT.md)。E2 的输入来自冻结 CMERC 的原始概率。"
        "本轮未访问 Test，未执行模型前向或重新生成任何干扰。",
        "## 图表",
        "[15-bin Reliability Diagram](RELIABILITY_DIAGRAM.svg) · [Risk–Coverage](RISK_COVERAGE.svg) · "
        "[训练参数](E2_V1_PARAMETERS.json) · [来源与 SHA-256](DATA_SOURCE_MANIFEST.json) · [指标保留决策](E2_DESIGN_DECISION.md)",
    ]
    decision = [
        "# E2-V1 指标与拟合范围决策", header,
        "本轮使用描述性稳定判据筛选候选。Brier 和 NLL 的五 Seed 均值均须降低，并且各自至少在 4/5 个 Seed 降低。"
        "组合还须分别优于 Confidence + JS 和 Confidence + D。五 Seed 共享 Dialogue，结果不作显著性结论。",
        "| 数据集 | 范围 | JS 相对置信度 | D 相对置信度 | 组合相对两个单指标 | 优先保留 |",
        "| --- | --- | --- | --- | --- | --- |", *decision_table,
        "## 组合与单指标的配对差值",
        "| 数据集 | 范围 | 对照 | 组合 Δ Brier | 组合 Δ NLL | Brier 改善 | NLL 改善 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |", *combo_vs_components,
        "## 单模态与联合条件是否分别拟合",
        "在完全相同的外层评价样本上，比较单独拟合和两范围合并拟合。下面报告各范围推荐的同一输入方案。"
        "差值为分开 − 合并，负值支持分开。",
        "| 数据集 | 范围 | 输入 | Δ Brier | Δ NLL | 判定 |",
        "| --- | --- | --- | ---: | ---: | --- |", *layout_table,
        "在当前数据上，分开拟合的优势集中在单模态，且均值差很小。联合范围优先保留合并拟合作为可复验候选。"
        "下表列出用相同筛选标准在合并拟合中获得的联合范围候选。",
        "| 数据集 | 联合范围候选（合并拟合） | Brier | NLL |",
        "| --- | --- | ---: | ---: |", *pooled_joint,
        f"IEMOCAP 联合范围的 Raw 相对仅联合拟合的 Confidence-only 两项均略好（{change(iemocap_raw)}）。"
        f"合并拟合 Confidence-only 后，Raw 相对该基线的两项均值转为较高（{change(iemocap_raw_pooled)}）。"
        "该结果对拟合数据范围敏感。",
        "数据集及干扰范围之间的基线难度、可用话语与条件构成有差异。增量以各自范围的同样本配对为据。"
        "当前的参数是外层折模型，最终 Test 模型需要另行锁定。",
        "[全部输入的分开与合并对照](SINGLE_VS_JOINT.csv) · [报告与评价口径](FINAL_REPORT.md)",
    ]
    for name, lines in (("FINAL_REPORT.md", report), ("E2_DESIGN_DECISION.md", decision)):
        (output / name).write_text("\n\n".join(
            "\n".join(lines[i:j]) for i, j in _paragraph_bounds(lines)
        ) + "\n", encoding="utf-8")


def _paragraph_bounds(lines):
    """Keep adjacent Markdown table rows together."""
    i = 0
    while i < len(lines):
        j = i + 1
        if lines[i].startswith("|"):
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
        yield i, j
        i = j


def publish(output, scores, parameters, curves, source):
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(scores)
    layout = paired_layout(scores)
    write_csv(output / "PER_SEED_METRICS.csv", scores)
    write_csv(output / "INDICATOR_COMPARISON.csv", summary)
    write_csv(output / "SINGLE_VS_JOINT.csv", layout)
    write_json(output / "E2_V1_PARAMETERS.json", {
        **TAGS, "fit_role": "outer_fold_training_only", "final_test_parameters": False,
        "target": "corrupted_top1_equals_inherited_label", "features": ["confidence", "js", "drop"],
        "outer_folds": 5, "inner_folds": 3, "C_candidates": [0.1, 1.0, 10.0],
        "inner_criterion": "weighted_binary_nll", "e1_used_as_input": False, "datasets": parameters,
    })
    plots(output, curves)
    write_reports(output, scores, summary, layout)
    source["runtime"]["matplotlib"] = matplotlib.__version__
    source["output_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}
    write_json(output / "DATA_SOURCE_MANIFEST.json", source)
