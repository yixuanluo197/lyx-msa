"""Publish the signed Validation comparison for six-coefficient E2."""

from hashlib import sha256
import io
import math
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

from cmerc_behavior_indicator_screening.cv import reliability_bins
from cmerc_behavior_indicator_screening.protocol import DATASETS, SEEDS

from .report import (KEYS, MANUSCRIPT, SOURCE, TAGS, dump_json, grouped,
                     moments, paired_changes, show, spread, summarize, write_csv)

LABELS = {
    "e0": "E0",
    "e1_existing_oof": "E1 OOF",
    "calidist_signed": "CaliDist 式 signed δ",
    "calidist_absolute": "CaliDist absolute δ",
    "logit_bias": "E2-Bias-only",
    "proposed_six_weight": "Proposed-E2",
}
PAPER_ORDER = tuple(LABELS)
TYPES = {
    "coefficient_fold": ("coefficient", ("weight", "mean_abs_logit_contribution", "mean_logit_contribution")),
    "modality_contribution_fold": ("modality_contribution", ("mean_abs_logit_contribution", "mean_logit_contribution")),
}
WEIGHT_KEYS = (*KEYS, "modality", "indicator", "feature")
DIRECTION = ("e0_over_bin_abs_error", "e0_under_bin_abs_error")
EPS = 1e-12
HEADER = "`PRIMARY_MODEL=CMERC` · `Validation` · `PENDING_HUMAN_REVIEW`"


def coefficient_sign(weight):
    return int(weight > EPS) - int(weight < -EPS)


def fold_summarize(rows):
    """Retain each coefficient fold plus separated within-fold and between-seed spread."""
    output = [{**TAGS, **row} for row in rows]
    for key, block in sorted(grouped(rows, (*WEIGHT_KEYS, "record_type")).items()):
        descriptor = dict(zip(WEIGHT_KEYS, key[:-1], strict=True))
        level, fields = TYPES[key[-1]]
        by_seed = grouped(block, ("seed",))
        if {int(seed) for (seed,) in by_seed} != set(SEEDS):
            raise ValueError("Missing frozen seed for a reported weight or modality contribution")
        seed_summaries = []
        for (seed,), folds in sorted(by_seed.items()):
            if len(folds) != len({row["fold"] for row in folds}):
                raise ValueError("Duplicate fold for a coefficient or modality contribution")
            if any(not math.isfinite(float(r[field])) for r in folds for field in fields):
                raise ValueError("Nonfinite weight or modality contribution")
            sizes = [int(r["n_holdout"]) for r in folds]
            if min(sizes) <= 0:
                raise ValueError("Held Dialogue has no scored rows")
            item = {**TAGS, **descriptor, "seed": seed, "record_type": f"{level}_seed_summary",
                    "n_folds": len(folds), "n_holdout": sum(sizes)}
            for field in fields:
                values = [float(r[field]) for r in folds]
                stats = moments(values)
                center = stats["mean"] if field == "weight" else np.average(values, weights=sizes)
                item[f"{field}_mean"] = float(center)
                item[f"{field}_sd_within_seed"] = stats["sd"]
            if level == "coefficient":
                signs = [coefficient_sign(r["weight"]) for r in folds]
                item.update(weight_positive_folds=signs.count(1), weight_negative_folds=signs.count(-1),
                            weight_zero_folds=signs.count(0))
            seed_summaries.append(item)

        combined = {**TAGS, **descriptor, "record_type": f"{level}_five_seed_summary",
                    "seed_count": len(seed_summaries), "n_folds": len(block)}
        for field in fields:
            stats = moments([r[f"{field}_mean"] for r in seed_summaries])
            combined[f"{field}_mean"] = stats["mean"]
            combined[f"{field}_sd_seed_means"] = stats["sd"]
            combined[f"mean_{field}_sd_within_seed"] = moments(
                [r[f"{field}_sd_within_seed"] for r in seed_summaries]
            )["mean"]
        if level == "coefficient":
            values = [row["weight"] for row in block]
            signs = [coefficient_sign(r["weight_mean"]) for r in seed_summaries]
            combined.update(
                weight_min=min(values), weight_max=max(values),
                weight_positive_folds=sum(r["weight_positive_folds"] for r in seed_summaries),
                weight_negative_folds=sum(r["weight_negative_folds"] for r in seed_summaries),
                weight_zero_folds=sum(r["weight_zero_folds"] for r in seed_summaries),
                weight_positive_seed_means=signs.count(1), weight_negative_seed_means=signs.count(-1),
                weight_zero_seed_means=signs.count(0),
            )
        output.extend(seed_summaries)
        output.append(combined)
    return output


def pack_parameters(records):
    fields = (*KEYS, "seed", "fold", "method", "held_dialogue_sha256", "training_dialogues_sha256",
              "inner_held_dialogues_sha256", "feature_mean", "feature_scale", "coefficients",
              "intercept", "l2_penalty", "inner_brier", "training_brier")
    output = [{key: record[key] for key in fields if key in record} for record in records]
    for row in output:
        method = row["method"]
        if method not in ("proposed_six_weight", "logit_bias"):
            raise ValueError("Only newly fitted six-weight and bias-only parameters are publishable here")
        dims = 6 if method == "proposed_six_weight" else 0
        if any(len(row[field]) != dims for field in ("feature_mean", "feature_scale", "coefficients")):
            raise ValueError("The number of saved parameters does not match the preregistered model")
    return {**TAGS, "fit_role": "outer_training_folds_only",
            "feature_order": ["js_text", "d_text", "js_audio", "d_audio", "js_visual", "d_visual"],
            "objective": "mean_binary_brier_plus_l2_on_standardized_coefficients",
            "fixed_clean_logit_coefficient": 1, "has_second_layer_modality_weights": False,
            "bias_penalized": False, "folds": output}


def plot_reliability(path, curves):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = {
        "e0": ("E0 raw", "#5a6066", "o"),
        "e1_existing_oof": ("E1 OOF", "#866836", "v"),
        "calidist_signed": ("CaliDist signed", "#9472a1", "x"),
        "calidist_absolute": ("CaliDist absolute", "#5269ac", "s"),
        "logit_bias": ("E2-Bias-only", "#c15347", "^"),
        "proposed_six_weight": ("Proposed-E2", "#007868", "D"),
    }
    with plt.rc_context({"svg.hashsalt": "cm-reliability-six-weight-v1", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.7), sharex=True, sharey=True)
        legend = {}
        for axis, dataset in zip(axes, DATASETS, strict=True):
            seeds = curves[dataset, "common"]
            sizes = {len(labels) for labels, _ in seeds}
            if len(seeds) != len(SEEDS) or len(sizes) != 1:
                raise ValueError("Reliability plots require identical cohort coverage for five seeds")
            y = np.concatenate([labels for labels, _ in seeds])
            axis.plot([0, 1], [0, 1], color="#9a9a9a", linestyle=":", linewidth=.9)
            for method, (label, color, marker) in styles.items():
                presence = [method in values for _, values in seeds]
                if not any(presence) and method.startswith("calidist_"):
                    continue
                if not all(presence):
                    raise ValueError(f"Incomplete reliability probabilities for {dataset}/{method}")
                p = np.concatenate([values[method] for _, values in seeds])
                occupied = [b for b in reliability_bins(y, p, np.ones_like(y)) if b["weight"]]
                handle, = axis.plot(
                    [b["mean_probability"] for b in occupied], [b["fraction_correct"] for b in occupied],
                    color=color, marker=marker, markersize=4, linewidth=1.25, label=label,
                )
                legend[label] = handle
            axis.set_title(f"{dataset} · {sizes.pop()} utterances per seed", fontsize=11)
            axis.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
            axis.set_xticks([0, .25, .50, .75, 1])
            axis.set_yticks([0, .25, .50, .75, 1])
            axis.grid(alpha=.18, linewidth=.6)
            axis.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(left=.13, right=.96, top=.86, bottom=.22, wspace=.21)
        fig.suptitle("PRIMARY_MODEL=CMERC · Clean correctness · Validation", fontsize=12, y=.97)
        fig.supxlabel("Mean predicted confidence", y=.14, fontsize=10)
        fig.supylabel("Observed fraction correct", x=.027, fontsize=10)
        fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3,
                   fontsize=8.5, frameon=False, bbox_to_anchor=(.5, .013))
        stream = io.StringIO()
        fig.savefig(stream, format="svg", metadata={"Date": None})
        path.write_text("\n".join(line.rstrip() for line in stream.getvalue().splitlines()) + "\n", encoding="utf-8")
        plt.close(fig)


def tables(summary):
    first = [
        "| 数据集 | 话语 / Dialogue | 方法 | Brier | NLL | ECE | AUROC | AUPRC |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    second = [
        "| 数据集 | Δ Brier | Brier 改善 Seed | Δ NLL | NLL 改善 Seed | Δ ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in DATASETS:
        matched = {r["method"]: r for r in summary
                   if (r["dataset"], r["cohort"], r["severity"]) == (dataset, "common", "primary")}
        for method in PAPER_ORDER:
            row = matched[method]
            values = " | ".join(spread(row, m) for m in ("brier", "nll", "ece", "auroc", "auprc"))
            first.append(f"| {dataset} | {row['n_utterances_min']} / {row['n_dialogues_min']} | {LABELS[method]} | {values} |")
        row = matched["proposed_six_weight"]
        second.append(
            f"| {dataset} | {show(row['brier_delta_vs_logit_bias_mean'], signed=True)} | "
            f"{row['brier_better_seeds_vs_logit_bias']}/{len(SEEDS)} | "
            f"{show(row['nll_delta_vs_logit_bias_mean'], signed=True)} | "
            f"{row['nll_better_seeds_vs_logit_bias']}/{len(SEEDS)} | "
            f"{show(row['ece_delta_vs_logit_bias_mean'], signed=True)} |"
        )
    return "\n".join(first), "\n".join(second)


def direction_table(by_scope, results):
    lines = [
        "| 数据集 | 上调比例 | 下调比例 | 原过置信箱误差变化 | 原欠置信箱误差变化 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset in DATASETS:
        scope = dataset, "common", "primary"
        records = by_scope[scope]
        new = [r for r in records if r["method"] == "proposed_six_weight"]
        old = [r for r in records if r["method"] == "e0"]
        changes = paired_changes(new, old, DIRECTION)
        row = results[dataset]
        changes_text = []
        for field in DIRECTION:
            values = changes.get(field, [])
            wins = sum(v < -EPS for v in values)
            changes_text.append(f"{show(mean(values), signed=True)}（↓ {wins}/{len(values)}）" if values else "—")
        lines.append(f"| {dataset} | {show(row['up_rate_mean'])} | {show(row['down_rate_mean'])} | "
                     f"{changes_text[0]} | {changes_text[1]} |")
    return "\n".join(lines)


def evidence(results, weights):
    lines = [
        "| 数据集 | 模态 | 指标 | 权重均值 | 平均 Seed 内折间 SD | Seed 均值 SD | 正/负/零折 | 正/负/零 Seed 均值 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    summaries = [row for row in weights if row["record_type"] == "coefficient_five_seed_summary"]
    modes = [row for row in weights if row["record_type"] == "modality_contribution_five_seed_summary"]
    responses = [
        "| 数据集 | 模态 | 留出平均绝对 logit 贡献 | 留出平均有符号 logit 贡献 | 绝对贡献均值的 Seed SD |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in summaries:
        get = row.get
        lines.append(f"| {row['dataset']} | {row['modality']} | {row['indicator']} | "
                     f"{show(row['weight_mean'], signed=True)} | {show(row['mean_weight_sd_within_seed'])} | "
                     f"{show(row['weight_sd_seed_means'])} | "
                     f"{get('weight_positive_folds')}/{get('weight_negative_folds')}/{get('weight_zero_folds')} | "
                     f"{get('weight_positive_seed_means')}/{get('weight_negative_seed_means')}/{get('weight_zero_seed_means')} |")
    for row in modes:
        responses.append(f"| {row['dataset']} | {row['modality']} | {show(row['mean_abs_logit_contribution_mean'])} | "
                         f"{show(row['mean_logit_contribution_mean'], signed=True)} | "
                         f"{show(row['mean_abs_logit_contribution_sd_seed_means'])} |")
    decisions = []
    for dataset in DATASETS:
        row = results[dataset]
        stable_loss = all(row[f"{m}_delta_vs_logit_bias_mean"] < -EPS
                          and row[f"{m}_better_seeds_vs_logit_bias"] >= 4 for m in ("brier", "nll"))
        flips = [r["feature"] for r in summaries if r["dataset"] == dataset
                 and r["weight_positive_folds"] and r["weight_negative_folds"]]
        seeds_flip = [r["feature"] for r in summaries if r["dataset"] == dataset
                      and r["weight_positive_seed_means"] and r["weight_negative_seed_means"]]
        order = sorted((r for r in modes if r["dataset"] == dataset),
                       key=lambda r: r["mean_abs_logit_contribution_mean"], reverse=True)
        feature_text = f"有 {len(flips)}/6 个系数在各留出折之间变号，{len(seeds_flip)}/6 个在 Seed 均值之间变号。"
        if not flips:
            feature_text += "六个系数的方向一致性仍需结合幅度标准差判断。"
        rank = " > ".join(f"{r['modality']}（{show(r['mean_abs_logit_contribution_mean'])}）" for r in order)
        over, under = (row.get(f"{f}_delta_vs_e0_mean") for f in DIRECTION)
        both = over is not None and under is not None and max(over, under) < -EPS
        decisions.append(
            f"- **{dataset}** 的六项联合特征"
            f"{'达到' if stable_loss else '未达到'}相对 E2-Bias-only 的稳定增益标准。{feature_text}"
            + (f"平均绝对 logit 贡献排序为 {rank}。该排序为描述性结果。" if rank else "")
            + ("固定 E0 分箱下，两类误差均有平均下降。" if both
               else "固定 E0 分箱下，没有观察到两类误差同时下降。")
        )
    return "\n".join(lines), "\n".join(responses), "\n".join(decisions)


def write_reports(output, metrics, summary, weights):
    by_scope = grouped(metrics, KEYS)
    results = {row["dataset"]: row for row in summary if
               (row["cohort"], row["severity"], row["method"]) == ("common", "primary", "proposed_six_weight")}
    main_table, increment_table = tables(summary)
    stability_table, contribution_table, conclusions = evidence(results, weights)
    directions = direction_table(by_scope, results)
    sections = [
        "# CMERC Clean 可靠性校准修订", HEADER,
        "监督为 Clean Top-1 与原始数据集标签是否一致。E2 直接使用签名 CMERC 的 Clean 最大 Softmax 置信度 "
        "$C_0$ 和干扰行为。E1 沿用已有 Clean Validation OOF，按相同话语身份作为独立对照。"
        "E1 的概率和参数不参与 E2 的输入、归一化或拟合。",
        "## 六系数方案",
        r"$C_{E2}=\operatorname{sigmoid}(\operatorname{logit}(C_0)+b+\boldsymbol{w}^{\mathsf{T}}\boldsymbol{z})$，"
        "其中六个标准化指标按 Text JS、Text D、Audio JS、Audio D、Visual JS、Visual D 排列，"
        "每个系数独立学习，$b$ 是同一折内可学习的全局偏置。E2-Bias-only 使用相同目标，只拟合 $b$。"
        "优化目标为 Brier 加 L2，偏置免于惩罚。外层留一 Dialogue，内层按 Dialogue 和 Brier 选正则化强度。"
        "标准化和所有参数均用对应训练折。两库、五 Seed 各自拟合，Dialogue 归属保持一致。",
        "JS 用完整的 Clean/Corrupted 概率分布计算。D 保留原 Clean Top-1 概率变化的符号，"
        "正值为支持度下降，负值为上升。每个固定主条件先在它的真实扰动版本内汇总，再在模态内等权合并条件。"
        "三个模态都有有效指标的话语进入主共同队列，缺失值没有补零。Seed、条件类型和强度保持独立于 K。"
        "单模态完整队列及 TA、TV、AV、TAV 的背景对照单独列出。",
        "## CaliDist 对照",
        "沿用已签名的有符号与绝对值结果。CaliDist 正文采用绝对值 δ，有符号 δ 是 LYX 指定对照。"
        "两版均使用 μ 和 δ 的非线性比值、训练折 MinMax×10 和 100×100 Brier 网格，"
        "留出值按论文附录界限裁剪至 [0,10]。μ、δ 仅用于 CaliDist 对照。"
        f" [论文]({SOURCE}) · [公式及附录]({MANUSCRIPT})",
        "## 主共同队列", main_table,
        "主表为五 Seed 均值 ± 样本标准差。Reliability Diagram 汇合相同队列的五个 Seed，只作诊断展示。"
        "其余数值统计按 Seed 计算。",
        "## 相对 E2-Bias-only 的成对增量", increment_table,
        "[六系数汇总](SIX_WEIGHT_RESULTS.csv) · [CaliDist 和独立基线](CALIDIST_COMPARISON.csv) · "
        "[逐 Seed 指标](PER_SEED_METRICS.csv) · [Reliability Diagram](RELIABILITY_DIAGRAM.svg) · "
        "[来源与输出 SHA-256](DATA_SOURCE_MANIFEST.json)",
    ]
    decisions = [
        "# 六系数 E2 设计决策", HEADER,
        "增量以同一 Dialogue 留出队列上的 Proposed-E2 减 E2-Bias-only 衡量。"
        "描述性稳定标准要求平均 Brier、NLL 均下降，且两项各自在至少 4/5 Seed 下降。"
        "五 Seed 共用 Dialogue，改善数用于描述重复性。",
        conclusions,
        "## 六个指标权重", stability_table,
        "折间 SD 先在各 Seed 内计算后取平均，Seed SD 为五个折均值的样本标准差。"
        "IEMOCAP 的 12 个 Dialogue 是留出分组。权重是在训练折标准化坐标上的 logit 斜率，"
        "应结合实际留出贡献和符号一致性解读。",
        "## 三个模态的留出贡献", contribution_table,
        "模态贡献为该模态两个指标的 logit 项之和，表先按 Seed 内留出话语加权再按 Seed 等权。"
        "它反映给定队列和拟合条件下的预测贡献，相关指标可使贡献相互抵消。"
        "当前模型每模态已可学习两个系数，额外无约束模态标量可吸收到系数。"
        "第二层模态权重只有在采用共享系数或明确约束并预注册增量检验时，才值得做新的独立研究。",
        "## 上调、下调与过／欠置信误差", directions,
        "上调、下调与原始置信度 $C_0$ 比较。误差变化固定 E0 分箱和过／欠置信分类，"
        "负值表示校准后误差下降。表中分母为存在对应原分箱类别的 Seed 数。",
        "[逐折与汇总权重](WEIGHT_STABILITY.csv) · [折参数](E2_PARAMETERS.json) · [逐 Seed 结果](PER_SEED_METRICS.csv)",
    ]
    for name, content in (("FINAL_REPORT.md", sections), ("E2_DESIGN_DECISION.md", decisions)):
        (output / name).write_text("\n\n".join(content) + "\n", encoding="utf-8")


def publish(output, metrics, parameter_records, weight_rows, curves, provenance):
    """Publish only aggregate observations, opaque fold digests and fit parameters."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("Six-weight report output directory is not empty")
    summary = summarize(metrics)
    weights = fold_summarize(weight_rows)
    complete = [row for row in summary if row["cohort"] == "common" and row["severity"] == "primary"]
    if {(r["dataset"], r["method"]) for r in complete} != {(d, m) for d in DATASETS for m in PAPER_ORDER}:
        raise ValueError("Expected all six primary common methods for both datasets")
    if any(r["method"] in ("proposed_six_weight", "logit_bias") and r not in complete for r in summary):
        raise ValueError("Six-weight estimators publish only on the primary common cohort")
    write_csv(output / "CALIDIST_COMPARISON.csv",
              [r for r in summary if r["method"] in PAPER_ORDER[:4]])
    write_csv(output / "SIX_WEIGHT_RESULTS.csv", complete)
    write_csv(output / "PER_SEED_METRICS.csv", [{**TAGS, **row} for row in metrics])
    write_csv(output / "WEIGHT_STABILITY.csv", weights)
    dump_json(output / "E2_PARAMETERS.json", pack_parameters(parameter_records), compact=True)
    plot_reliability(output / "RELIABILITY_DIAGRAM.svg", curves)
    write_reports(output, metrics, summary, weights)
    checksums = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(output.iterdir())}
    dump_json(output / "DATA_SOURCE_MANIFEST.json", {**provenance, **TAGS,
              "matplotlib": matplotlib.__version__, "paper": SOURCE, "method_details": MANUSCRIPT,
              "output_sha256": checksums})
