"""Aggregate the frozen Validation ablations without exposing sample records."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from cmerc_behavior_indicator_screening.protocol import SEEDS
from cmerc_behavioral_reliability_calibration.report import dump_json, write_csv

METRICS = ("brier", "nll", "ece", "auroc", "auprc")
LOWER = {"brier", "nll", "ece"}
REVIEW = "PENDING_HUMAN_REVIEW"
LABELS = {
    "e0": "E0", "e1_existing_oof": "既有 E1 OOF", "logit_bias": "Bias-only",
    "calidist_signed": "原 CaliDist λ-signed", "calidist_absolute": "原 CaliDist λ-absolute",
    "calidist_bidirectional_signed": "双向 CaliDist λ-signed",
    "calidist_bidirectional_absolute": "双向 CaliDist λ-absolute",
    "proposed_six_weight": "C: JS+D（已有六权重）",
    "C_js_only": "C: JS-only", "C_d_only": "C: D-only",
    "D_mu": "D: μ-only", "D_delta_signed": "D: δ-signed-only",
    "D_delta_absolute": "D: δ-absolute-only", "D_mu_delta_signed": "D: μ+δ-signed",
    "D_mu_delta_absolute": "D: μ+δ-absolute",
    **{f"A_{indicator}_{mode}": f"A: {indicator.upper()}_{mode}" for mode in ("text", "audio", "visual")
       for indicator in ("js", "d")},
    **{f"B_{mode}": f"B: {mode} JS+D" for mode in ("text", "audio", "visual")},
}
ORDER = tuple(LABELS)


def _finite(value):
    return value is not None and np.isfinite(value)


def _statistics(values):
    values = [float(v) for v in values if _finite(v)]
    return (float(np.mean(values)) if values else None,
            float(np.std(values, ddof=1)) if len(values) > 1 else None)


def aggregate(metrics):
    """Pair each method only to its own dataset, cohort and seed's bias baseline."""
    lookup = {}
    for row in metrics:
        key = tuple(row[field] for field in ("dataset", "cohort", "seed", "method"))
        if key in lookup:
            raise ValueError(f"Repeated aggregate metric row: {key}")
        lookup[key] = row
    enriched = []
    grouped = defaultdict(list)
    for row in metrics:
        row = dict(row)
        reference = lookup.get((row["dataset"], row["cohort"], row["seed"], "logit_bias"))
        if reference is not None and any(row.get(k) != reference.get(k) for k in ("n_utterances", "n_dialogues")):
            raise ValueError("Bias comparison requires matching cohort counts")
        for metric in METRICS:
            valid = reference is not None and all(r.get("status", "OK") == "OK" for r in (row, reference))
            value, baseline = row.get(metric), reference.get(metric) if reference is not None else None
            delta = float(value - baseline) if valid and _finite(value) and _finite(baseline) else None
            row[f"delta_{metric}_vs_bias"] = delta
            row[f"improved_{metric}_vs_bias"] = (delta < -1e-12 if metric in LOWER else delta > 1e-12) if delta is not None else None
        row["human_review_status"] = REVIEW
        enriched.append(row)
        grouped[row["dataset"], row["cohort"], row["method"]].append(row)
    summary = []
    for (dataset, cohort, method), rows in sorted(grouped.items()):
        record = {"dataset": dataset, "cohort": cohort, "method": method,
                  "experiment": rows[0].get("experiment", "reference"), "human_review_status": REVIEW,
                  "n_seeds": len(rows), "n_estimable_seeds": sum(r.get("status", "OK") == "OK" for r in rows),
                  "n_utterances": rows[0]["n_utterances"], "n_dialogues": rows[0]["n_dialogues"]}
        complete = {r["seed"] for r in rows} == set(SEEDS) and record["n_estimable_seeds"] == len(SEEDS)
        for metric in METRICS:
            record[f"{metric}_mean"], record[f"{metric}_sd"] = _statistics([r.get(metric) for r in rows])
            deltas = [r[f"delta_{metric}_vs_bias"] for r in rows]
            record[f"delta_{metric}_vs_bias_mean"], record[f"delta_{metric}_vs_bias_sd"] = _statistics(deltas)
            record[f"improved_{metric}_seeds"] = sum(r[f"improved_{metric}_vs_bias"] is True for r in rows)
            record[f"paired_{metric}_seeds"] = sum(_finite(v) for v in deltas)
        record["descriptive_gain"] = complete and all(
            record[f"paired_{m}_seeds"] == len(SEEDS) and record[f"delta_{m}_vs_bias_mean"] < 0
            and record[f"improved_{m}_seeds"] >= 4 for m in ("brier", "nll"))
        summary.append(record)
    return enriched, summary


def _number(value, digits=5):
    return f"{value:.{digits}f}" if _finite(value) else "不可估计"


def _spread(row, name):
    return f"{_number(row.get(name + '_mean'))} ± {_number(row.get(name + '_sd'))}"


def _method_order(row):
    method = row["method"]
    return ORDER.index(method) if method in ORDER else len(ORDER)


def _table(rows):
    lines = ["| 模型 | Brier | NLL | ECE15 | AUROC | AUPRC | Δ Brier vs Bias | Δ NLL vs Bias | 改善 Seed Brier/NLL | 门槛 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in sorted(rows, key=_method_order):
        label = LABELS.get(row["method"], row["method"])
        values = " | ".join(_spread(row, metric) for metric in METRICS)
        lines.append(f"| {label} | {values} | {_number(row['delta_brier_vs_bias_mean'])} | "
                     f"{_number(row['delta_nll_vs_bias_mean'])} | {row['improved_brier_seeds']}/5 / "
                     f"{row['improved_nll_seeds']}/5 | {'达到' if row['descriptive_gain'] else '未达到'} |")
    return "\n".join(lines)


def _judgment(summary, metrics=None):
    lines = []
    for dataset in sorted({r["dataset"] for r in summary}):
        rows = [r for r in summary if r["dataset"] == dataset and r["cohort"] == "common"]
        new = [r for r in rows if r["method"].startswith(("A_", "B_", "C_", "D_")) or r["method"] == "proposed_six_weight"]
        passing = [r for r in new if r["descriptive_gain"]]
        accepted = "、".join(LABELS.get(r["method"], r["method"]) for r in passing) or "无"
        lines.append(f"- **{dataset}**：相对同队列 Bias-only 达到预设描述性增益门槛的方案为：{accepted}。")
        for prefix, description in (("A_", "单指标"), ("B_", "模态组"), ("D_", "CaliDist 直接组成")):
            candidates = [r for r in new if r["method"].startswith(prefix) and _finite(r.get("brier_mean"))]
            if candidates:
                best = min(candidates, key=lambda r: r["brier_mean"])
                lines.append(f"  {description}中 Brier 均值最低为 {LABELS.get(best['method'], best['method'])} "
                             f"({_number(best['brier_mean'])})；相对 Bias 的 Δ Brier/Δ NLL 为 "
                             f"{_number(best['delta_brier_vs_bias_mean'])}/{_number(best['delta_nll_vs_bias_mean'])}，"
                             f"{'达到' if best['descriptive_gain'] else '未达到'}双指标和 4/5 Seed 门槛。")
        jsd = [r for r in new if r["method"].startswith(("A_", "B_", "C_")) or r["method"] == "proposed_six_weight"]
        cali = [r for r in rows if r["method"].startswith("D_") or r["method"].startswith("calidist_bidirectional")]
        wins_jsd = [r for r in jsd if r["descriptive_gain"]]
        wins_cali = [r for r in cali if r["descriptive_gain"]]
        if wins_jsd and not wins_cali:
            lines.append("  后续优先验证 JS/D 路线；当前 CaliDist 组成与比值路线尚无同等稳定的增量证据。")
        elif wins_cali and not wins_jsd:
            lines.append("  后续优先验证 CaliDist 组成路线，并区分直接组成与 λ 比值的作用；当前 JS/D 组合的增量稳定性不足。")
        elif wins_jsd and wins_cali:
            lines.append("  两条路线均出现增量候选；按最少行为维数、跨 Fold/Seed 方向稳定性与两项损失共同排序，后续使用独立 Validation 设计复核。")
        else:
            lines.append("  两条行为路线均未形成满足预设标准的增量证据；应保留 Bias-only，先研究特征和条件的可识别性。")
        candidates = [r for r in rows if r["method"] not in ("e0", "e1_existing_oof", "logit_bias")
                      and r["n_estimable_seeds"] == len(SEEDS)
                      and all(_finite(r.get(k + "_mean")) for k in ("brier", "nll"))]
        e1 = next((r for r in rows if r["method"] == "e1_existing_oof"), None)
        if candidates and e1 and all(_finite(e1.get(k + "_mean")) for k in ("brier", "nll")):
            best = min(candidates, key=lambda r: (r["brier_mean"], r["method"]))
            db, dn = best["brier_mean"] - e1["brier_mean"], best["nll_mean"] - e1["nll_mean"]
            lines.append(f"  在完整五 Seed 的行为候选内，仅按行为方案自身 Brier 均值排序，最低为 "
                         f"{LABELS.get(best['method'], best['method'])}；对最终独立 E1 对照的 "
                         f"Δ Brier={_number(db)}、Δ NLL={_number(dn)}。E1 仅在排序完成后用于评价比较，"
                         "未参与行为模型选择、参数拟合或特征选择。")
            if db < 0 and dn < 0:
                lines.append("  该行为候选在两项损失均低于 E1，构成当前冻结 Validation 上的描述性优势；"
                             "仍需独立验证，不能据此声称统计显著或数学条件独立信息。")
            elif passing:
                lines.append("  该行为候选未在 Brier 与 NLL 两项同时胜过 E1；通过 Bias-only 门槛的结果只支持相对 Bias-only 的校准族内增量，尚不能声称优于已有 Clean-only 校准。")
            else:
                lines.append("  相对 Bias-only 的均值改善仅属候选线索，未达到本轮门槛，亦未超过已有 Clean-only E1，尚不能声称优于已有 Clean-only 校准。")
        simple = [r for r in passing if r["method"].startswith("A_") or r["method"] in ("D_mu", "D_delta_signed", "D_delta_absolute")]
        if simple:
            best = min(simple, key=lambda r: r["brier_mean"])
            lines.append(f"  值得保留的一维简化候选：{LABELS.get(best['method'], best['method'])}。这是冻结 Validation 上的描述性筛选，不能据此宣称泛化性能提升。")
        elif candidates:
            one_dimensional = [r for r in candidates if r["method"].startswith("A_") or r["method"] in ("D_mu", "D_delta_signed", "D_delta_absolute")]
            if one_dimensional:
                best = min(one_dimensional, key=lambda r: (r["brier_mean"], r["method"]))
                lines.append(f"  仅作为预注册复验假设保留的一维候选：{LABELS.get(best['method'], best['method'])}；"
                             f"Brier 改善 {best['improved_brier_seeds']}/5 Seed，NLL 改善 {best['improved_nll_seeds']}/5 Seed。"
                             "该候选未通过本轮门槛，不作为已证实改进。")
                seed_deltas = [(r["seed"], r.get("delta_brier_vs_bias")) for r in (metrics or [])
                               if r["dataset"] == dataset and r["cohort"] == "common" and r["method"] == best["method"]
                               and _finite(r.get("delta_brier_vs_bias"))]
                if seed_deltas and best["improved_brier_seeds"] < 4:
                    strongest = min(seed_deltas, key=lambda pair: pair[1])
                    total = sum(delta for _, delta in seed_deltas)
                    if total < 0 and abs(strongest[1]) > .5 * abs(total):
                        lines.append(f"  均值改善主要由 Seed {strongest[0]} 的 Δ Brier={_number(strongest[1], 6)} 拉动，不能把该均值优势解释为跨 Seed 稳定改善。")
        lookup = {r["method"]: r for r in rows}
        for suffix in ("signed", "absolute"):
            single, combined = lookup.get(f"D_delta_{suffix}"), lookup.get(f"D_mu_delta_{suffix}")
            if single and combined:
                db = combined["brier_mean"] - single["brier_mean"]
                dn = combined["nll_mean"] - single["nll_mean"]
                lines.append(f"  在 δ-{suffix} 上加入 μ 后，Brier 均值从 {_number(single['brier_mean'], 6)} 变为 {_number(combined['brier_mean'], 6)}；Δ Brier={_number(db)}、Δ NLL={_number(dn)}"
                             f"（{'两项均恶化，未显示 μ 的互补价值' if db > 0 and dn > 0 else '需结合配对 Seed 稳定性判断'}）。")
        full = lookup.get("proposed_six_weight")
        d_only = lookup.get("C_d_only")
        if full and d_only and all(full[f"{m}_mean"] > d_only[f"{m}_mean"] for m in ("brier", "nll")):
            lines.append("  JS+D 联合模型的 Brier/NLL 均值均不如 D-only，当前未支持加入 JS 的互补收益。")
        if full and all(full[f"delta_{m}_vs_bias_mean"] > 0 for m in ("brier", "nll")):
            lines.append("  全六权重 JS/D 相对 Bias-only 的 Brier/NLL 均值均更差，不保留为已证实的改进方案。")
        if dataset == "MELD":
            audio = next((r for r in summary if r["dataset"] == dataset and r["cohort"] == "audio_full" and r["method"] == "B_audio"), None)
            if audio:
                lines.append(f"  模态次级队列 audio_full 为 {audio['n_utterances']} 条话语/{audio['n_dialogues']} 个 Dialogue，"
                             f"相对自身 Bias-only 的 Δ Brier={_number(audio['delta_brier_vs_bias_mean'], 8)}、"
                             f"Δ NLL={_number(audio['delta_nll_vs_bias_mean'], 8)}，改善 Seed 为 "
                             f"{audio['improved_brier_seeds']}/5、{audio['improved_nll_seeds']}/5；"
                             "该更广音频覆盖中，B_audio（JS+D）相对自身 Bias-only 的收益未复现。"
                             "次级队列没有测 A_d_audio-only，不能据此判定 D_A 单指标在完整音频队列失败；"
                             "该项留待未来预注册验证。不能以两队列绝对指标作比较。")
    return lines




def _diagnostic_judgment(diagnostics, summary):
    rows = diagnostics.get("COEFFICIENT_STABILITY", [])
    lines = []
    audio = {}
    for dataset in ("IEMOCAP", "MELD"):
        block = [r for r in rows if r.get("dataset") == dataset and r.get("method") == "A_d_audio"
                 and isinstance(r.get("seed"), (int, np.integer)) and r.get("feature") == "d_audio"]
        if block:
            audio[dataset] = float(np.mean([r["coefficient_mean"] for r in block]))
    meld_audio = [r for r in rows if r.get("dataset") == "MELD" and r.get("method") == "A_d_audio"
                  and r.get("cohort", "common") == "common" and r.get("feature") == "d_audio"
                  and isinstance(r.get("seed"), (int, np.integer))]
    meld_assoc = [r for r in diagnostics.get("FEATURE_ASSOCIATION", []) if r.get("dataset") == "MELD" and r.get("feature") == "d_audio"]
    if meld_audio and meld_assoc:
        n_positive = sum(_finite(r.get("partial_pearson_controlling_logit_c0")) and r["partial_pearson_controlling_logit_c0"] > 0 for r in meld_assoc)
        folds = sum(r.get("n_folds", 0) for r in meld_audio)
        positive = round(sum(r.get("n_folds", 0) * r.get("positive_fraction", 0.) for r in meld_audio))
        lines.append(f"- MELD D_A 在控制 logit(C0) 后的残差相关为正的 Seed 有 {n_positive}/{len(meld_assoc)}，"
                     f"外层系数为正的 Fold 有 {positive}/{folds}；方向稳定不等于 OOF 损失改善稳定。")
    if len(audio) == 2 and audio["IEMOCAP"] * audio["MELD"] < 0:
        lines.append(f"- 音频 D 的校准系数跨数据集反号：IEMOCAP Seed 均值平均 {audio['IEMOCAP']:+.3f}，"
                     f"MELD {audio['MELD']:+.3f}。因此不能假定“变化越大越不可靠”是两库通用规律。")
    for dataset in sorted({r.get("dataset") for r in rows if r.get("dataset")}):
        for method in ("calidist_bidirectional_signed", "calidist_bidirectional_absolute"):
            block = [r for r in rows if r.get("dataset") == dataset and r.get("method") == method
                     and isinstance(r.get("seed"), (int, np.integer)) and r.get("feature") == "lambda"]
            if block:
                means = [r["coefficient_mean"] for r in block]
                positive, negative = sum(v > 1e-12 for v in means), sum(v < -1e-12 for v in means)
                if positive and negative:
                    lines.append(f"- {dataset} {LABELS.get(method, method)} 的 λ 系数 Seed 均值正/负数为 "
                                 f"{positive}/{negative}，方向跨 Seed 不稳定；该 λ 路线不作为已证实改进保留。")
    for dataset in sorted({r.get("dataset") for r in rows if r.get("dataset")}):
        for method, feature in (("D_delta_absolute", "delta_absolute"), ("D_delta_signed", "delta_signed"), ("D_mu", "mu")):
            block = [r for r in rows if r.get("dataset") == dataset and r.get("method") == method
                     and r.get("feature") == feature and isinstance(r.get("seed"), (int, np.integer))]
            if not block:
                continue
            means = [r["coefficient_mean"] for r in block]
            mean, sd = _statistics(means)
            positive, negative = sum(v > 1e-12 for v in means), sum(v < -1e-12 for v in means)
            scheme = LABELS.get(method, method)
            text = (f"- {dataset} {scheme} 的系数 Seed 均值平均±SD 为 {mean:+.3f}±{sd:.3f}，"
                    f"正/负 Seed 为 {positive}/{negative}。")
            if positive and negative:
                text += "方向跨 Seed 不稳定。"
            associations = [r for r in diagnostics.get("FEATURE_ASSOCIATION", []) if r.get("dataset") == dataset and r.get("feature") == "mu"]
            corr, _ = _statistics([r.get("pearson_clean_correct") for r in associations])
            if method == "D_mu" and corr is not None and corr < 0:
                text += f"μ 与 r0 原始 Pearson 相关均值为 {corr:+.3f}；"
                model = next((r for r in summary if r["dataset"] == dataset and r["cohort"] == "common" and r["method"] == method), None)
                if model and not model["descriptive_gain"]:
                    text += "该原始负相关未转化为通过门槛的 OOF 增量，说明 raw 关联不等于增量预测价值。"
            lines.append(text)
    cancellations = [r for r in diagnostics.get("CONDITION_DIAGNOSTICS", []) if r.get("record_type") == "held_modality_contribution_cancellation"]
    for dataset in sorted({r["dataset"] for r in cancellations}):
        block = [r for r in cancellations if r["dataset"] == dataset]
        active = sum(r["n_active"] for r in block)
        value = sum(r["mean_cancellation_fraction"] * r["n_active"] for r in block) / active if active else 0.
        lines.append(f"- {dataset} 六权重留出模态贡献的数值抵消约 {value:.1%}，该描述仅反映有符号贡献相加，不能据此证明抵消有害。")
    raw = [r for r in diagnostics.get("CALIDIST_COMPONENTS", []) if r.get("record_type") == "raw_lambda_distribution"]
    for dataset in sorted({r["dataset"] for r in raw}):
        block = [r for r in raw if r["dataset"] == dataset]
        if block and any(r["max_abs"] > 100 * max(abs(r["median"]), 1e-12) for r in block):
            lines.append(f"- {dataset} 的 λ 极端值至少在一个 Seed/定义中超过典型中位幅度 100 倍，"
                         "结合下列训练 MinMax 分布可见多数常规分数被极值压缩。直接 μ/δ 分量优先作为可解释的探索对象，"
                         "不凭本轮结果重新设计 epsilon、绝对值或截断规则。")
    return lines


def _cross_seed_stability(rows):
    """Describe seed means separately from overlapping outer-fold coefficients."""
    grouped = defaultdict(list)
    for row in rows:
        if isinstance(row.get("seed"), (int, np.integer)):
            grouped[row["dataset"], row.get("cohort", "common"), row["method"], row["feature"]].append(row)
    additions = []
    for (dataset, cohort, method, feature), block in sorted(grouped.items()):
        weights = [r["coefficient_mean"] for r in block]
        mean, sd = _statistics(weights)
        additions.append({"dataset": dataset, "cohort": cohort, "seed": "all",
                          "method": method, "feature": feature,
                          "record_type": "across_seed_means", "n_seed_means": len(block),
                          "coefficient_mean": mean, "coefficient_sd": sd,
                          "coefficient_min": min(weights), "coefficient_max": max(weights),
                          "positive_fraction": sum(v > 1e-12 for v in weights) / len(weights),
                          "negative_fraction": sum(v < -1e-12 for v in weights) / len(weights),
                          "near_zero_fraction": sum(abs(v) <= 1e-12 for v in weights) / len(weights),
                          "dominant_sign_fraction": max(sum(v > 1e-12 for v in weights), sum(v < -1e-12 for v in weights)) / len(weights),
                          "mean_within_seed_fold_sd": float(np.mean([r["coefficient_sd"] for r in block])),
                          "replication_unit": "seed_mean_shared_dialogues_descriptive",
                          "human_review_status": REVIEW})
    return additions


def _diagnostic_sections(diagnostics, summary):
    lines = []
    associations = diagnostics.get("FEATURE_ASSOCIATION", [])
    if any("partial_pearson_controlling_logit_c0" in r for r in associations):
        lines += ["### 行为关联方向与控制 C0 后的剩余关联",
                  "| 数据集 | 特征 | Pearson vs r0 均值±SD | 控制 logit(C0) 后均值±SD | 控制后正/负 Seed |",
                  "| --- | --- | ---: | ---: | ---: |"]
        grouped = defaultdict(list)
        for row in associations:
            if "partial_pearson_controlling_logit_c0" in row:
                grouped[row["dataset"], row["feature"]].append(row)
        for (dataset, feature), rows in sorted(grouped.items()):
            raw = _statistics([r.get("pearson_clean_correct") for r in rows])
            values = [r.get("partial_pearson_controlling_logit_c0") for r in rows]
            part = _statistics(values)
            lines.append(f"| {dataset} | {feature} | {_number(raw[0], 3)} ± {_number(raw[1], 3)} | "
                         f"{_number(part[0], 3)} ± {_number(part[1], 3)} | "
                         f"{sum(_finite(v) and v > 0 for v in values)}/{sum(_finite(v) and v < 0 for v in values)} |")
        lines.append("正相关表示行为量越高、Clean 正确性越高；负相关相反。固定 logit(C0) 的系数是预测残差方向，"
                     "此线性残差相关不足以证明条件独立信息。本轮估计的是固定 logit(C0) 系数为 1 的校准族内增量预测价值，不能据此证明数学条件独立；行为量也可能补偿 C0 校准曲线的失配。")
    conditions = diagnostics.get("CONDITION_DIAGNOSTICS", [])
    correlations = [r for r in conditions if r.get("record_type") == "feature_correlation"]
    if correlations:
        lines += ["### JS/D 冗余与组合互补性", "| 数据集 | 模态 | JS-D Pearson 均值±SD |",
                  "| --- | --- | ---: |"]
        comparisons = []
        for dataset in sorted({r["dataset"] for r in correlations}):
            for mode in ("text", "audio", "visual"):
                block = [r for r in correlations if r["dataset"] == dataset and
                         {r["feature"], r["other_feature"]} == {f"js_{mode}", f"d_{mode}"}]
                values = _statistics([r.get("pearson") for r in block])
                lines.append(f"| {dataset} | {mode} | {_number(values[0], 3)} ± {_number(values[1], 3)} |")
            lookup = {r["method"]: r for r in summary if r["dataset"] == dataset and r["cohort"] == "common"}
            full = lookup.get("proposed_six_weight")
            if full:
                for method in ("C_js_only", "C_d_only"):
                    compared = lookup.get(method)
                    if compared and all(_finite(r.get(k + "_mean")) for r in (full, compared) for k in ("brier", "nll")):
                        comparisons.append(f"- {dataset} JS+D 相对 {LABELS.get(method, method)}："
                                     f"Δ Brier={_number(full['brier_mean'] - compared['brier_mean'])}，"
                                     f"Δ NLL={_number(full['nll_mean'] - compared['nll_mean'])}。")
        lines.extend(comparisons)
        lines.append("同模态 JS-D 的强相关提示可预测成分重叠；联合方案两项损失均低于单族只是互补性的描述性线索，"
                     "并不构成独立贡献的统计证明。")
    cancellation = [r for r in conditions if r.get("record_type") == "held_modality_contribution_cancellation"]
    if cancellation:
        lines += ["### 留出折中的模态贡献抵消", "| 数据集 | 模型 | 相反符号模态样本比例 | 活跃样本贡献抵消比例 |",
                  "| --- | --- | ---: | ---: |"]
        grouped = defaultdict(list)
        for row in cancellation:
            grouped[row["dataset"], row["method"]].append(row)
        for (dataset, method), rows in sorted(grouped.items()):
            n = sum(r["n_holdout"] for r in rows)
            active = sum(r["n_active"] for r in rows)
            opposite = sum(r["opposite_signed_modality_fraction"] * r["n_holdout"] for r in rows) / n
            cancel = sum(r["mean_cancellation_fraction"] * r["n_active"] for r in rows) / active if active else 0.
            lines.append(f"| {dataset} | {LABELS.get(method, method)} | {opposite:.2%} | {cancel:.2%} |")
        lines.append("抵消比例定义为 `1−|三模态贡献之和|/三模态贡献绝对值之和`，仅在贡献非零样本上平均。"
                     "数值抵消的存在不意味着预测信息有害，必须结合组合模型的 OOF 损失判断。")
    stability = [r for r in diagnostics.get("COEFFICIENT_STABILITY", []) if r.get("record_type") == "across_seed_means"]
    if stability:
        lines += ["### 系数 Fold 与 Seed 稳定性", "| 数据集 | 队列 | 模型 | 特征 | Seed 均值±SD | Fold 内 SD 均值 | Seed 主导符号比例 |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: |"]
        for r in sorted(stability, key=lambda r: (r["dataset"], r.get("cohort", "common"), _method_order(r), r["feature"])):
            lines.append(f"| {r['dataset']} | {r.get('cohort', 'common')} | {LABELS.get(r['method'], r['method'])} | {r['feature']} | "
                         f"{_number(r['coefficient_mean'], 3)} ± {_number(r['coefficient_sd'], 3)} | "
                         f"{_number(r['mean_within_seed_fold_sd'], 3)} | {r['dominant_sign_fraction']:.0%} |")
        lines.append("跨 Seed SD 基于每个 Seed 的外层系数均值；Fold 内 SD 基于各 Seed 内重叠训练折。"
                     "系数接近零时，符号比例的解释应结合幅度，不能凭方向稳定就断定增量。")
    components = diagnostics.get("CALIDIST_COMPONENTS", [])
    raw_components = [r for r in components if r.get("record_type") == "raw_component_distribution"]
    if raw_components:
        lines += ["### μ、signed/absolute δ 与零点数值诊断",
                  "| 数据集 | 组成 | 五 Seed 总范围 | 中位数均值 | 负值比例均值 | |值|≤1e−10 比例均值 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        grouped = defaultdict(list)
        for row in raw_components:
            grouped[row["dataset"], row["feature"]].append(row)
        for (dataset, feature), rows in sorted(grouped.items()):
            lines.append(f"| {dataset} | {feature} | [{min(r['minimum'] for r in rows):.5g}, {max(r['maximum'] for r in rows):.5g}] | "
                         f"{np.mean([r['median'] for r in rows]):.5g} | {np.mean([r['negative_fraction'] for r in rows]):.2%} | "
                         f"{np.mean([r['near_zero_fraction_eps_1e_minus_10'] for r in rows]):.2%} |")
    raw_lambda = [r for r in components if r.get("record_type") == "raw_lambda_distribution"]
    if raw_lambda:
        lines += ["### λ 极端值、MinMax 分布与外推", "| 数据集 | λ | 原始总范围 | 中位数均值 | Tukey 3IQR 异常比例均值 | 留出超训练范围比例 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        grouped = defaultdict(list)
        for row in raw_lambda:
            grouped[row["dataset"], row["feature"]].append(row)
        for (dataset, feature), rows in sorted(grouped.items()):
            held = [r for r in components if r.get("record_type") == "fold_lambda_distribution" and
                    r.get("normalization_stage") == "held_raw" and r["dataset"] == dataset and r["feature"] == feature]
            n = sum(r["n_holdout"] for r in held)
            outside = sum(r["outside_training_range_fraction"] * r["n_holdout"] for r in held) / n if n else None
            outside_text = f"{outside:.2%}" if outside is not None else "不可估计"
            lines.append(f"| {dataset} | {feature} | [{min(r['minimum'] for r in rows):.5g}, {max(r['maximum'] for r in rows):.5g}] | "
                         f"{np.mean([r['median'] for r in rows]):.5g} | "
                         f"{np.mean([r['tukey_3iqr_outlier_fraction'] for r in rows]):.2%} | {outside_text} |")
        lines += ["| 数据集 | λ | 阶段 | 分布极值范围 | 各折中位数范围 |", "| --- | --- | --- | ---: | ---: |"]
        grouped = defaultdict(list)
        for row in components:
            if row.get("record_type") == "fold_lambda_distribution" and row.get("normalization_stage") in (
                    "training_minmax", "held_minmax_before_clip", "held_minmax_after_clip"):
                grouped[row["dataset"], row["feature"], row["normalization_stage"]].append(row)
        for (dataset, feature, stage), rows in sorted(grouped.items()):
            lines.append(f"| {dataset} | {feature} | {stage} | "
                         f"[{min(r['minimum'] for r in rows):.5g}, {max(r['maximum'] for r in rows):.5g}] | "
                         f"[{min(r['median'] for r in rows):.5g}, {max(r['median'] for r in rows):.5g}] |")
        lines.append("超训练范围比例按留出话语数加权，五 Seed 分别 OOF 后汇总，仅描述外推；归一化范围每折都由训练数据独立确定。"
                     "完整分位数与局部数值敏感度见 CALIDIST_COMPONENTS.csv。")
    return lines



def _verification_sections(manifest):
    verification = manifest.get("verification", {})
    if not verification:
        return []
    lines = ["## 验证与已知缺项"]
    unit = verification.get("full_unit_suite", {})
    if unit:
        lines.append(f"完整活动代码单元测试：{unit.get('passed', '未记录')} passed、"
                     f"{unit.get('failed', '未记录')} failed、{unit.get('skipped', '未记录')} skipped；"
                     f"另有 {unit.get('subtests_passed', '未记录')} 个 subtests 通过。归档实验和报告中的源码副本不重复采集。")
        for skip in unit.get("skips", []):
            lines.append(f"- 跳过项：{skip}。")
        if unit.get("warning"):
            lines.append(f"已有代码告警：`{unit['warning']}`。")
        lines.append("CPU 验证未覆盖 CUDA 专属测试；音频信号模块因既有环境缺少 parselmouth 未执行。"
                     "这些跳过项未记作通过，也不影响本轮只使用签名行为档案的 CPU 校准实验。")
    focused = verification.get("focused_final_regression", {})
    if focused:
        lines.append(f"最终聚焦回归：{focused.get('passed', '未记录')} passed、{focused.get('failed', '未记录')} failed。")
    run = verification.get("run", {})
    if run:
        lines.append(f"实验产物核验：{run.get('completed_metrics', '未记录')} 条模型/Seed 指标、"
                     f"{run.get('anonymous_fold_records', '未记录')} 条匿名折参数；不可估计指标 "
                     f"{run.get('not_estimable_metrics', '未记录')} 条；历史基线重放最大绝对指标差 "
                     f"{run.get('baseline_replay_max_absolute_metric_difference', '未记录')}。"
                     "输入签名、冻结样本队列、报告与代码哈希的核验记录见 [VERIFICATION.json](VERIFICATION.json)。")
    return lines


def render_report(metrics, summary, diagnostics, manifest):
    lines = ["# CMERC Behavioral Reliability：四组统一消融实验", f"`PRIMARY_MODEL=CMERC` · `Validation only` · `{REVIEW}`",
             "本报告预测原始 Clean Top-1 是否正确：`r0 = 1(Clean Top-1 == Ground Truth)`。所有行为量均以该 Clean 正确性为监督，"
             "既有 E1 仅为最终评价对照，不进入任何行为模型特征、选择或拟合。",
             "## 研究判断", *_judgment(summary, metrics), *_diagnostic_judgment(diagnostics, summary),
             "## 实验设计与冻结协议",
             "- A：C0 分别加入一个 JS_T、D_T、JS_A、D_A、JS_V 或 D_V。\n"
             "- B：Text、Audio、Visual 各自加入 JS+D；在覆盖允许时另做各模态完整有效队列，逐一比较自身样本上的 Bias-only。\n"
             "- C：JS-only、D-only、JS+D，与 Bias-only 对照；六权重 JS+D 复用经核验的历史参数和结果。\n"
             "- D：μ-only、δ-signed-only、δ-absolute-only、μ+δ-signed、μ+δ-absolute，直接行为量均采用 "
             "`sigmoid(logit(C0)+b+w·z(X))`。已有双向 λ-signed/λ-absolute 作为独立比值模型直接复用。",
             "外层 Leave-One-Dialogue-Out，内层 3-Fold 按 Dialogue 分组。各数据集 L2 候选沿用冻结实现："
             "IEMOCAP = {0.03, 0.1, 0.3}，MELD = {0.003, 0.01, 0.03}。目标函数为均值 Binary Brier + "
             "0.5×L2×行为权重平方和，偏置不惩罚。标准化和 λ MinMax 均仅训练折拟合。行为缺失不填零。"
             "同一队列各模型共享 Dialogue 分组；类别不足的训练折标记不可估计，不改变分组或损失。",
             "## 样本覆盖与比较边界"]
    for dataset, cohort in sorted({(r["dataset"], r["cohort"]) for r in summary}):
        rows = [r for r in summary if (r["dataset"], r["cohort"]) == (dataset, cohort)]
        coverage = sorted({(r["n_utterances"], r["n_dialogues"]) for r in rows})
        lines.append(f"- {dataset} / {cohort}：" + "、".join(f"每 Seed {n} 条话语 / {d} 个 Dialogue" for n, d in coverage) + "。")
    lines.extend(["主比较冻结共同有效队列应为 IEMOCAP 214/12、MELD 152/69（话语/Dialogue），"
                  "实际签名与样本摘要以 DATA_SOURCE_MANIFEST.json 为准。次级模态队列的绝对指标受样本选择影响，"
                  "不得用于跨队列直接判断模态优劣。次级队列的“完整”指该模态自身 JS/D 均有有效观测，仍按冻结规则对可用 primary 条件等权汇总；并非要求所有物理条件均被接受。不同 Seed 共享 Dialogue，不能作为五个独立统计样本宣称显著性。",
                  "既有 E1 OOF 沿用完整已知标签 Validation 的 LODO 拟合输出（IEMOCAP 646、MELD 1109 条话语），本轮仅截取共同队列的 214/152 条话语评价；行为模型与 Bias-only 在对应共同队列内拟合。E1 与行为模型共享最终评价样本，但训练队列和校准族不同，因此 E1 差距不是纯特征贡献结论。E1 保持既有输出，未重新拟合。",
                  "## 五 Seed 结果", "均值 ± 样本标准差（ddof=1）；Δ 为方法减同 Seed、同队列 Bias-only，Brier/NLL/ECE15 越低越好。"
                  "预设描述性增益要求 Brier、NLL 均值均下降，且各自至少 4/5 Seed 下降。所有五 Seed 必须可估计；缺失不得作为改善。"])
    for dataset, cohort in sorted({(r["dataset"], r["cohort"]) for r in summary}):
        lines += [f"### {dataset} / {cohort}", _table([r for r in summary if (r["dataset"], r["cohort"]) == (dataset, cohort)])]
    lines += ["## 每 Seed 配对改善", "完整五指标和差值见 PER_SEED_METRICS.csv；下表列出全部新增消融的 Brier/NLL 差值，负值为改善。",
              "| 数据集 | 队列 | 模型 | Seed | Δ Brier | Δ NLL | 状态 |", "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for r in sorted(metrics, key=lambda r: (r["dataset"], r["cohort"], _method_order(r), r["seed"])):
        if r["method"].startswith(("A_", "B_", "C_", "D_")):
            lines.append(f"| {r['dataset']} | {r['cohort']} | {LABELS.get(r['method'], r['method'])} | {r['seed']} | "
                         f"{_number(r['delta_brier_vs_bias'])} | {_number(r['delta_nll_vs_bias'])} | {r.get('status', 'OK')} |")
    lines += ["## JS/D 与 μ/δ/λ 的区别",
              "JS 是 Clean 与 Corrupted 全分布的 Jensen–Shannon 差异；D 是 Clean 预测类概率的有符号下降，"
              "D<0 表示干扰后该类概率上升。μ 是条件内 `mean(flip × Corrupted top1 confidence)`；"
              "δ 是 `C0 − mean(Corrupted top1 confidence)`，δ 与 D 的被比较概率不同，不能替换。"
              "先按各固定条件的实际 K 汇总，再按冻结规则汇总模态与三模态。δ-absolute 使用汇总 δ 的绝对值，"
              "不改为逐变体绝对变化平均。",
              "原始比值分数严格为 `λ_signed=(1−μ)/(δ+1e−10)` 和 `λ_absolute=(1−μ)/(|δ|+1e−10)`。"
              "直接 μ、δ 模型不属于该 λ 公式。原 CaliDist 用训练折 MinMax×10 后的 λ 乘性缩减 C0；"
              "双向 CaliDist 以训练标准化 λ 对 Clean logit 作有符号修正。直接 μ+δ 与这两类模型分别报告。",
              "## 关联、冗余、抵消与稳定性",
              "FEATURE_ASSOCIATION.csv 给出各行为量与 Clean 正确性的原始 Pearson/Spearman 方向及控制 logit(C0) 的残差相关。"
              "控制 C0 后相关仍然是线性描述，本轮证据限于固定 logit(C0) 系数为 1 的校准族内增量预测价值；行为量可能补偿 C0 校准曲线的失配，不能据相关或配对损失证明数学条件独立或因果贡献。",
              "CONDITION_DIAGNOSTICS.csv 保存 JS/D 成对相关、模态间相关、各条件覆盖与可计算的贡献抵消诊断。"
              "高度相关提示冗余；组合相对单项或同模态模型没有稳定改善时，不能自动声称互补。正负贡献同时出现也不等于有害抵消，"
              "应结合留出损失与 Fold/Seed 方向。COEFFICIENT_STABILITY.csv 保存系数范围、离散度和符号比例；"
              "系数方向针对标准化特征、在固定 Clean logit 之后解释。Fold 之间训练样本重叠，因此不把 Fold 数量当成独立样本。",
              "CALIDIST_COMPONENTS.csv 检查 μ、δ 负值与近零比例、λ 原始极值与分位数、训练 MinMax 前后分布、"
              "留出分数超出训练范围和裁剪比例。δ 接近零或 signed δ 接近 −epsilon 时分母可能使 λ 极端；"
              "训练极值可压缩多数样本的 MinMax 变化。所有诊断复用既定 epsilon 和 signed/absolute 定义，未为获得好结果改变公式。",
              *_diagnostic_sections(diagnostics, summary),
              "## 研究建议与限制",
              "优先保留达到双损失与 4/5 Seed 门槛、行为维数少且 Fold/Seed 系数方向稳定的方案。若多维组合未优于对应一维或模态模型，"
              "应优先保留简化方案，后续在预先冻结的独立 Validation 方案复核。若 λ 比值明显受极端值与裁剪驱动，"
              "先研究直接 μ/δ 组成的信息量和物理含义，再决定是否保留比值；本轮不据结果临时改变公式或协议。",
              "本轮只估计冻结 CMERC 在这两个 Validation 小队列上的 Clean 正确性。未训练 CMERC，未生成干扰或重新提取特征，"
              "未访问 Test。小样本、模态覆盖选择、训练折重叠以及多方案描述性筛选限制结论外推。"
              f"所有结论保留 `{REVIEW}`，不宣称统计显著性或性能因果提升。",
              *_verification_sections(manifest),
              "## 可追溯产物",
              "[模型汇总](MODEL_ABLATIONS.csv) · [逐 Seed](PER_SEED_METRICS.csv) · [特征关联](FEATURE_ASSOCIATION.csv) · "
              "[条件诊断](CONDITION_DIAGNOSTICS.csv) · [系数稳定性](COEFFICIENT_STABILITY.csv) · "
              "[CaliDist 组成](CALIDIST_COMPONENTS.csv) · [匿名折参数](FOLD_PARAMETERS.json) · "
              "[数据来源](DATA_SOURCE_MANIFEST.json) · [SHA-256](SHA256_MANIFEST.json)"]
    failures = [r for r in metrics if r.get("status", "OK") != "OK"]
    if failures:
        lines += ["## 不可估计项", "以下项不计入通过门槛；详见逐 Seed 表和折参数记录："]
        lines += [f"- {r['dataset']} / {r['cohort']} / {r['seed']} / {r['method']}：{r.get('reason', r.get('status'))}" for r in failures]
    rendered = "\n\n".join(lines)
    # Markdown table rows must be contiguous; paragraphs retain blank separation.
    return re.sub(r"(?m)(^\|[^\n]*)\n\n(?=\|)", r"\1\n", rendered) + "\n"


def publish(output, metrics, folds, diagnostics, manifest):
    """Write public aggregate evidence and a repo-relative SHA-256 inventory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    diagnostics = {k: list(v) for k, v in diagnostics.items()}
    stability = diagnostics.setdefault("COEFFICIENT_STABILITY", [])
    stability.extend(_cross_seed_stability(stability))
    metrics, summary = aggregate(metrics)
    write_csv(output / "MODEL_ABLATIONS.csv", summary)
    write_csv(output / "PER_SEED_METRICS.csv", metrics)
    for stem in ("FEATURE_ASSOCIATION", "CONDITION_DIAGNOSTICS", "COEFFICIENT_STABILITY", "CALIDIST_COMPONENTS"):
        write_csv(output / f"{stem}.csv", diagnostics.get(stem, []))
    dump_json(output / "FOLD_PARAMETERS.json", {"human_review_status": REVIEW, "folds": folds})
    (output / "FINAL_REPORT.md").write_text(render_report(metrics, summary, diagnostics, manifest), encoding="utf-8")
    manifest = {**manifest, "human_review_status": REVIEW,
                "report_output_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())
                                          if p.is_file() and p.name not in ("DATA_SOURCE_MANIFEST.json", "SHA256_MANIFEST.json")}}
    dump_json(output / "DATA_SOURCE_MANIFEST.json", manifest)
    repo = Path(__file__).resolve().parents[1]
    artifacts = sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256_MANIFEST.json")
    artifacts.extend(sorted(Path(__file__).parent.glob("*.py")))
    artifacts.extend(sorted(Path(__file__).parent.glob("README.md")))
    files = {}
    for path in artifacts:
        try:
            key = str(path.resolve().relative_to(repo))
        except ValueError:
            key = str(path.resolve())
        files[key] = sha256(path.read_bytes()).hexdigest()
    dump_json(output / "SHA256_MANIFEST.json", {"algorithm": "sha256", "files": files})
    return summary
