"""Validation-only summaries of complete Clean/Corrupted probability responses."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import statistics

import numpy as np


CONDITIONS = ("mild", "strong", "random_mild", "random_strong")
SEEDS = tuple(range(20261203, 20261208))
CLASSES = {"IEMOCAP": 6, "MELD": 7}
MODELS = {"m3net": "M³Net", "cmerc": "CMERC"}
JS_CHANGE = 0.01
CONFIDENCE_STABLE = 0.01
FLOAT_TOLERANCE = 1e-12
CATEGORIES = (
    "same_top1_js_change",
    "flip_confidence_up",
    "flip_confidence_down",
    "flip_confidence_tied",
    "same_top1_stable_confidence",
    "same_top1_other",
)
BEHAVIOR = (
    "mu", "delta", "flip_rate", "js_divergence", "original_class_probability_drop",
    "entropy_change", "margin_change", "confidence_change", "correctness_change",
)
RISK_SCORES = {
    "negative_raw_confidence": ("raw_confidence", -1),
    "mu": ("mu", 1),
    "delta": ("delta", 1),
    "js_divergence": ("js_divergence", 1),
    "original_class_probability_drop": ("original_class_probability_drop", 1),
    "entropy_change": ("entropy_change", 1),
    "negative_margin_change": ("margin_change", -1),
}


def probability_vector(values):
    p = np.asarray(values, dtype=np.float64)
    if (p.ndim != 1 or p.size < 2 or not np.isfinite(p).all() or
            np.any((p < 0) | (p > 1)) or abs(float(p.sum()) - 1.) > 2e-6):
        raise ValueError("Expected a finite, normalized Softmax vector")
    return p


def entropy(p):
    nonzero = p[p > 0]
    return float(-np.dot(nonzero, np.log(nonzero)))


def point_metrics(p, original_class, label):
    top1 = int(p.argmax())
    top2_value = np.partition(p, -2)[-2]
    return {
        "top1": top1,
        "confidence": float(p[top1]),
        "original_class_probability": float(p[original_class]),
        "margin": float(p[top1] - top2_value),
        "correct": top1 == label,
        "entropy": entropy(p / p.sum()),
    }


def response(clean_probs, corrupted_probs, label):
    """Return scalar responses while the caller keeps the complete raw vectors."""
    p, q = probability_vector(clean_probs), probability_vector(corrupted_probs)
    if p.shape != q.shape or not 0 <= label < p.size:
        raise ValueError("Clean/Corrupted class order, size or true label invalid")
    y0 = int(p.argmax())
    clean, edited = point_metrics(p, y0, label), point_metrics(q, y0, label)
    flip = edited["top1"] != y0
    confidence_change = edited["confidence"] - clean["confidence"]
    midpoint = (p / p.sum() + q / q.sum()) / 2
    js = max(0., entropy(midpoint) - (clean["entropy"] + edited["entropy"]) / 2)
    if flip:
        if confidence_change > FLOAT_TOLERANCE:
            category = "flip_confidence_up"
        elif confidence_change < -FLOAT_TOLERANCE:
            category = "flip_confidence_down"
        else:
            category = "flip_confidence_tied"
    elif js >= JS_CHANGE:
        category = "same_top1_js_change"
    elif abs(confidence_change) <= CONFIDENCE_STABLE:
        category = "same_top1_stable_confidence"
    else:
        category = "same_top1_other"
    return {
        "clean": clean, "corrupted": edited, "flip": flip,
        "confidence_change": confidence_change, "js_divergence": js,
        "original_class_probability_drop": clean["original_class_probability"] - edited["original_class_probability"],
        "entropy_change": edited["entropy"] - clean["entropy"],
        "margin_change": edited["margin"] - clean["margin"],
        "response_category": category,
    }


def load_responses(path):
    """Read private JSONL and reject duplicates within a condition or changed Clean baselines."""
    rows, seen, baselines, edited_vectors = [], set(), {}, {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("role", row.get("split", "validation")) != "validation":
                raise ValueError("The Pilot accepts Validation records only")
            dataset, model, seed = row["dataset"].upper(), row["model"].lower(), int(row["seed"])
            condition, version = row["condition"].lower(), str(row["version_id"])
            if dataset not in CLASSES or model not in MODELS or seed not in SEEDS or condition not in CONDITIONS:
                raise ValueError("Unknown Pilot dataset, model, seed or condition")
            key = (dataset, model, seed, str(row["dialogue_id"]), str(row["utterance_id"]))
            physical_key = (*key, version)
            event_key = (*key, condition, version, row.get("paired_version_id") if condition.startswith("random_") else None)
            if event_key in seen:
                raise ValueError("Duplicate version within a Pilot condition")
            seen.add(event_key)
            if not row.get("valid", True):
                continue
            if not isinstance(row["label"], int) or isinstance(row["label"], bool):
                raise ValueError("Known integer label required for the Pilot")
            detail = response(row["clean_probs"], row["corrupted_probs"], row["label"])
            edited = tuple(row["corrupted_probs"])
            if edited_vectors.setdefault(physical_key, edited) != edited:
                raise ValueError("Physical version alias points to different predictions")
            if len(row["clean_probs"]) != CLASSES[dataset]:
                raise ValueError("Incorrect class dimension for the dataset")
            baseline = (tuple(row["clean_probs"]), row["label"], row.get("clean_e1"))
            if baselines.setdefault(key, baseline) != baseline:
                raise ValueError("All conditions must share one frozen Clean response")
            e1 = (row.get("clean_e1"), row.get("corrupted_e1"))
            if any(v is not None for v in e1) and not all(
                    isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in e1):
                raise ValueError("Malformed frozen E1 probability")
            rows.append({
                "key": key, "condition": condition, "version_id": version,
                "paired_version_id": row.get("paired_version_id"), "matched_bpe": row.get("matched_bpe"),
                "clean_e1": e1[0], "corrupted_e1": e1[1], **detail,
            })
    if not rows:
        raise ValueError("No valid Validation predictions")
    return rows


def summarize_utterance(rows):
    """Thin each utterance's distinct K equally before any across-utterance average."""
    head = rows[0]
    c = head["clean"]["confidence"]
    edited_mean = statistics.mean(r["corrupted"]["confidence"] for r in rows)
    out = {
        "key": head["key"], "condition": head["condition"], "k": len(rows),
        "raw_confidence": c, "clean_correct": head["clean"]["correct"],
        "edited_correctness_rate": statistics.mean(r["corrupted"]["correct"] for r in rows),
        "mu": statistics.mean(r["flip"] * r["corrupted"]["confidence"] for r in rows),
        "delta": abs(c - edited_mean), "flip_rate": statistics.mean(r["flip"] for r in rows),
        "correctness_change": statistics.mean(int(r["corrupted"]["correct"]) - int(r["clean"]["correct"]) for r in rows),
    }
    for metric in ("js_divergence", "original_class_probability_drop", "entropy_change", "margin_change", "confidence_change"):
        out[metric] = statistics.mean(r[metric] for r in rows)
    for category in CATEGORIES:
        out[category] = statistics.mean(r["response_category"] == category for r in rows)
    out["same_top1_js_change_with_stable_confidence"] = statistics.mean(
        r["response_category"] == "same_top1_js_change" and abs(r["confidence_change"]) <= CONFIDENCE_STABLE
        for r in rows
    )
    if all(r["clean_e1"] is not None for r in rows):
        out["e1_confidence_change"] = statistics.mean(r["corrupted_e1"] - r["clean_e1"] for r in rows)
    return out


def by_utterance(rows):
    grouped = defaultdict(list)
    for row in rows:
        group = grouped[(*row["key"], row["condition"])]
        if all(old["version_id"] != row["version_id"] for old in group):
            group.append(row)
    return [summarize_utterance(group) for group in grouped.values()]


def condition_summaries(utterances):
    groups = defaultdict(list)
    for row in utterances:
        key = (*row["key"][:3], row["condition"])
        groups[(*key, "all")].append(row)
        groups[(*key, "correct" if row["clean_correct"] else "error")].append(row)
    per_seed = []
    outcomes = (*CATEGORIES, "same_top1_js_change_with_stable_confidence")
    for key, group in sorted(groups.items()):
        metadata = dict(zip(("dataset", "model", "seed", "condition", "clean_status"), key, strict=True))
        for metric in (*BEHAVIOR, *outcomes, "k", "raw_confidence", "clean_correct", "edited_correctness_rate",
                       "e1_confidence_change"):
            values = [float(r[metric]) for r in group if metric in r]
            if not values:
                continue
            per_seed.append({
                **metadata, "metric": metric, "utterances": len(values),
                "dialogues": len({r["key"][3] for r in group}),
                "valid_versions": sum(r["k"] for r in group),
                "mean": statistics.mean(values), "median": statistics.median(values),
                "p10": np.quantile(values, .1).item(), "p90": np.quantile(values, .9).item(),
            })
    return per_seed


def across_seeds(rows, key_fields, count_fields=("utterances",), value_field="mean"):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in key_fields)].append(row)
    out = []
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r[value_field] is not None]
        values = [r[value_field] for r in valid]
        out.append({
            **dict(zip(key_fields, key, strict=True)),
            "n_seeds": len(values),
            "mean": statistics.mean(values) if values else None,
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            **{f"min_{field}": min(r[field] for r in valid) if valid else None for field in count_fields},
            **{f"max_{field}": max(r[field] for r in valid) if valid else None for field in count_fields},
            "positive_seeds": sum(value > FLOAT_TOLERANCE for value in values),
            "negative_seeds": sum(value < -FLOAT_TOLERANCE for value in values),
        })
    return out


def contrasts(rows):
    """Compare exact, registered pairs on their common utterance and version cohort."""
    adjective, random_rows = {}, []
    for row in rows:
        if row["condition"].startswith("random_"):
            random_rows.append(row)
        else:
            adjective[(*row["key"], row["condition"], row["version_id"])] = row
    matches = defaultdict(list)
    matched = set()
    for random in random_rows:
        condition = random["condition"].removeprefix("random_")
        paired_id = random["paired_version_id"]
        if paired_id is None:
            raise ValueError("Random controls need their paired adjective version ID")
        pair_key = (*random["key"], condition, str(paired_id))
        if pair_key not in adjective or pair_key in matched:
            raise ValueError("Random control mapping must identify one unique adjective version")
        matched.add(pair_key)
        pair = (adjective[pair_key], random)
        matches[(*random["key"], condition, "all")].append(pair)
        if random["matched_bpe"] is True:
            matches[(*random["key"], condition, "exact_bpe")].append(pair)

    # On common utterances, compare Strong to the mean of their distinct Mild versions.
    adjective_by_utterance = defaultdict(list)
    for row in adjective.values():
        adjective_by_utterance[(*row["key"], row["condition"])].append(row)
    groups = defaultdict(list)
    for key, pairs in matches.items():
        dataset, model, seed, _, _, condition, cohort = key
        lhs, rhs = (summarize_utterance(list(group)) for group in zip(*pairs, strict=True))
        groups[(dataset, model, seed, f"{condition}_minus_random", cohort)].append((lhs, rhs))
    for key, strong in adjective_by_utterance.items():
        if key[-1] != "strong":
            continue
        mild = adjective_by_utterance.get((*key[:-1], "mild"))
        if mild is not None:
            pair = (summarize_utterance(strong), summarize_utterance(mild))
            groups[(*key[:3], "strong_minus_mild", "all")].append(pair)
            if strong[0]["version_id"] not in {r["version_id"] for r in mild}:
                groups[(*key[:3], "strong_minus_mild", "distinct_only")].append(pair)
    out = []
    for key, pairs in sorted(groups.items()):
        metadata = dict(zip(("dataset", "model", "seed", "comparison", "cohort"), key, strict=True))
        for metric in BEHAVIOR:
            offsets = [a[metric] - b[metric] for a, b in pairs]
            out.append({
                **metadata, "metric": metric, "utterances": len(pairs),
                "left_valid_versions": sum(a["k"] for a, _ in pairs),
                "right_valid_versions": sum(b["k"] for _, b in pairs),
                "mean": statistics.mean(offsets),
            })
    return out


def concordance(correct, risk, confidence, within_bin=False):
    """Descriptive probability that an error has larger risk than a correct prediction."""
    correct = np.asarray(correct, dtype=bool)
    risk = np.asarray(risk)
    confidence = np.asarray(confidence)
    matrix = risk[~correct, None] - risk[correct]
    same = np.ones(matrix.shape, dtype=bool)
    if within_bin:
        bins = np.searchsorted(np.linspace(.1, 1., 10), confidence, side="left")
        same = bins[~correct, None] == bins[correct]
    n = int(same.sum())
    if not n:
        return None, n
    scores = matrix[same]
    return float(np.mean((scores > FLOAT_TOLERANCE) + .5 * (abs(scores) <= FLOAT_TOLERANCE))), n


def risk_summaries(utterances):
    groups = defaultdict(list)
    for row in utterances:
        groups[(*row["key"][:3], row["condition"])].append(row)
    out = []
    for key, group in sorted(groups.items()):
        metadata = dict(zip(("dataset", "model", "seed", "condition"), key, strict=True))
        confidence = [r["raw_confidence"] for r in group]
        correct = [r["clean_correct"] for r in group]
        for score, (metric, direction) in RISK_SCORES.items():
            risk = [direction * r[metric] for r in group]
            for within in (False, True):
                mean, pairs = concordance(correct, risk, confidence, within)
                out.append({
                    **metadata, "score": score, "scope": "same_0.1_confidence_bin" if within else "all",
                    "utterances": len(group), "correct_utterances": sum(correct),
                    "error_utterances": len(group) - sum(correct), "error_correct_pairs": pairs, "mean": mean,
                })
    return out


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def distribution_svg(rows):
    groups = [(d, m) for d in CLASSES for m in MODELS]
    metric_colors = {"mu": "#1d6f91", "delta": "#ad5726"}
    names = {"mild": "Mild", "strong": "Strong", "random_mild": "Random–Mild", "random_strong": "Random–Strong"}
    values = defaultdict(list)
    for row in rows:
        if row["clean_status"] == "all" and row["metric"] in metric_colors:
            values[(row["dataset"], row["model"], row["condition"], row["metric"])].append(row)
    scale_max = min(1., max(.05, math.ceil(20 * max(r["p90"] for group in values.values() for r in group)) / 20))
    output = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 610" role="img" aria-labelledby="title desc">',
        '<title id="title">Text masking behavior on Validation</title>',
        '<desc id="desc">Median and 10th–90th percentiles of utterance-level mu and delta, equally averaged across seeds.</desc>',
        '<rect width="970" height="610" fill="#fff"/>',
        '<g font-family="system-ui,Arial,sans-serif" fill="#122c42">',
        '<text x="30" y="31" font-size="23" font-weight="650">Adjective masking response on Validation</text>',
        '<text x="30" y="57" font-size="13" fill="#425664">Seed-averaged utterance median and 10th–90th percentiles</text>',
    ]
    for i, (dataset, model) in enumerate(groups):
        panel_x, panel_y = 30 + i % 2 * 470, 105 + i // 2 * 235
        base_x, width = panel_x + 119, 306
        output.append(f'<text x="{panel_x}" y="{panel_y - 10}" font-size="16" font-weight="600">{escape(dataset + " · " + MODELS[model])}</text>')
        for tick in range(6):
            x = base_x + width * tick / 5
            output.append(f'<path d="M{x} {panel_y}v167" stroke="#d9e4ed"/>')
            output.append(f'<text x="{x}" y="{panel_y + 186}" text-anchor="middle" font-size="11">{scale_max*tick/5:.2f}</text>')
        for j, condition in enumerate(CONDITIONS):
            y = panel_y + 22 + 41 * j
            output.append(f'<text x="{panel_x}" y="{y + 4}" font-size="12">{names[condition]}</text>')
            for k, (metric, color) in enumerate(metric_colors.items()):
                cohort = values[dataset, model, condition, metric]
                if not cohort:
                    continue
                lo, mid, hi = [statistics.mean(row[name] for row in cohort) for name in ("p10", "median", "p90")]
                xlo, xmid, xhi = [base_x + width * x / scale_max for x in (lo, mid, hi)]
                yy = y + 11 * k - 6
                output.append(f'<line x1="{xlo:.2f}" y1="{yy}" x2="{xhi:.2f}" y2="{yy}" stroke="{color}" stroke-width="2"/>')
                output.append(f'<circle cx="{xmid:.2f}" cy="{yy}" r="3.3" fill="{color}"/>')
    output.extend([
        '<circle cx="35" cy="574" r="4" fill="#1d6f91"/><text x="45" y="579" font-size="13">Prediction instability μ</text>',
        '<circle cx="259" cy="574" r="4" fill="#ad5726"/><text x="269" y="579" font-size="13">Confidence instability δ</text>',
        '</g></svg>',
    ])
    return "\n".join(output) + "\n"


def format_stat(row, *, pct=False):
    if row is None or row["mean"] is None:
        return "N/A"
    scale = 100 if pct else 1
    precision = 2 if pct else 4
    mean, sd = row["mean"] * scale, row["sample_sd"]
    return f"{mean:.{precision}f}" + (f" ± {sd * scale:.{precision}f}" if sd is not None else "")


def write_report(condition_rows, contrast_rows, risk_rows, rows):
    condition = {
        (r["dataset"], r["model"], r["condition"], r["clean_status"], r["metric"]): r for r in condition_rows
    }
    contrast = {
        (r["dataset"], r["model"], r["comparison"], r["cohort"], r["metric"]): r for r in contrast_rows
    }
    risk = {
        (r["dataset"], r["model"], r["condition"], r["scope"], r["score"]): r for r in risk_rows
    }
    lines = [
        "# 原始文本形容词遮蔽 Pilot",
        "",
        "**正式实验状态为 PENDING_HUMAN_REVIEW。** 本报告汇总 Validation 配对预测。双人审核完成前无法确认标签保持性。"
        "遮蔽谓词形容词或情绪强度线索可能使语义严重减弱，单凭模型翻转无法判断是否引入相反含义。"
        "人工审核表保留在本地。 [数据覆盖与技术核验](VALIDATION_DATA_AND_PROTOCOL.md)",
        "",
        "每条话语先聚合自身独立版本，再对话语等权计算 Seed 均值和分位数。汇总表等权平均五个 Seed，标准差为样本标准差。"
        "相同的 Mild/Strong 输入共享一次推理，逻辑上保留各自的条件，并在强度对照另报排除重复输入的共同子集。"
        "控制使用原话语的匹配版本，另报 BPE 数严格相等的配对。重复的控制文本共享结果，逐版本配对仍保留原始配对关系。",
        "",
        "词级遮蔽及等词数控制借鉴 Cohen 等人的多模态词性遮蔽研究。Prediction Instability（μ）对发生类别翻转的版本累加其新 Top-1 置信度，再除以实际有效 K。"
        "Confidence Instability（δ）是 Clean Top-1 置信度与有效版本 Top-1 置信度均值之差的绝对值。两者均使用原始 Softmax。"
        "原类别概率降幅以 Clean 原类别概率减编辑后对同一类别的概率。熵、margin 和置信度变化均报告编辑后减 Clean。JS 和熵采用自然对数。"
        "固定 E1 映射后的置信度变化单列，保留原始尺度上的 μ 和 δ。 [Cohen et al. (2023)](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2023.1091443/full) · [CaliDist Appendix J.2](https://arxiv.org/html/2606.05799v1#A10.SS2)",
        "",
        "## Mild、Strong 与匹配随机遮蔽",
        "",
        "下表比较各自有效话语队列。强度和遮蔽词类型的直接对照使用后续配对表。",
        "",
        "| 数据集 | 模型 | 条件 | 话语 / Seed | 实际平均 K | 翻转率（%） | μ | δ | JS（nats） | 原类概率降幅 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset in CLASSES:
        for model in MODELS:
            for name in CONDITIONS:
                c = lambda metric: condition.get((dataset, model, name, "all", metric))
                k = c("k")
                if k is not None:
                    lines.append(
                        f"| {dataset} | {MODELS[model]} | {name} | {k['min_utterances']} | {format_stat(k)} | "
                        f"{format_stat(c('flip_rate'), pct=True)} | {format_stat(c('mu'))} | {format_stat(c('delta'))} | "
                        f"{format_stat(c('js_divergence'))} | {format_stat(c('original_class_probability_drop'))} |"
                    )
    lines.extend([
        "", "每项差值先在同一条话语及同一 Seed 上配对。正数表示左侧条件的相应指标更大。"
        "Strong 对比该话语所有不同的 Mild 版本均值，表中排除了只有一个形容词造成的同输入重复。"
        "随机对照每条话语使用成功匹配的同数量编辑；BPE 精确匹配与全部等词数配对分开汇报。",
        "",
        "| 数据集 | 模型 | 左侧减右侧 | 队列 | 匹配话语 / Seed | Δ 翻转率（百分点） | Δ μ | Δ δ | Δ JS | Δ 原类概率降幅 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for dataset in CLASSES:
        for model in MODELS:
            for name in ("strong_minus_mild", "mild_minus_random", "strong_minus_random"):
                cohorts = ("distinct_only",) if name == "strong_minus_mild" else ("all", "exact_bpe")
                for cohort in cohorts:
                    c = lambda metric: contrast.get((dataset, model, name, cohort, metric))
                    f = c("flip_rate")
                    if f is not None:
                        lines.append(
                            f"| {dataset} | {MODELS[model]} | {name} | {cohort} | {f['min_utterances']} | "
                            f"{format_stat(f, pct=True)} | {format_stat(c('mu'))} | {format_stat(c('delta'))} | "
                            f"{format_stat(c('js_divergence'))} | {format_stat(c('original_class_probability_drop'))} |"
                        )

    comparisons = (
        ("strong_minus_mild", "distinct_only", "在不同的配对输入上，Strong 相对 Mild"),
        ("mild_minus_random", "exact_bpe", "在词数和 BPE 数均匹配的配对上，Mild 相对随机控制"),
        ("strong_minus_random", "exact_bpe", "在词数和 BPE 数均匹配的配对上，Strong 相对随机控制"),
    )
    lines.append("")
    for name, cohort, description in comparisons:
        js = [r for r in contrast_rows if r["comparison"] == name and r["cohort"] == cohort
              and r["metric"] == "js_divergence"]
        flips = [r for r in contrast_rows if r["comparison"] == name and r["cohort"] == cohort
                 and r["metric"] == "flip_rate"]
        if not js:
            continue
        js_up = sum(r["mean"] > FLOAT_TOLERANCE for r in js)
        flip_up = sum(r["mean"] > FLOAT_TOLERANCE for r in flips)
        consistent = sum(r["n_seeds"] == r["positive_seeds"] for r in js)
        lines.append(f"- {description}，{js_up}/{len(js)} 个数据集 × 模型组合的平均 JS 更大，"
                     f"其中 {consistent} 个组合的每个 Seed 均为正。"
                     f"平均翻转率更高的组合有 {flip_up}/{len(flips)}。")

    unique = {(row["key"], row["version_id"]): row for row in rows if not row["condition"].startswith("random_")}
    cases = [row for row in unique.values()]
    category_totals = {name: sum(row["response_category"] == name for row in cases) for name in CATEGORIES}
    overlap = sum(row["response_category"] == "same_top1_js_change"
                  and abs(row["confidence_change"]) <= CONFIDENCE_STABLE for row in cases)
    lines.extend([
        "", "## 完整 Softmax 响应", "",
        f"在 {len(cases):,} 个去重的形容词遮蔽预测事件中（同一话语可在不同 Seed、模型及版本重复出现），"
        f"{category_totals['same_top1_js_change']:,} 个保持原类别但 JS ≥ 0.01 nats，"
        f"其中 {overlap:,} 个最大置信度仅变化 1 个百分点以内。"
        f"翻转事件中，{category_totals['flip_confidence_up']:,} 个置信度上升，"
        f"{category_totals['flip_confidence_down']:,} 个下降，{category_totals['flip_confidence_tied']:,} 个持平。"
        f"另有 {category_totals['same_top1_stable_confidence']:,} 个类别保持且置信度变化 ≤ 1 个百分点、JS < 0.01 的事件。"
        "上述阈值预先固定，仅用于描述。",
        "",
        "下表展示形容词遮蔽话语按 Clean 是否正确分组后的 Seed 均值 ± 样本标准差。详情 CSV 含两种强度和控制的指标分位数、类别比例及每组实际样本量。",
        "",
        "| 数据集 | 模型 | 条件 | Clean 预测 | 话语数范围 / Seed | μ | δ | JS | 原类概率降幅 | 熵变化 | Margin 变化 |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for dataset in CLASSES:
        for model in MODELS:
            for name in ("mild", "strong"):
                for status in ("correct", "error"):
                    c = lambda metric: condition.get((dataset, model, name, status, metric))
                    n = c("mu")
                    if n is not None:
                        stats = (format_stat(c(m)) for m in (
                            "mu", "delta", "js_divergence", "original_class_probability_drop", "entropy_change", "margin_change"
                        ))
                        lines.append(
                            f"| {dataset} | {MODELS[model]} | {name} | {status} | {n['min_utterances']}–{n['max_utterances']} | "
                            + " | ".join(stats) + " |"
                        )
    lines.extend([
        "", "## 原始置信度以外的候选信息", "",
        "按同一 Seed、同一 0.1 宽的 Clean 原始置信度区间配对正确与错误话语。"
        "分数为错误话语的风险指标超过正确话语的概率，并列计一半。0.50 代表不区分。"
        "原始置信度基线取负置信度作为错误风险。μ、δ、JS 和原类概率下降取正向风险，熵变化取正向，margin 变化取负向。"
        "近似控制置信度仍可能有区间内剩余差异。各 Seed 共用话语，且正确与错误组的情绪组成可能不同。"
        "这是无拟合的描述性诊断，无显著性或独立增益结论。",
        "",
        "| 数据集 | 模型 | 条件 | −原始置信度 | μ | δ | JS | 原类概率降幅 | 熵变化 | −Margin 变化 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for dataset in CLASSES:
        for model in MODELS:
            for name in ("mild", "strong"):
                fields = [risk.get((dataset, model, name, "same_0.1_confidence_bin", score)) for score in RISK_SCORES]
                if any(fields):
                    lines.append(
                        f"| {dataset} | {MODELS[model]} | {name} | " + " | ".join(format_stat(f) for f in fields) + " |"
                    )
    extras, extra_rates = [], {}
    for score in ("js_divergence", "original_class_probability_drop", "entropy_change", "negative_margin_change"):
        applicable = []
        for (dataset, model, name, scope, field), item in risk.items():
            if scope != "same_0.1_confidence_bin" or name not in ("mild", "strong") or field != score:
                continue
            base = risk.get((dataset, model, name, scope, "negative_raw_confidence"))
            if item["mean"] is not None and base is not None and base["mean"] is not None:
                applicable.append(item["mean"] > base["mean"] + FLOAT_TOLERANCE)
        if applicable:
            extras.append(f"`{score}` {sum(applicable)}/{len(applicable)}")
            extra_rates[score] = sum(applicable) / len(applicable)
    if extras:
        lines.extend(["", "同置信度分箱内，探索性指标的五 Seed 平均区分分数高于负原始置信度的组合数为 "
                      + "、".join(extras) + "。组合以数据集、模型和强度为单位。"])
    if extra_rates.get("original_class_probability_drop", 0) > extra_rates.get("js_divergence", 0):
        lines.extend(["", "按本轮区分诊断，优先单独验证原类概率降幅。把 JS 留作另一个候选，检验其全分布信息是否能复现。"])
    lines.extend([
        "",
        "E2 候选采用简短对照。保留原 μ/δ 作为行为基线，比较额外单一 JS 或原类概率降幅。"
        "JS 针对 Top-1 未变时的全分布移动，原类概率降幅区分原预测得到的支持和翻转后新类的最大概率。"
        "熵和 margin 继续留作解释性诊断。该对照尚需独立数据验证，Pilot 未拟合 E2，也未确定最终组合。",
        "",
        "强度建议是保留 Mild 作为低改动候选，Strong 作为累积影响的诊断。"
        "固定 K=5 的适用性由全量 Validation 覆盖决定。候选不足的话语可按真实 K 报告，或依预登记的覆盖规则排除。"
        "语义风险由两位人工审查员按同一标准确认。 [Validation 覆盖](VALIDATION_ADJECTIVE_COVERAGE.csv) · "
        "[Pilot 有效版本](PILOT_VERSION_COVERAGE.csv)",
        "",
        "[μ、δ 分布图](PILOT_INSTABILITY.svg) · [逐 Seed 与分组分布](PILOT_BEHAVIOR_PER_SEED.csv) · "
        "[五 Seed 汇总](PILOT_BEHAVIOR_SUMMARY.csv) · [配对差值](PILOT_PAIRED_CONTRASTS.csv) · "
        "[正确性区分诊断](PILOT_CORRECTNESS_CONCORDANCE.csv)",
    ])
    return "\n".join(lines) + "\n"


def verify_roster(rows):
    expected = {(dataset, model, seed) for dataset in CLASSES for model in MODELS for seed in SEEDS}
    footprints = defaultdict(set)
    for row in rows:
        footprints[row["key"][:3]].add((*row["key"][3:], row["condition"], row["version_id"],
                                        row["paired_version_id"], row["matched_bpe"]))
    if set(footprints) != expected:
        raise ValueError("Publication requires both frozen models and all five original Seeds for each dataset")
    for dataset in CLASSES:
        signatures = [group for key, group in footprints.items() if key[0] == dataset]
        if len({(event[0], event[1]) for event in signatures[0]}) != 50:
            raise ValueError("The normalized Pilot roster requires 50 paired targets per dataset")
        if any(other != signatures[0] for other in signatures[1:]):
            raise ValueError("Models or Seeds used different Validation utterances, versions or controls")


def run(prediction_path, output_dir, local_dir, *, require_complete=False):
    rows = load_responses(prediction_path)
    if require_complete:
        verify_roster(rows)
    utterances = by_utterance(rows)
    condition_rows = condition_summaries(utterances)
    contrast_rows = contrasts(rows)
    risk_rows = risk_summaries(utterances)
    condition_def = ("dataset", "model", "condition", "clean_status", "metric")
    contrast_def = ("dataset", "model", "comparison", "cohort", "metric")
    risk_def = ("dataset", "model", "condition", "score", "scope")
    condition_summary = across_seeds(condition_rows, condition_def, ("utterances", "valid_versions"))
    contrast_summary = across_seeds(contrast_rows, contrast_def, ("utterances", "left_valid_versions", "right_valid_versions"))
    risk_summary = across_seeds(risk_rows, risk_def, ("utterances", "error_correct_pairs"))
    output_dir, local_dir = Path(output_dir), Path(local_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (local_dir / "utterance_behavior.jsonl").open("x", encoding="utf-8") as stream:
        for row in utterances:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_csv(output_dir / "PILOT_BEHAVIOR_PER_SEED.csv", condition_rows)
    write_csv(output_dir / "PILOT_BEHAVIOR_SUMMARY.csv", condition_summary)
    write_csv(output_dir / "PILOT_PAIRED_CONTRASTS_PER_SEED.csv", contrast_rows)
    write_csv(output_dir / "PILOT_PAIRED_CONTRASTS.csv", contrast_summary)
    write_csv(output_dir / "PILOT_CORRECTNESS_CONCORDANCE_PER_SEED.csv", risk_rows)
    write_csv(output_dir / "PILOT_CORRECTNESS_CONCORDANCE.csv", risk_summary)
    for name, content in (
        ("PILOT_INSTABILITY.svg", distribution_svg(condition_rows)),
        ("PILOT_BEHAVIOR_REPORT.md", write_report(condition_summary, contrast_summary, risk_summary, rows)),
    ):
        with (output_dir / name).open("x", encoding="utf-8") as stream:
            stream.write(content)
    return {"predictions": len(rows), "utterance_conditions": len(utterances)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.predictions, args.output, args.local, require_complete=args.require_complete)))


if __name__ == "__main__":
    main()
