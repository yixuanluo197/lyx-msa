"""Describe signed Validation responses to pixels edited before frozen DenseFace."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, stdev

from audio_pilot.analysis import BASELINE_TOLERANCE, METRICS, Pair, scalar_replay, write_csv
from text_adjective_masking_pilot.analysis import CLASSES, MODELS, SEEDS, response

from .pixels import CONDITIONS


FAMILIES = {"occlusion": CONDITIONS[:3], "blur": CONDITIONS[3:]}
SETTINGS = dict(zip(CONDITIONS, ("10%", "20%", "30%", "σ=1", "σ=2", "σ=3"), strict=True))
CONDITION_METADATA = {
    condition: {"kind": family, "strength": strength, "setting": SETTINGS[condition]}
    for family, ordered in FAMILIES.items()
    for condition, strength in zip(ordered, ("mild", "moderate", "strong"), strict=True)
}
JS_TOLERANCE = 1e-12
JS_SCREEN = 0.001
STABLE_CONFIDENCE = 0.01
EXTRA_METRICS = (
    "no_flip_nonzero_js_rate", "no_flip_js_at_least_0p001_rate",
    "no_flip_at_least_0p001_with_stable_confidence_rate",
)
E1_SHA256 = "0d6b134cd392852a04c6e64ea2f5ba53d3eae3cf46b7e5fffbd908c9dc262e39"
E1_PATH = Path(__file__).resolve().parents[1] / "confidence_calibration/clean_e1/E1_PARAMETERS.json"


def frozen_e1():
    payload = E1_PATH.read_bytes()
    if sha256(payload).hexdigest() != E1_SHA256:
        raise ValueError("Frozen Clean E1 digest changed")
    budget = json.loads(payload)
    if budget["fit_split"] != "validation":
        raise ValueError("Expected the Validation-fitted frozen calibration")
    return budget["calibrators"]


def read_pairs(path, e1=None):
    """Verify the score contract and independently replay metrics from local full vectors."""
    pairs, excluded, seen, clean_refs = [], 0, set(), {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if {row[k] for k in ("role", "split") if k in row} != {"validation"}:
                raise ValueError("Expected explicit Validation provenance on every record")
            dataset, model, seed = row["dataset"].upper(), row["model"].lower(), row["seed"]
            if dataset not in CLASSES or model not in MODELS or type(seed) is not int or seed not in SEEDS:
                raise ValueError("Unexpected dataset, baseline model or visual Seed")
            condition = row["condition"]
            if condition not in CONDITIONS or not isinstance(row["version_id"], str) or not row["version_id"]:
                raise ValueError("Expected a registered physical visual edit")
            utterance = (str(row["dialogue_id"]), str(row["utterance_id"]), int(row["source_utterance_index"]))
            baseline_key = dataset, model, seed, utterance
            row_key = *baseline_key, condition
            if row_key in seen:
                raise ValueError("Repeated target-condition row in a single-version visual pilot")
            seen.add(row_key)
            if not row.get("valid", True):
                excluded += 1
                continue
            label = row["label"]
            p, q = row["clean_probs"], row["corrupted_probs"]
            if (type(label) is not int or len(p) != CLASSES[dataset] or len(q) != CLASSES[dataset]
                    or not 0 <= label < CLASSES[dataset]):
                raise ValueError("Unexpected label or probability class count")
            e0, e1_edit = row["clean_e1"], row["corrupted_e1"]
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in (e0, e1_edit)):
                raise ValueError("Invalid frozen E1 probability")
            detail = response(p, q, label)
            clean, altered = detail["clean"], detail["corrupted"]
            previous, old_e1, old_label, old_top1 = clean_refs.setdefault(
                baseline_key, (p, e0, label, clean["top1"])
            )
            if (label != old_label or clean["top1"] != old_top1 or abs(e0 - old_e1) > BASELINE_TOLERANCE
                    or any(abs(a - b) > BASELINE_TOLERANCE for a, b in zip(p, previous, strict=True))):
                raise ValueError("The same target-condition cohort changed its frozen Clean baseline")
            metrics = scalar_replay(p, q, label)
            reference = {
                **{m: detail[m] for m in METRICS[1:6]},
                "flip_rate": detail["flip"],
                "clean_accuracy": clean["correct"], "corrupted_accuracy": altered["correct"],
                "accuracy_change": int(altered["correct"]) - int(clean["correct"]),
                "clean_confidence": clean["confidence"], "corrupted_confidence": altered["confidence"],
            }
            if any(abs(metrics[k] - v) > 1e-12 for k, v in reference.items()):
                raise ValueError("Independent scalar replay disagrees with the shared response metrics")
            if e1 is not None:
                calibration = e1[f"{dataset}/{model}/{seed}"]
                if row.get("checkpoint_sha256") != calibration["checkpoint_sha256"]:
                    raise ValueError("Predictions and frozen E1 refer to different checkpoints")
                for conf, probability in ((clean["confidence"], e0), (altered["confidence"], e1_edit)):
                    sigmoid = 1 / (1 + math.exp(-calibration["a"] - calibration["b"] * conf))
                    if abs(sigmoid - probability) > 2e-12:
                        raise ValueError("Stored E1 output does not replay with the frozen calibrator")
            js = metrics["js_divergence"]
            no_flip = not metrics["flip_rate"]
            metrics.update(
                clean_probs=tuple(p), corrupted_probs=tuple(q),
                e1_confidence_change=e1_edit - e0,
                no_flip_nonzero_js_rate=float(no_flip and js > JS_TOLERANCE),
                no_flip_js_at_least_0p001_rate=float(no_flip and js >= JS_SCREEN),
                no_flip_at_least_0p001_with_stable_confidence_rate=float(
                    no_flip and js >= JS_SCREEN and abs(metrics["confidence_change"]) <= STABLE_CONFIDENCE
                ),
            )
            pairs.append(Pair(dataset, model, seed, condition, utterance, row["version_id"], metrics))
    if not pairs:
        raise ValueError("No valid Visual Pilot predictions")
    return pairs, excluded


def grouped_runs(pairs, complete=False):
    runs, rosters = defaultdict(lambda: defaultdict(dict)), {}
    for pair in pairs:
        runs[pair.run][pair.condition][pair.utterance_key] = pair
    if complete and set(runs) != set(product(CLASSES, MODELS, SEEDS)):
        raise ValueError("Expected all 20 visual dataset × model × Seed runs")
    for (dataset, _, _), candidates in runs.items():
        eligible = {condition: {k: p.version for k, p in rows.items()} for condition, rows in candidates.items()}
        if rosters.setdefault(dataset, eligible) != eligible:
            raise ValueError("Valid visual target and version rosters differ across models or Seeds")
    return dict(runs)


def common_keys(candidates, conditions):
    if any(condition not in candidates for condition in conditions):
        return set()
    return set.intersection(*(set(candidates[condition]) for condition in conditions))


def measures(rows):
    blocked = [m["js_divergence"] for m in rows if not m["flip_rate"]]
    count = sum(m["no_flip_js_at_least_0p001_rate"] for m in rows)
    return {
        **{k: mean(m[k] for m in rows) for k in (*METRICS, *EXTRA_METRICS)},
        "no_flip_utterances": len(blocked),
        "no_flip_js_mean": mean(blocked) if blocked else None,
        "js_at_least_0p001_among_no_flip": count / len(blocked) if blocked else None,
    }


def summarise(runs):
    by_condition, contrasts, sweeps = [], [], []
    for (dataset, model, seed), candidate in sorted(runs.items()):
        base = {"dataset": dataset, "model": model, "seed": seed}
        overall = common_keys(candidate, CONDITIONS)
        for family, conditions in FAMILIES.items():
            family_keys = common_keys(candidate, conditions)
            for condition in conditions:
                if condition not in candidate:
                    continue
                registry = {"condition": condition, **CONDITION_METADATA[condition]}
                for cohort, keys in (("all_valid", set(candidate[condition])),
                                     ("common_family", family_keys), ("common_all_conditions", overall)):
                    if not keys:
                        continue
                    metrics = measures([candidate[condition][k].metrics for k in sorted(keys)])
                    by_condition.append({**base, **registry, "cohort": cohort, "utterances": len(keys),
                                         "dialogues": len({k[0] for k in keys}), **metrics})
            for left, right in combinations(conditions, 2):
                shared = common_keys(candidate, (left, right))
                if shared:
                    differences = {
                        k: mean(candidate[right][u].metrics[k] - candidate[left][u].metrics[k] for u in sorted(shared))
                        for k in (*METRICS, *EXTRA_METRICS)
                    }
                    contrasts.append({**base, "kind": family, "lighter": left, "stronger": right,
                                      "utterances": len(shared), "dialogues": len({k[0] for k in shared}), **differences})
            if family_keys:
                utterance_responses = [[candidate[c][u].metrics for c in conditions] for u in sorted(family_keys)]
                sweeps.append({
                    **base, "kind": family, "cohort": "common_family", "views": len(conditions),
                    "utterances": len(family_keys), "dialogues": len({u[0] for u in family_keys}),
                    "mu_sweep": mean(mean(m["flip_rate"] * m["corrupted_confidence"] for m in u) for u in utterance_responses),
                    "delta_sweep": mean(abs(u[0]["clean_confidence"] - mean(m["corrupted_confidence"] for m in u))
                                        for u in utterance_responses),
                })
    return by_condition, contrasts, sweeps


def softmax_summary(runs, condition_rows):
    per_seed = []
    for row in condition_rows:
        dataset, model, seed, condition = (row[k] for k in ("dataset", "model", "seed", "condition"))
        run = runs[dataset, model, seed]
        if row["cohort"] == "common_all_conditions":
            keys = common_keys(run, CONDITIONS)
        elif row["cohort"] == "common_family":
            keys = common_keys(run, FAMILIES[row["kind"]])
        else:
            keys = run[condition].keys()
        grouped = [run[condition][k].metrics for k in sorted(keys)]
        metadata = {k: row[k] for k in (
            "dataset", "model", "seed", "condition", "kind", "strength", "setting", "cohort", "utterances", "dialogues"
        )}
        for class_index in range(CLASSES[dataset]):
            clean = mean(u["clean_probs"][class_index] for u in grouped)
            edited = mean(u["corrupted_probs"][class_index] for u in grouped)
            per_seed.append({**metadata, "class_index": class_index, "clean_probability": clean,
                             "corrupted_probability": edited, "probability_change": edited - clean})
    return across_seeds(
        per_seed, ("dataset", "model", "condition", "kind", "strength", "setting", "cohort", "class_index"),
        ("clean_probability", "corrupted_probability", "probability_change"),
    )


def across_seeds(rows, identity, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in identity)].append(row)
    output = []
    for key, group in groups.items():
        head = group[0]
        stat = {**dict(zip(identity, key, strict=True)), "seed_count": len(group),
                "utterances_per_seed": head["utterances"], "dialogues_per_seed": head["dialogues"]}
        for name in metrics:
            observed = [r[name] for r in group if r[name] is not None]
            stat[f"{name}_mean"] = mean(observed) if observed else None
            stat[f"{name}_seed_sd"] = stdev(observed) if len(observed) > 1 else None
            if name in ("no_flip_js_mean", "js_at_least_0p001_among_no_flip"):
                stat[f"{name}_effective_seeds"] = len(observed)
        output.append(stat)
    return output


def format_stats(row, metric, scale=1, digits=5):
    average, spread = row[f"{metric}_mean"], row[f"{metric}_seed_sd"]
    text = f"{average * scale:.{digits}f}" if average is not None else "—"
    if spread is not None:
        text += f" ± {spread * scale:.{digits}f}"
    return text


def display_cohort(rows):
    choice = {}
    for dataset in {r["dataset"] for r in rows}:
        choices = {r["cohort"] for r in rows if r["dataset"] == dataset}
        choice[dataset] = "common_all_conditions" if "common_all_conditions" in choices else "all_valid"
    return [r for r in rows if r["cohort"] == choice[r["dataset"]]], choice


def svg(rows):
    chosen, _ = display_cohort(rows)
    present = [d for d in CLASSES if any(r["dataset"] == d for r in chosen)]
    colors = {"m3net": "#0072b2", "cmerc": "#b65107"}
    width, height = 900, 56 + 286 * len(present)
    output = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        '<title>Paired visual response across strengths</title>',
        '<desc>Jensen–Shannon divergence (natural-log units). Dots and squares show mean across available Seeds, '
        'with Seed sample standard deviation as horizontal bars. Dataset panels use separate scales.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g fill="#23304a" font-family="sans-serif"><text x="24" y="30" font-size="21">Paired visual responses across strengths</text>',
        '<circle cx="560" cy="28" r="4" fill="#0072b2"/><text x="572" y="32" font-size="13">M³Net</text>',
        '<rect x="666" y="24" width="8" height="8" fill="#b65107"/><text x="680" y="32" font-size="13">CMERC</text>',
    ]
    for panel, dataset in enumerate(present):
        top = 60 + panel * 286
        group = [r for r in chosen if r["dataset"] == dataset]
        upper = max(r["js_divergence_mean"] + (r["js_divergence_seed_sd"] or 0) for r in group)
        limit = max(1e-5, upper * 1.12)
        scale = 624 / limit
        cohort = group[0]["cohort"].replace("_", " ")
        output.append(f'<text x="24" y="{top+15}" font-size="15" font-weight="600">{dataset} · {cohort}</text>')
        for i, condition in enumerate(CONDITIONS):
            y = top + 43 + 32 * i
            if i % 2 == 0:
                output.append(f'<rect x="24" y="{y-15}" width="852" height="31" fill="#eef2f7"/>')
            output.append(f'<text x="32" y="{y+5}" font-size="13">{CONDITION_METADATA[condition]["kind"]} {SETTINGS[condition]}</text>')
        for tick in range(5):
            x = 220 + 156 * tick
            output.append(f'<path d="M{x} {top+25} V{top+220}" fill="none" stroke="#c6d0dd"/>'
                          f'<text x="{x}" y="{top+238}" text-anchor="middle" font-size="11">{limit*tick/4:.3g}</text>')
        for row in group:
            model = row["model"]
            y = top + 43 + 32 * CONDITIONS.index(row["condition"]) + (-5 if model == "m3net" else 5)
            avg, sd = row["js_divergence_mean"], row["js_divergence_seed_sd"] or 0
            lower, x, upper = [220 + v * scale for v in (max(0, avg - sd), avg, avg + sd)]
            color = colors[model]
            marker = (f'<circle cx="{x:.2f}" cy="{y}" r="3.8" fill="{color}"/>'
                      if model == "m3net" else f'<rect x="{x-3.5:.2f}" y="{y-3.5:.1f}" width="7" height="7" fill="{color}"/>')
            output.append(f'<path d="M{lower:.2f} {y} H{upper:.2f}" stroke="{color}" stroke-width="1.6"/>{marker}')
        output.append(f'<text x="530" y="{top+258}" font-size="12" text-anchor="middle">JS divergence in nats · mean ± sample SD across Seeds</text>')
    return "\n".join([*output, "</g></svg>", ""])


def report(summary, contrasts, sweeps, pairs, excluded, input_sha, e1_checked):
    lines = [
        "# Validation 视觉配对响应", "",
        f"从私有完整 Softmax 复算 {len(pairs):,} 条配对。输入 SHA-256 为 `{input_sha}`。"
        + (f"另有 {excluded} 条预测记录因无效标记排除。" if excluded else ""), "",
        "Clean 和 Corrupted 使用相同冻结模型。每 Seed 内按话语等权计算，随后取 Seed 均值和样本标准差。"
        "差值为编辑后减 Clean，原类概率下降使用 Clean 对原 Top-1 的概率减去编辑后对该类的概率。"
        "JS 和熵采用自然对数。准确率沿用原始标签作为描述性参照，标签保持性由双人审核确认。"
        + ("E1 两端概率均由冻结逻辑映射独立复核。" if e1_checked else ""), "",
        "## 全部强度共同队列与单条件队列", "",
        "下表优先使用同一数据集全部六个设置共有的话语。可用设置不足或六设置无交集时显示该条件的全部有效话语。"
        "两种口径和每个家族内部的三设置共同队列均保存在汇总表。", "",
        "| 数据集 | 模型 | 设置 | 队列 | 话语 / Seed | 翻转率 % | JS nats | 原类概率下降 pp | 准确率变化 pp | E1 变化 pp |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    display, choice = display_cohort(summary)
    for row in sorted(display, key=lambda r: (r["dataset"], r["model"], CONDITIONS.index(r["condition"]))):
        values = " | ".join(format_stats(row, name, scale, digits) for name, scale, digits in (
            ("flip_rate", 100, 2), ("js_divergence", 1, 6), ("original_class_probability_drop", 100, 2),
            ("accuracy_change", 100, 2), ("e1_confidence_change", 100, 2),
        ))
        cohort = "六设置共同" if choice[row["dataset"]] == "common_all_conditions" else "该设置有效"
        lines.append(f"| {row['dataset']} | {MODELS[row['model']]} | {row['kind']} {row['setting']} | "
                     f"{cohort} | {row['utterances_per_seed']} | {values} |")
    for dataset in choice:
        observed = {r["condition"] for r in summary if r["dataset"] == dataset}
        absent = [k for k in CONDITIONS if k not in observed]
        if absent:
            lines.extend(["", f"{dataset} 无通过的配对条件为 {'、'.join(absent)}。"])
    stable = [r for r in summary if r["cohort"] == "all_valid"]
    unchanged_top1 = sum(not p.metrics["flip_rate"] for p in pairs)
    threshold_hits = sum(p.metrics["no_flip_js_at_least_0p001_rate"] for p in pairs)
    hidden_changes = sum(p.metrics["no_flip_at_least_0p001_with_stable_confidence_rate"] for p in pairs)
    lines.extend(["", "## 保持原 Top-1 时的完整分布变化", "",
                  f"逐话语、条件和模型运行的 {len(pairs):,} 个配对中，{unchanged_top1:,} 个保持原 Top-1。"
                  f"其中 {threshold_hits:,.0f} 个的 JS ≥ 0.001 nats，"
                  f"有 {hidden_changes:,.0f} 个还同时保持最大置信度变化 ≤ 1 个百分点。"
                  "相同话语可出现在不同强度或模型运行中，该计数描述配对结果。", "",
                  "以 JS ≥ 0.001 nats 标记较可见的分布变化，仅作描述。"
                  "条件表的 `no_flip_js_mean` 及 `js_at_least_0p001_among_no_flip` 的分母是未翻转的话语。"
                  "若某 Seed 全部翻转，该 Seed 的条件指标留空并记录有效 Seed 数。"
                  "`no_flip_nonzero_js_rate` 用 JS > 1e-12 的数值容差计数，分母为该条件全部有效话语。"
                  "汇总表同时给出未翻转、JS ≥ 0.001 且最大置信度变化 ≤ 1 个百分点的比例。", "",
                  "| 数据集 | 模型 | 设置 | 未翻转话语 / Seed | 未翻转 JS 均值 nats | 未翻转样本中 JS ≥ 0.001 % |",
                  "| --- | --- | --- | ---: | ---: | ---: |"])
    for row in sorted(stable, key=lambda r: (r["dataset"], r["model"], CONDITIONS.index(r["condition"]))):
        lines.append(f"| {row['dataset']} | {MODELS[row['model']]} | {row['kind']} {row['setting']} | "
                     f"{format_stats(row, 'no_flip_utterances', digits=1)} | "
                     f"{format_stats(row, 'no_flip_js_mean', digits=6)} | "
                     f"{format_stats(row, 'js_at_least_0p001_among_no_flip', 100, 2)} |")
    lines.extend(["", "## 同话语强度配对", "",
                  "表中差值表示同一 Seed、同一批话语上最强减最轻。相邻设置和其余指标见 CSV。", "",
                  "| 数据集 | 模型 | 强度对照 | 话语 / Seed | Δ 翻转率 pp | Δ JS nats | Δ 准确率 pp |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for row in contrasts:
        endpoints = FAMILIES[row["kind"]]
        if row["lighter"] == endpoints[0] and row["stronger"] == endpoints[-1]:
            lines.append(f"| {row['dataset']} | {MODELS[row['model']]} | {row['kind']} "
                         f"{SETTINGS[row['lighter']]} → {SETTINGS[row['stronger']]} | {row['utterances_per_seed']} | "
                         f"{format_stats(row, 'flip_rate', 100, 2)} | {format_stats(row, 'js_divergence', digits=6)} | "
                         f"{format_stats(row, 'accuracy_change', 100, 2)} |")
    lines.extend(["", "## CaliDist 描述性参考", "",
                  "每个固定强度只有一个物理版本（K=1）。将同一话语家族内三种不同强度作为固定异质视图组等权描述，"
                  "共三视图。μ 为翻转指示量与编辑后最大概率乘积的视图平均值。"
                  "δ 为 Clean 最大概率与三视图平均最大概率差的绝对值。先计算每个话语，随后对话语和 Seed 等权。"
                  "这些三视图结果依赖所选强度。", "",
                  "| 数据集 | 模型 | 家族 | 共同话语 / Seed | μ（异质三视图） | δ（异质三视图） |",
                  "| --- | --- | --- | ---: | ---: | ---: |"])
    for row in sweeps:
        lines.append(f"| {row['dataset']} | {MODELS[row['model']]} | {row['kind']} | {row['utterances_per_seed']} | "
                     f"{format_stats(row, 'mu_sweep')} | {format_stats(row, 'delta_sweep')} |")
    if not sweeps:
        lines.extend(["", "无完整三视图共同队列。"])
    lines.extend(["", "逐类 Softmax 表保留 Clean、编辑后与两者之差的 Seed 汇总。"
                  "`class_index` 从零开始，沿用模型原输出顺序。", "",
                  "[逐 Seed 条件表](VISUAL_RESPONSE_PER_SEED.csv) · [条件汇总](VISUAL_RESPONSE_SUMMARY.csv) · "
                  "[强度配对](VISUAL_MATCHED_CONTRASTS.csv) · [逐类 Softmax 汇总](VISUAL_SOFTMAX_CLASS_SUMMARY.csv) · "
                  "[三视图汇总](VISUAL_CALIDIST_SWEEP.csv) · "
                  "[JS 响应图](VISUAL_PAIRED_RESPONSE.svg)", ""])
    return "\n".join(lines)


def run(predictions, output, require_complete=False, verify_e1=False):
    pairs, excluded = read_pairs(predictions, frozen_e1() if verify_e1 else None)
    runs = grouped_runs(pairs, require_complete)
    rows, contrasts, sweeps = summarise(runs)
    summary = across_seeds(rows, ("dataset", "model", "condition", "kind", "strength", "setting", "cohort"),
                           (*METRICS, *EXTRA_METRICS, "no_flip_utterances", "no_flip_js_mean", "js_at_least_0p001_among_no_flip"))
    comparison = across_seeds(contrasts, ("dataset", "model", "kind", "lighter", "stronger"),
                              (*METRICS, *EXTRA_METRICS))
    sweep_summary = across_seeds(sweeps, ("dataset", "model", "kind", "cohort", "views"), ("mu_sweep", "delta_sweep"))
    output.mkdir(parents=True, exist_ok=True)
    for name, values in {
        "VISUAL_RESPONSE_PER_SEED": rows,
        "VISUAL_RESPONSE_SUMMARY": summary,
        "VISUAL_SOFTMAX_CLASS_SUMMARY": softmax_summary(runs, rows),
        "VISUAL_MATCHED_CONTRASTS_PER_SEED": contrasts,
        "VISUAL_MATCHED_CONTRASTS": comparison,
        "VISUAL_CALIDIST_SWEEP_PER_SEED": sweeps,
        "VISUAL_CALIDIST_SWEEP": sweep_summary,
        **{f"{kind.upper()}_STRENGTH_COMPARISON": [r for r in comparison if r["kind"] == kind] for kind in FAMILIES},
    }.items():
        write_csv(output / f"{name}.csv", values)
    source_sha = sha256(predictions.read_bytes()).hexdigest()
    for filename, contents in (
        ("VISUAL_PAIRED_RESPONSE.md", report(summary, comparison, sweep_summary, pairs, excluded, source_sha, verify_e1)),
        ("VISUAL_PAIRED_RESPONSE.svg", svg(summary)),
    ):
        with (output / filename).open("x", encoding="utf-8") as target:
            target.write(contents)
    return summary, comparison, sweep_summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/visual_pilot"))
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--verify-e1", action="store_true")
    args = parser.parse_args()
    run(args.predictions, args.output, args.require_complete, args.verify_e1)


if __name__ == "__main__":
    main()
