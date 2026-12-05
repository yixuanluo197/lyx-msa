"""Aggregate frozen Validation-only Audio Pilot predictions."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import csv
from hashlib import sha256
from html import escape
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, stdev

from text_adjective_masking_pilot.analysis import CLASSES, MODELS, SEEDS, response

from .signal import VARIANTS


FAMILIES = ("pitch", "timbre", "noise")
CONDITIONS = {v["id"]: v for v in VARIANTS}
CONDITION_SEQUENCE = tuple(CONDITIONS)
METRICS = (
    "flip_rate", "confidence_change", "original_class_probability_drop", "js_divergence",
    "entropy_change", "margin_change", "clean_accuracy", "corrupted_accuracy", "accuracy_change",
    "clean_confidence", "corrupted_confidence", "e1_confidence_change",
)
BASELINE_TOLERANCE = 5e-6


@dataclass
class Pair:
    dataset: str
    model: str
    seed: int
    condition: str
    utterance_key: tuple
    version: str
    metrics: dict

    @property
    def run(self):
        return self.dataset, self.model, self.seed


def scalar_replay(p, q, label):
    """Independently derive endpoints and response diagnostics from normalized distributions."""
    a = sorted(range(len(p)), key=p.__getitem__, reverse=True)
    b = sorted(range(len(q)), key=q.__getitem__, reverse=True)
    normalized = [[x / sum(source) for x in source] for source in (p, q)]
    midpoint = [(x + y) / 2 for x, y in zip(*normalized)]
    js = sum(x * math.log(x / m) for values in normalized for x, m in zip(values, midpoint) if x) / 2
    entropies = [-sum(x * math.log(x) for x in values if x) for values in normalized]
    return {
        "flip_rate": float(b[0] != a[0]),
        "confidence_change": q[b[0]] - p[a[0]],
        "original_class_probability_drop": p[a[0]] - q[a[0]],
        "js_divergence": max(0., js),
        "entropy_change": entropies[1] - entropies[0],
        "margin_change": (q[b[0]] - q[b[1]]) - (p[a[0]] - p[a[1]]),
        "clean_accuracy": float(a[0] == label),
        "corrupted_accuracy": float(b[0] == label),
        "accuracy_change": float(b[0] == label) - float(a[0] == label),
        "clean_confidence": p[a[0]],
        "corrupted_confidence": q[b[0]],
    }


def read_pairs(path):
    """Return unique valid single-draw pairs, condition metadata and invalid count."""
    pairs, conditions, baselines, seen = [], {}, {}, set()
    excluded = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            roles = {r[key] for key in ("role", "split") if key in r}
            if roles != {"validation"}:
                raise ValueError("Expected explicit Validation provenance on every record")
            dataset, model, seed = r["dataset"].upper(), r["model"].lower(), int(r["seed"])
            condition, kind = str(r["condition"]), str(r["kind"]).lower()
            if dataset not in CLASSES or model not in MODELS or seed not in SEEDS or kind not in FAMILIES:
                raise ValueError("Unexpected Audio Pilot run or perturbation family")
            if condition not in CONDITIONS or not r["version_id"]:
                raise ValueError("The condition must match a registered physical version")
            spec = CONDITIONS[condition]
            meta = {"condition": condition, "kind": kind, **{k: r[k] for k in ("strength", "direction", "parameter")}}
            if any(meta[k] != spec[k] for k in ("kind", "strength", "direction", "parameter")):
                raise ValueError("Prediction condition does not match the registered signal setting")
            conditions[condition] = meta
            utterance_key = (str(r["dialogue_id"]), str(r["utterance_id"]), int(r["source_utterance_index"]))
            key = dataset, model, seed, utterance_key
            if (*key, condition) in seen:
                raise ValueError("Repeated target-condition row in a single-draw pilot")
            seen.add((*key, condition))
            if not r.get("valid", True):
                excluded += 1
                continue
            label, p, q = r["label"], r["clean_probs"], r["corrupted_probs"]
            if (type(label) is not int or len(p) != CLASSES[dataset] or len(q) != CLASSES[dataset]
                    or not 0 <= label < CLASSES[dataset]):
                raise ValueError("Unexpected label or probability class count")
            e1, altered_e1 = r["clean_e1"], r["corrupted_e1"]
            if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in (e1, altered_e1)):
                raise ValueError("Invalid frozen E1 probability")
            detail = response(p, q, label)
            previous, previous_label, previous_e1, previous_top1 = baselines.setdefault(
                key, (p, label, e1, detail["clean"]["top1"])
            )
            if (previous_label != label or previous_top1 != detail["clean"]["top1"]
                    or any(abs(a - b) > BASELINE_TOLERANCE for a, b in zip(previous, p))
                    or abs(previous_e1 - e1) > BASELINE_TOLERANCE):
                raise ValueError("Conditions do not share the same frozen Clean response")
            metrics = scalar_replay(p, q, label)
            audit = {
                "flip_rate": detail["flip"],
                **{m: detail[m] for m in METRICS[1:6]},
                "clean_accuracy": detail["clean"]["correct"],
                "corrupted_accuracy": detail["corrupted"]["correct"],
                "accuracy_change": int(detail["corrupted"]["correct"]) - int(detail["clean"]["correct"]),
                "clean_confidence": detail["clean"]["confidence"],
                "corrupted_confidence": detail["corrupted"]["confidence"],
            }
            if any(abs(metrics[k] - v) > 1e-12 for k, v in audit.items()):
                raise ValueError("Independent scalar replay disagrees with shared response")
            metrics["e1_confidence_change"] = altered_e1 - e1
            pairs.append(Pair(dataset, model, seed, condition, utterance_key, str(r["version_id"]), metrics))
    if not pairs:
        raise ValueError("No valid Audio Pilot predictions")
    return pairs, conditions, excluded


def grouped_runs(pairs, complete=False):
    runs = defaultdict(lambda: defaultdict(dict))
    for pair in pairs:
        runs[pair.run][pair.condition][pair.utterance_key] = pair
    roster = set(product(CLASSES, MODELS, SEEDS))
    if complete and set(runs) != roster:
        raise ValueError("Expected all 20 dataset × model × Seed runs")
    dataset_rosters = {}
    for (dataset, _, _), candidates in runs.items():
        eligible = {condition: {key: p.version for key, p in rows.items()} for condition, rows in candidates.items()}
        if dataset_rosters.setdefault(dataset, eligible) != eligible:
            raise ValueError("Valid utterance and version rosters differ across models or Seeds")
    return dict(runs)


def summarise_conditions(runs, conditions):
    records = []
    for (dataset, model, seed), candidates in sorted(runs.items()):
        common = set.intersection(*(set(rows) for rows in candidates.values()))
        for condition, candidates_by_key in candidates.items():
            for cohort, keys in (("all_valid", set(candidates_by_key)), ("common_all_conditions", common)):
                if not keys:
                    continue
                measurements = [candidates_by_key[k].metrics for k in sorted(keys)]
                records.append({
                    "dataset": dataset, "model": model, "seed": seed, **conditions[condition],
                    "cohort": cohort, "utterances": len(keys), "dialogues": len({k[0] for k in keys}),
                    **{m: mean(row[m] for row in measurements) for m in METRICS},
                })
    return records


def condition_order(condition):
    return CONDITION_SEQUENCE.index(condition)


def summarise_contrasts(runs, conditions):
    records = []
    for (dataset, model, seed), candidates in sorted(runs.items()):
        ordered = sorted(candidates, key=condition_order)
        for left, right in combinations(ordered, 2):
            a, b = conditions[left], conditions[right]
            if a["kind"] != b["kind"] or (a["direction"] != b["direction"] and a["strength"] != b["strength"]):
                continue
            rows_left, rows_right = candidates[left], candidates[right]
            keys = sorted(rows_left.keys() & rows_right.keys())
            if keys:
                records.append({
                    "dataset": dataset, "model": model, "seed": seed, "kind": a["kind"],
                    "condition_left": left, "condition_right": right,
                    "utterances": len(keys), "dialogues": len({k[0] for k in keys}),
                    **{m: mean(rows_right[k].metrics[m] - rows_left[k].metrics[m] for k in keys) for m in METRICS},
                })
    return records


def across_seeds(records, identity):
    by_group = defaultdict(list)
    for row in records:
        by_group[tuple(row[k] for k in identity)].append(row)
    return [
        {
            **dict(zip(identity, key)), "seed_count": len(rows),
            "utterances_per_seed": rows[0]["utterances"], "dialogues_per_seed": rows[0]["dialogues"],
            **{f"{m}_mean": mean(r[m] for r in rows) for m in METRICS},
            **{f"{m}_seed_sd": stdev(r[m] for r in rows) if len(rows) > 1 else "" for m in METRICS},
        }
        for key, rows in by_group.items()
    ]


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def response_figure(rows):
    common_keys = {(r["dataset"], r["model"]) for r in rows if r["cohort"] == "common_all_conditions"}
    all_keys = {(r["dataset"], r["model"]) for r in rows}
    group_cohort = "common_all_conditions" if common_keys == all_keys else "all_valid"
    chosen = [r for r in rows if r["cohort"] == group_cohort]
    ordering = sorted({r["condition"] for r in chosen}, key=condition_order)
    series = list(product(CLASSES, MODELS))
    colors = ("#17628e", "#204d53", "#a64b17", "#6c2e60")
    labels = {name: i for i, name in enumerate(ordering)}
    height = 132 + len(ordering) * 40
    right = max(r["js_divergence_mean"] + (r["js_divergence_seed_sd"] or 0) for r in chosen)
    maximum = max(1e-4, right * 1.12)
    scale = 560 / maximum
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="850" height="{height}" viewBox="0 0 850 {height}" role="img">',
        '<title>Audio perturbation paired Jensen–Shannon divergence</title>',
        f'<desc>Dots are five-seed means. Horizontal bars show one sample standard deviation. Cohort {group_cohort}.</desc>',
        '<rect width="850" height="100%" fill="#fff"/>',
        '<g font-family="sans-serif" fill="#233242"><text x="20" y="26" font-size="21">Paired response to raw audio perturbation</text>',
        f'<text x="20" y="49" font-size="13">Jensen–Shannon divergence (nats) · Seed mean ± sample SD · {group_cohort.replace("_", " ")}</text>',
    ]
    for i, (dataset, model) in enumerate(series):
        x = 20 + 206 * i
        svg.append(f'<circle cx="{x + 5}" cy="74" r="4" fill="{colors[i]}"/>'
                   f'<text x="{x + 16}" y="79" font-size="13">{dataset} {MODELS[model]}</text>')
    for condition, i in labels.items():
        y = 108 + 40 * i
        if i % 2 == 0:
            svg.append(f'<rect x="15" y="{y - 15}" width="810" height="37" fill="#edf2f6"/>')
        svg.append(f'<text x="22" y="{y + 6}" font-size="13">{escape(condition)}</text>')
    for section in range(5):
        x = 235 + 140 * section
        svg.append(f'<path d="M{x} 90 V{height - 42}" stroke="#d4dce3" fill="none"/>')
        svg.append(f'<text x="{x}" y="{height - 13}" font-size="12" text-anchor="middle">{maximum * section / 4:.3g}</text>')
    for row in chosen:
        index = series.index((row["dataset"], row["model"]))
        y = 108 + 40 * labels[row["condition"]] + [-8, -3, 3, 8][index]
        x = row["js_divergence_mean"]
        s = row["js_divergence_seed_sd"] or 0
        center, low, high = [235 + scale * v for v in (x, max(0., x - s), x + s)]
        color = colors[index]
        svg.append(f'<path d="M{low:.2f} {y} H{high:.2f}" stroke="{color}" fill="none" stroke-width="1.7"/>')
        marker = (f'<circle cx="{center:.2f}" cy="{y}" r="3.4" fill="{color}"/>'
                  if row["model"] == "m3net" else
                  f'<rect x="{center - 3:.2f}" y="{y - 3}" width="6" height="6" fill="{color}"/>')
        svg.append(marker)
    return "\n".join([*svg, "</g></svg>", ""])


def value_and_sd(row, name, scale=1, digits=4):
    value, sd = row[f"{name}_mean"], row[f"{name}_seed_sd"]
    return f"{value * scale:.{digits}f}" if sd == "" else f"{value * scale:.{digits}f} ± {sd * scale:.{digits}f}"


def report(rows, contrasts, pair_count, excluded, source_sha):
    lines = [
        "# Validation 音频配对响应", "",
        f"独立复算了 {pair_count:,} 条已通过输入 QC 的完整 Softmax 配对记录。"
        f"预测输入的 SHA-256 为 `{source_sha}`。"
        + (f"另有 {excluded} 条输入记录未通过有效性标记，未计入配对指标。" if excluded else ""),
        "",
        "- 结果描述此次分层抽中的 Validation 话语与通过 QC 的编辑。先在每个 Seed 内对同一条件的唯一话语等权计算，再跨 Seed 汇总。表中为均值 ± Seed 样本标准差。",
        "- 每种正负音高、音色参数和 SNR 单独计为一个条件。各条件只有一次实现。三档 SNR 共享同一话语的白噪声波形，仅改变其幅度，因此只报告单次响应，不汇总 μ、δ。",
        "- 置信度、熵和 margin 差值为 Corrupted 减 Clean。原类概率下降为 Clean 原预测类别的概率减去该类别在 Corrupted 中的概率。JS 和熵使用自然对数。",
        "- 翻转包含先前预测与原标签一致转为不一致、先前不一致转为一致，以及不同错误类别互换。按原标签计算的准确率变化见 CSV。干扰后的真实标签保持性与听感由双人听审独立确认。",
        "- 概率始终来自同一个冻结模型。E1 仅记录沿用原映射后的置信度差值。",
        "",
    ]
    common = [r for r in rows if r["cohort"] == "common_all_conditions"]
    expected_conditions = set(CONDITION_SEQUENCE)
    coverage_sets = defaultdict(set)
    for row in rows:
        if row["cohort"] == "all_valid":
            coverage_sets[row["dataset"]].add(row["condition"])
    for dataset, cohort in sorted(coverage_sets.items()):
        if cohort != expected_conditions:
            missing = "、".join(f"`{c}`" for c in sorted(expected_conditions - cohort, key=condition_order))
            lines.extend([f"{dataset} 缺少 {missing} 的有效配对。", ""])
    if common:
        lines.extend([
            "## 完成该数据集各条件的同一批话语", "",
            "| 数据集 | 模型 | 条件 | 设置 | 话语 / Seed | 翻转率 % | 最大置信度变化 pp | 原类概率下降 pp | JS nats | 熵变化 nats | Margin 变化 pp |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in sorted(common, key=lambda r: (r["dataset"], r["model"], condition_order(r["condition"]))):
            cells = [value_and_sd(row, m, 100, 2) for m in METRICS[:3]]
            cells += [value_and_sd(row, "js_divergence", digits=6), value_and_sd(row, "entropy_change")]
            cells += [value_and_sd(row, "margin_change", 100, 2)]
            value = row["parameter"]
            setting = {"pitch": f"{value:+g} st", "timbre": f"{value:g}×", "noise": f"{value:g} dB"}[row["kind"]]
            lines.append(f"| {row['dataset']} | {MODELS[row['model']]} | {row['condition']} | {setting} | "
                         f"{row['utterances_per_seed']} | " + " | ".join(cells) + " |")
        lines.append("")
    if not common or len({r["dataset"] for r in common}) < len(coverage_sets):
        lines.extend(["至少一个数据集没有跨全部有效条件的完整共同队列。全部有效样本和两条件交集结果见 CSV。", ""])
    lines.extend([
        "## 轻度到较强设置的同话语直接对照", "",
        "每个差值先在两条件的同一批话语上计算，方向以强设置减轻设置表示。"
        "干扰家族各用自己的物理强度单位。Seed 标准差反映固定模型的波动。", "",
        "| 数据集 | 模型 | 轻设置 → 强设置 | 话语 / Seed | Δ 翻转率 pp | Δ JS nats | Δ 原类概率下降 pp | Δ 准确率 pp |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    endpoints = {
        ("pitch_m1", "pitch_m3"): "Pitch −1 → −3 st",
        ("pitch_p1", "pitch_p3"): "Pitch +1 → +3 st",
        ("timbre_mild", "timbre_strong"): "Timbre 1.05× → 1.12×",
        ("noise_30db", "noise_20db"): "Noise 30 → 20 dB",
        ("noise_30db", "noise_10db"): "Noise 30 → 10 dB",
        ("noise_20db", "noise_10db"): "Noise 20 → 10 dB",
    }
    for contrast in contrasts:
        settings = endpoints.get((contrast["condition_left"], contrast["condition_right"]))
        if settings:
            changes = [value_and_sd(contrast, "flip_rate", 100, 2), value_and_sd(contrast, "js_divergence", digits=6),
                       value_and_sd(contrast, "original_class_probability_drop", 100, 2),
                       value_and_sd(contrast, "accuracy_change", 100, 2)]
            lines.append(f"| {contrast['dataset']} | {MODELS[contrast['model']]} | {settings} | "
                         f"{contrast['utterances_per_seed']} | " + " | ".join(changes) + " |")
    lines.extend([
        "",
        "[逐 Seed 结果](AUDIO_RESPONSE_PER_SEED.csv) · [各条件汇总](AUDIO_RESPONSE_SUMMARY.csv) · "
        "[同话语配对对照](AUDIO_MATCHED_CONTRASTS.csv) · [响应图](AUDIO_PAIRED_RESPONSE.svg)",
        "",
    ])
    return "\n".join(lines)


def run(predictions, output, require_complete=False):
    pairs, conditions, excluded = read_pairs(predictions)
    runs = grouped_runs(pairs, require_complete)
    per_seed = summarise_conditions(runs, conditions)
    contrasts_per_seed = summarise_contrasts(runs, conditions)
    summary = across_seeds(per_seed, ("dataset", "model", "condition", "kind", "strength", "direction", "parameter", "cohort"))
    contrasts = across_seeds(contrasts_per_seed, ("dataset", "model", "kind", "condition_left", "condition_right"))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("AUDIO_RESPONSE_PER_SEED", per_seed),
        ("AUDIO_RESPONSE_SUMMARY", summary),
        ("AUDIO_MATCHED_CONTRASTS_PER_SEED", contrasts_per_seed),
        ("AUDIO_MATCHED_CONTRASTS", contrasts),
        *((f"{kind.upper()}_STRENGTH_COMPARISON", [r for r in summary if r["kind"] == kind]) for kind in FAMILIES),
    ]:
        write_csv(output / f"{name}.csv", rows)
    source_sha = sha256(predictions.read_bytes()).hexdigest()
    for name, contents in [
        ("AUDIO_PAIRED_RESPONSE.svg", response_figure(summary)),
        ("AUDIO_PAIRED_RESPONSE.md", report(summary, contrasts, len(pairs), excluded, source_sha)),
    ]:
        with (output / name).open("x", encoding="utf-8") as handle:
            handle.write(contents)
    return summary, contrasts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/audio_pilot"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    run(args.predictions, args.output, args.require_complete)


if __name__ == "__main__":
    main()
