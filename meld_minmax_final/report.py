"""Aggregate locked MELD Test metric receipts without opening targets or prediction arrays."""

from argparse import ArgumentParser
import csv
from itertools import product
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev


REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "meld_scaler_ablation"
STAGE = REPO / "features_reconstructed_v2/meld_minmax_final_20261205/final_run"
OUT = Path(__file__).resolve().parent
MODELS = {"m3net": "M³Net", "cmerc": "CMERC"}
GROUPS = {"official_cache": "C", "standard_a": "D", "minmax_b": "D"}
COHORTS = {"all_known": "全部已知话语", "common_audio_known": "共同有效音频", "common_visual_known": "共同有效视觉"}
CLASSES = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
PAIRS = (("minmax_b", "standard_a"), ("minmax_b", "official_cache"), ("standard_a", "official_cache"))
SEEDS = tuple(range(20261203, 20261208))
METRICS = ("accuracy", "weighted_f1", "macro_f1", "ece", "mce", "cel", "nll", "brier_multiclass")
PERCENT = frozenset(("accuracy", "weighted_f1", "macro_f1", "ece", "mce", "precision", "recall", "f1"))
IDENTITY = {"keys_sha256": "keys_sha256", "known_keys_sha256": "all_known", "common_audio_keys_sha256": "common_audio_known",
            "common_visual_keys_sha256": "common_visual_known", "target_sha256": "target_sha256", "lock_sha256": "lock_sha256",
            "prediction_lock_sha256": "prediction_lock_sha256"}
CSV = "MELD_MINMAX_FINAL_TEST_METRICS.csv"
REPORT = "MELD_MINMAX_FINAL_TEST_REPORT.md"
DECISION = "MELD_AUDIO_FINAL_FREEZE_DECISION.md"
FIELDS = ("dataset", "role", "model", "cohort", "group", "reference", "aggregate", "seed", "n_seeds", "rows",
          "metric", "class_name", "true_class", "predicted_class", "units", "value", "sample_sd", "ci95_low", "ci95_high",
          "positive_pairs", "checkpoint_sha256", "selected_epoch", "predictions_sha256", "cohort_keys_sha256")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha_like(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def metric_values(cohort):
    classification, calibration = cohort["classification"], cohort["calibration"]
    names = [item["class_name"] for item in classification["classwise"]]
    matrix = classification["confusion_matrix"]
    if tuple(names) != CLASSES or len(matrix) != len(CLASSES) or any(len(row) != len(CLASSES) for row in matrix):
        raise ValueError("MELD class/confusion order differs from the frozen metric implementation")
    support = [sum(row) for row in matrix]
    if (any(type(x) is not int or x < 0 for row in matrix for x in row)
            or support != [row["support"] for row in classification["classwise"]]
            or sum(support) != classification["labeled_rows"]
            or len(support) != len(CLASSES) or not sum(support)):
        raise ValueError("Classification confusion has inconsistent support")
    if calibration["n_bins"] != 15 or calibration["nll_infinite"] or sum(b["count"] for b in calibration["bins"]) != sum(support):
        raise ValueError("Calibration counts or finite NLL did not match audited metric definitions")
    values = {(k, "", "", ""): classification[k] for k in ("accuracy", "weighted_f1", "macro_f1")}
    values.update({(k, "", "", ""): calibration[k] for k in ("ece", "mce", "nll", "brier_multiclass")})
    cel = calibration["cel"]
    if (cel["scale"] != "sum of positive true-class probability differences" or len(cel["by_removal"]) != 5
            or not isclose(sum(cel["by_removal"].values()), cel["total"], abs_tol=1e-9, rel_tol=1e-9)):
        raise ValueError("Paper probability-scale CEL or its five inputs are missing")
    values["cel", "", "", ""] = cel["total"]
    for i, row in enumerate(classification["classwise"]):
        if row["class_id"] != i:
            raise ValueError("Unexpected class identifier")
        values.update({(name, row["class_name"], "", ""): row[name] for name in ("precision", "recall", "f1", "support")})
    for i, j in product(range(len(CLASSES)), repeat=2):
        values["confusion_count", "", CLASSES[i], CLASSES[j]] = matrix[i][j]
    for (metric, _, _, _), value in values.items():
        if (type(value) not in (int, float) or not isfinite(value) or value < 0
                or (metric in PERCENT and value > 100 + 1e-10)):
            raise ValueError(f"Invalid metric {metric}: {value!r}")
    return values, tuple(support)


def verified_receipts(stage):
    validation = read_json(BASE / "evidence/downstream_validation_receipt.json")
    records, scoring, cohort_sizes, shared, cohort_support = {}, {}, {}, None, {}
    if validation["test_opened"] is not False or tuple(validation["seeds"]) != SEEDS:
        raise ValueError("Published pre-Test selection roster is inconsistent")
    for group, model, seed in product(GROUPS, MODELS, SEEDS):
        path = stage / "evaluation" / group / model / str(seed) / "test_metrics.json"
        row = read_json(path)
        expected = validation["models"][f"{group}/{model}/{seed}"]
        actual_id = (row["dataset"], row["role"], row["group"], row["model"], row["seed"], row["dialogues"], row["rows"])
        want_id = ("MELD", "test", group, model, seed, 280, 2610)
        if actual_id != want_id or any(row[k] != expected[k] for k in ("checkpoint_sha256", "selected_epoch")):
            raise ValueError(f"Unexpected Test model or changed Validation selection in {path}")
        if (row["canonical_sha256"] != validation["canonical_sha256"] or row.get("arm", GROUPS[group]) != GROUPS[group]
                or not sha_like(row["predictions_sha256"])):
            raise ValueError(f"Invalid canonical or prediction digest in {path}")
        identity = {field: row[field] for field in IDENTITY}
        if not all(map(sha_like, identity.values())) or shared is not None and shared != identity:
            raise ValueError(f"Lock, labels, or cohort identity differs in {path}")
        shared = identity
        records[group, model, seed] = row
        for cohort in COHORTS:
            size = row[cohort]["classification"]["labeled_rows"]
            excluded = row[cohort]["classification"]["excluded_rows"]
            values, support = metric_values(row[cohort])
            if size + excluded != 2610 or cohort_sizes.get(cohort, size) != size or cohort_support.get(cohort, support) != support:
                raise ValueError(f"Unequal Test support for {cohort} in {path}")
            cohort_sizes[cohort], cohort_support[cohort] = size, support
            scoring[group, model, seed, cohort] = values
    return records, scoring, cohort_sizes, shared


def observation(metric, value, *, paired=False, **rest):
    name, class_name, actual, predicted = metric
    units = "count" if name in ("support", "confusion_count") else "unscaled"
    if name in PERCENT:
        units = "percentage_points" if paired else "percent"
    return dict(metric=name, class_name=class_name, true_class=actual, predicted_class=predicted, value=value, units=units, **rest)


def extract_metric(scoring, group, model, cohort, metric):
    return [scoring[group, model, seed, cohort][metric] for seed in SEEDS]


def test_rows(records, scoring, cohort_sizes, identity):
    cohort_hashes = {cohort: identity[field] for field, cohort in IDENTITY.items() if cohort in COHORTS}
    for model, cohort in product(MODELS, COHORTS):
        base = dict(dataset="MELD", role="test", model=model, cohort=cohort, rows=cohort_sizes[cohort],
                    cohort_keys_sha256=cohort_hashes[cohort])
        metric_keys = scoring["minmax_b", model, SEEDS[0], cohort]
        for group in GROUPS:
            for metric in metric_keys:
                values = extract_metric(scoring, group, model, cohort, metric)
                for seed, value in zip(SEEDS, values, strict=True):
                    source = records[group, model, seed]
                    lineage = {k: source[k] for k in ("checkpoint_sha256", "selected_epoch", "predictions_sha256")}
                    yield dict(base, group=group, aggregate="per_seed", seed=seed, n_seeds=1, **lineage, **observation(metric, value))
                yield dict(base, group=group, aggregate="mean", n_seeds=len(values),
                           **observation(metric, mean(values), sample_sd=stdev(values)))
        for group, reference in PAIRS:
            for metric in metric_keys:
                left = extract_metric(scoring, group, model, cohort, metric)
                right = extract_metric(scoring, reference, model, cohort, metric)
                paired_base = dict(base, group=group, reference=reference)
                delta = [a - b for a, b in zip(left, right, strict=True)]
                for seed, value in zip(SEEDS, delta, strict=True):
                    yield dict(paired_base, aggregate="paired_per_seed", seed=seed, n_seeds=1,
                               **observation(metric, value, paired=True))
                m, s = mean(delta), stdev(delta)
                # Two-sided Student t quantile for five paired seeds and four degrees of freedom.
                half = 2.7764451051977987 * s / sqrt(len(delta))
                detail = observation(metric, m, paired=True, sample_sd=s, ci95_low=m-half, ci95_high=m+half,
                                     positive_pairs=sum(x > 0 for x in delta))
                yield dict(paired_base, aggregate="paired_mean", n_seeds=len(delta), **detail)


def summary_row(rows, model, cohort, group, metric, reference=None):
    kind = "mean" if reference is None else "paired_mean"
    result, = [r for r in rows if (r["model"], r["cohort"], r["group"], r["aggregate"], r["metric"], r.get("reference"))
               == (model, cohort, group, kind, metric, reference)]
    return result


def show(row, digits=2, signed=False):
    sign = "+" if signed else ""
    return f"{row['value']:{sign}.{digits}f} ± {row['sample_sd']:.{digits}f}"


def report_text(rows, sizes, identity, audio):
    with (BASE / "MELD_SCALER_DOWNSTREAM_VALIDATION.csv").open(encoding="utf-8", newline="") as handle:
        validation = {row["model"]: float(row["weighted_f1"]) for row in csv.DictReader(handle)
                      if (row["group"], row["reference"], row["aggregate"], row["cohort"]) ==
                         ("minmax_b", "standard_a", "paired_mean", "all_known")}
    outliers = audio["minmax_out_of_range"]
    lines = ["# MELD 冻结音频最终 Test 评价", "",
             "Canonical Test 包含 280 个 Dialogue 和 2,610 条话语。使用同一套 COSMIC 文本、重建 DenseFace 视觉、Speaker、时序与共同可用性掩码。官方组使用发布音频缓存，A 和 B 分别使用原始音频经 StandardScaler 和 MinMax 生成的 300 维特征。三组各自复用原先按 Validation W-F1 锁定的五个 M³Net 与五个 CMERC 权重。", "",
             f"两份重建音频分片均为 `float32 [2610,300]`，从原始输入提取的有效音频为 {audio['raw_observed']:,} 条。"
             f"B 的 1611 维输入中有 {outliers['below_zero']:,} 个值低于 0、{outliers['above_one']:,} 个值高于 1，保留原值。"
             f"共同有效音频范围以三组冻结的模态掩码为准。 [Test 音频清单](MELD_MINMAX_TEST_FEATURE_MANIFEST.json)", "",
             "先绑定 30 个权重、训练配置、同 Seed Difficulty 和 Test 输入摘要，完成全部不读标签的前向及检查，再开放标签计算指标。原始权重和分支配置保持冻结。",
             "首次无标签运行在旧 C/D 分支注册检查处停止，当时尚未前向或读取标签。正式运行通过原归档训练入口注册 C/D 分支，并逐项核验冻结配置与权重。",
             f"评估锁 SHA-256 为 `{identity['lock_sha256']}`。 [完整摘要](MELD_AUDIO_FINAL_SHA256.json)", "",
             "## Validation 改善在 Test 的表现", "",
             "Accuracy、W-F1、Macro-F1、ECE、MCE 与类别指标使用百分数。`±` 表示五 Seed 的样本标准差。", "",
             "| 模型 | Test 范围 | 官方音频缓存 | A StandardScaler | B MinMax | B−A（百分点） |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model, cohort in product(MODELS, COHORTS):
        sums = [summary_row(rows, model, cohort, group, "weighted_f1") for group in GROUPS]
        paired = summary_row(rows, model, cohort, "minmax_b", "weighted_f1", "standard_a")
        lines.append(f"| {MODELS[model]} | {COHORTS[cohort]}（{sizes[cohort]:,}） | " + " | ".join(map(show, sums))
                     + f" | {show(paired, signed=True)} |")
    lines.append("")
    for model, name in MODELS.items():
        delta = summary_row(rows, model, "all_known", "minmax_b", "weighted_f1", "standard_a")
        retained = "平均改善延续" if delta["value"] > 0 else "平均改善未延续"
        comparison = summary_row(rows, model, "all_known", "minmax_b", "weighted_f1", "official_cache")
        lines.append(f"- {name} 的 Validation 配对差为 {validation[model]:+.2f}，Test 配对差为 {delta['value']:+.2f} 个百分点。"
                     f"{retained}，{delta['positive_pairs']}/5 个 Seed 的 Test 差值为正。Test 95% 配对区间为 "
                     f"[{delta['ci95_low']:+.2f}, {delta['ci95_high']:+.2f}]，B 相对官方缓存为 {comparison['value']:+.2f} 个百分点。")
    lines += ["", "区间描述同一固定 Test 上的训练 Seed 波动。各组使用同一批话语，B−A、B−官方缓存、A−官方缓存均按同 Seed 配对。", "",
              "## 全部已知话语的分类与校准", "",
              "| 模型 | 音频组 | Accuracy | W-F1 | Macro-F1 | ECE | MCE | CEL | NLL | Brier |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    group_labels = {"official_cache": "官方音频缓存", "standard_a": "A StandardScaler", "minmax_b": "B MinMax"}
    for model, group in product(MODELS, GROUPS):
        cells = [show(summary_row(rows, model, "all_known", group, metric), 4 if metric in ("nll", "brier_multiclass") else 2)
                 for metric in METRICS]
        lines.append(f"| {MODELS[model]} | {group_labels[group]} | " + " | ".join(cells) + " |")
    lines += ["", "ECE、MCE 使用 15 个等宽置信度箱。CEL 采用论文概率尺度，累计五路移除下真类概率的正增量。NLL 与多分类 Brier 使用原始概率尺度。",
              "", "CSV 包含逐 Seed、均值、样本标准差和配对差，以及每类 Precision、Recall、F1、支持数和混淆矩阵各单元。混淆矩阵行是真类，列是预测类。 [完整 Test 指标](MELD_MINMAX_FINAL_TEST_METRICS.csv) · [Validation 对照](../meld_scaler_ablation/MELD_SCALER_DOWNSTREAM_VALIDATION.csv)", ""]
    return "\n".join(lines)


def freeze_text(assets, identity):
    return "\n".join([
        "# MELD 音频最终冻结决策", "",
        "**正式冻结 MinMax B，供后续原始音频 Clean/Corrupted 配对实验使用。** 归一化方案在 Test 开封前由五 Seed Validation 结果决定。Test 特征、全部锁定权重及前向通过完整性核验，Test 分数仅用于最终评价。", "",
        "| 冻结资产 | SHA-256 |", "| --- | --- |",
        f"| 1,611 维 L2 坐标与顺序 | `{assets['receipt']['selector_sha256']}` |",
        f"| Canonical Train 拟合 MinMax | `{assets['scaler']['sha256']}` |",
        f"| 配套单层双向 BiGRU | `{assets['bi_gru_weights']['sha256']}` |",
        f"| Test 权重及特征评价锁 | `{identity['lock_sha256']}` |", "",
        "Clean 与 Corrupted 共用冻结 FFmpeg、openSMILE IS13 ComParE、L2 坐标、MinMax、BiGRU 和固定 33 步上下文。MinMax 沿用 Train 极值，保留任何越界值。改变一条输入音频时，将同一 Dialogue 的音频按数值 Utterance ID 排序并重新计算完整的双向上下文，输出按原始键回填。缺失位置保留，对应的模态有效性掩码与监督掩码独立。", "",
        "StandardScaler 历史资产各自保留。MinMax 与配套 BiGRU 属于 LYX 重建，原作者的实际缩放步骤仍未确认。",
        "[Validation 决策](../meld_scaler_ablation/MELD_SCALER_ABLATION_FINAL_DECISION.md) · [Test 报告](MELD_MINMAX_FINAL_TEST_REPORT.md) · [冻结与评估摘要](MELD_AUDIO_FINAL_SHA256.json)", ""])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    records, scoring, sizes, identity = verified_receipts(args.stage)
    rows = list(test_rows(records, scoring, sizes, identity))
    audio = read_json(OUT / "MELD_MINMAX_TEST_FEATURE_MANIFEST.json")
    if (audio["test_labels_read"] or audio["test_used_for_fitting"] or audio["clip"]
            or not audio["independent_source_replay_bitwise_equal"]
            or any(entry["shape"] != [2610, 300] or not entry["repeated_inference_bitwise_equal"]
                   for entry in audio["outputs"].values())):
        raise ValueError("Test audio manifest lacks structural and label-blind acceptance")
    report = report_text(rows, sizes, identity, audio)
    freeze = freeze_text(read_json(BASE / "MELD_MINMAX_AUDIO_FEATURE_MANIFEST.json"), identity)
    outputs = [args.out / name for name in (CSV, REPORT, DECISION)]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Test reporting output already exists")
    with outputs[0].open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for path, content in zip(outputs[1:], (report, freeze), strict=True):
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print(f"MELD Test report complete with {len(records)} locked metrics receipts, {len(rows)} rows and cohorts {sizes}.")


if __name__ == "__main__":
    main()
