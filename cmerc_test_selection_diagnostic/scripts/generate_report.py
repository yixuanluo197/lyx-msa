"""Aggregate the independent CMERC epoch-choice diagnostic from signed metrics."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import isfinite, sqrt
import os
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory


DIRECTORY = Path(__file__).resolve().parents[1]
REPO = DIRECTORY.parent
ASSET_MANIFEST = DIRECTORY / "manifests/SOURCE_ASSETS.json"
RUNS = DIRECTORY / "local/runs"
SEEDS = tuple(range(20261203, 20261208))
GROUPS = {"iemocap_d": ("IEMOCAP", 80, 1622, 1623), "meld_minmax_b": ("MELD", 40, 2610, 2610)}
METRICS = ("accuracy", "weighted_f1", "macro_f1", "ece", "mce", "nll", "brier_multiclass")
PERCENT = frozenset(METRICS[:5])
OBSERVATIONS = {
    "historical_m3net": None,
    "historical_cmerc": None,
    "rerun_at_historical_epoch": None,
    "test_selected_cmerc": None,
    "test_selected_minus_historical": "historical_cmerc",
    "epoch_choice_within_rerun": "rerun_at_historical_epoch",
    "trajectory_at_historical_epoch": "historical_cmerc",
    "test_selected_minus_m3net": "historical_m3net",
}
BASE_FIELDS = ("dataset", "group", "seed", "rows")
STATS_FIELDS = ("variant", "reference", "aggregate", "n_seeds", "epoch", "loss", *METRICS,
                *(f"{name}_sd" for name in ("loss", *METRICS)), "weighted_f1_ci95_low", "weighted_f1_ci95_high",
                "positive_weighted_f1_pairs", "checkpoint_sha256", "source_metrics_sha256")
EPOCH_FIELDS = (*BASE_FIELDS, "epoch", "loss", *METRICS, "running_best_epoch", "historical_validation_epoch",
                "is_test_selected", "is_upstream_rounded_test_selected")
SELECTION_FIELDS = (*BASE_FIELDS, "epochs_completed", "historical_m3net_epoch", "historical_cmerc_validation_epoch",
                    "test_selected_epoch", "upstream_rounded_test_selected_epoch", "historical_m3net_w_f1",
                    "historical_cmerc_w_f1", "rerun_at_historical_epoch_w_f1", "test_selected_cmerc_w_f1",
                    "delta_vs_historical_w_f1", "epoch_choice_effect_w_f1", "trajectory_effect_w_f1",
                    "historical_m3net_checkpoint_sha256", "historical_cmerc_checkpoint_sha256",
                    "test_selected_checkpoint_sha256", "difficulty_sha256", "teacher_sha256", "epochs_sha256")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def measured(value, label, percent=False):
    limit = 100 if percent else None
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0
            or limit is not None and value > limit + 1e-9):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def validation_reference(archived, dataset, seed, model, rows, full_rows):
    record = archived["test_metrics"]
    path = REPO / record["path"]
    if file_sha(path) != record["sha256"]:
        raise ValueError(f"Historical Test metric digest changed: {path}")
    receipt = read_json(path)
    if ((receipt["dataset"], receipt["model"], receipt["seed"], receipt["role"], receipt["rows"])
            != (dataset, model, seed, "test", full_rows)
            or receipt["checkpoint_sha256"] != archived["checkpoint_sha256"]
            or receipt["selected_epoch"] != archived["selected_epoch"]):
        raise ValueError(f"Historical model/epoch/rows do not match its Test receipt: {path}")
    result = receipt["all_known"]
    if result["classification"]["labeled_rows"] != rows:
        raise ValueError(f"Historical model used a different scored utterance denominator: {path}")
    if result["calibration"]["n_bins"] != 15:
        raise ValueError(f"Historical calibration bin count differs: {path}")
    values = {name: measured(result["classification" if name in METRICS[:3] else "calibration"][name],
                             f"{path}:{name}", percent=name in PERCENT) for name in METRICS}
    return {**values, "epoch": receipt["selected_epoch"], "checkpoint_sha256": receipt["checkpoint_sha256"],
            "source_metrics_sha256": record["sha256"]}, receipt["known_keys_sha256"]


def metrics_for_epoch(row, rows):
    values = row["test"]
    if values["rows"] != rows:
        raise ValueError(f"Epoch {row['epoch']} changed the fixed Test scoring denominator")
    return {name: measured(values[name], f"epoch {row['epoch']} {name}", percent=name in PERCENT)
            for name in ("loss", *METRICS)}


def compare_vectors(new, reference):
    return {name: new[name] - reference[name] for name in ("loss", *METRICS) if name in new and name in reference}


def read_run(runs, group, dataset, epoch_limit, rows, full_rows, seed, historical, assets_sha256, expected_keys):
    folder = runs / group / str(seed)
    selection = read_json(folder / "selection.json")
    history_path = folder / "epochs.jsonl"
    if file_sha(history_path) != selection["epochs_sha256"]:
        raise ValueError(f"Epoch log digest mismatch: {history_path}")
    with history_path.open(encoding="utf-8") as source:
        history = [json.loads(line) for line in source]
    if selection["epochs_completed"] != epoch_limit or [line["epoch"] for line in history] != list(range(1, epoch_limit + 1)):
        raise ValueError(f"Incomplete epoch budget: {folder}")
    expected = {"dataset": dataset, "seed": seed, "model": "cmerc", "gradients_roles": ["train"],
                "source_assets_sha256": assets_sha256, "test_participated_in_epoch_selection": True,
                "validation_participated_in_epoch_selection": False, "known_keys_sha256": expected_keys,
                "training_mode": "fresh_cmerc_only", "m3net_checkpoint_sha256": historical["m3net"]["checkpoint_sha256"]}
    if any(selection[field] != wanted for field, wanted in expected.items()):
        raise ValueError(f"Selection belongs to a different experiment: {folder}")
    for filename, field in (("checkpoint_best.pt", "checkpoint_sha256"), ("checkpoint_last.pt", "last_checkpoint_sha256")):
        if file_sha(folder / filename) != selection[field]:
            raise ValueError(f"Final checkpoint digest mismatch: {folder / filename}")
    expected_difficulty = historical["cmerc"]["difficulty"]
    if (selection["difficulty"] != expected_difficulty
            or expected_difficulty["teacher_sha256"] != historical["m3net"]["checkpoint_sha256"]):
        raise ValueError(f"Difficulty or original M³Net checkpoint lineage differs: {folder}")
    original_m3net, m3net_keys = validation_reference(historical["m3net"], dataset, seed, "m3net", rows, full_rows)
    original_cmerc, cmerc_keys = validation_reference(historical["cmerc"], dataset, seed, "cmerc", rows, full_rows)
    if m3net_keys != expected_keys or cmerc_keys != expected_keys:
        raise ValueError(f"M³Net, historical CMERC or diagnostic CMERC used different Test utterances: {folder}")
    observed = [metrics_for_epoch(row, rows) for row in history]
    best_index = max(range(epoch_limit), key=lambda i: observed[i]["weighted_f1"])
    rounded_index = max(range(epoch_limit), key=lambda i: round(observed[i]["weighted_f1"], 2))
    if (selection["selected_epoch"] != best_index + 1
            or selection["weighted_f1"] != observed[best_index]["weighted_f1"]):
        raise ValueError(f"Selection did not use strict Test W-F1 maximum with earliest ties: {folder}")
    best_so_far = 0
    epoch_records = []
    base = {"dataset": dataset, "group": group, "seed": seed, "rows": rows}
    for i, (row, values) in enumerate(zip(history, observed, strict=True)):
        if values["weighted_f1"] > observed[best_so_far]["weighted_f1"]:
            best_so_far = i
        if row["chosen_epoch"] != best_so_far + 1:
            raise ValueError(f"Recorded running best uses a different criterion: {history_path}:{i + 1}")
        epoch_records.append({**base, "epoch": i + 1, **values, "running_best_epoch": best_so_far + 1,
                              "historical_validation_epoch": original_cmerc["epoch"], "is_test_selected": i == best_index,
                              "is_upstream_rounded_test_selected": i == rounded_index})
    at_old = {**observed[original_cmerc["epoch"] - 1], "epoch": original_cmerc["epoch"],
              "source_metrics_sha256": selection["epochs_sha256"]}
    new = {**observed[best_index], "epoch": best_index + 1,
           "checkpoint_sha256": selection["checkpoint_sha256"], "source_metrics_sha256": selection["epochs_sha256"]}
    differences = {"test_selected_minus_historical": compare_vectors(new, original_cmerc),
                   "epoch_choice_within_rerun": compare_vectors(new, at_old),
                   "trajectory_at_historical_epoch": compare_vectors(at_old, original_cmerc),
                   "test_selected_minus_m3net": compare_vectors(new, original_m3net)}
    summary = {"historical_m3net": original_m3net, "historical_cmerc": original_cmerc,
               "rerun_at_historical_epoch": at_old, "test_selected_cmerc": new, **differences}
    best = {**base, "epochs_completed": epoch_limit, "historical_m3net_epoch": original_m3net["epoch"],
            "historical_cmerc_validation_epoch": original_cmerc["epoch"], "test_selected_epoch": best_index + 1,
            "upstream_rounded_test_selected_epoch": rounded_index + 1, "historical_m3net_w_f1": original_m3net["weighted_f1"],
            "historical_cmerc_w_f1": original_cmerc["weighted_f1"], "rerun_at_historical_epoch_w_f1": at_old["weighted_f1"],
            "test_selected_cmerc_w_f1": new["weighted_f1"],
            "delta_vs_historical_w_f1": differences["test_selected_minus_historical"]["weighted_f1"],
            "epoch_choice_effect_w_f1": differences["epoch_choice_within_rerun"]["weighted_f1"],
            "trajectory_effect_w_f1": differences["trajectory_at_historical_epoch"]["weighted_f1"],
            "historical_m3net_checkpoint_sha256": original_m3net["checkpoint_sha256"],
            "historical_cmerc_checkpoint_sha256": original_cmerc["checkpoint_sha256"],
            "test_selected_checkpoint_sha256": new["checkpoint_sha256"], "difficulty_sha256": expected_difficulty["sha256"],
            "teacher_sha256": expected_difficulty["teacher_sha256"], "epochs_sha256": selection["epochs_sha256"]}
    return epoch_records, best, summary


def summary_rows(dataset, group, rows, summaries):
    base = {"dataset": dataset, "group": group, "rows": rows}
    for variant, reference in OBSERVATIONS.items():
        members = [summaries[seed][variant] for seed in SEEDS]
        member_base = {**base, "variant": variant, "reference": reference or ""}
        for seed, scores in zip(SEEDS, members, strict=True):
            yield {**member_base, "aggregate": "per_seed", "seed": seed, "n_seeds": 1, **scores}
        aggregate = {**member_base, "aggregate": "mean", "n_seeds": len(members)}
        for metric in ("loss", *METRICS):
            if all(metric in member for member in members):
                values = [member[metric] for member in members]
                aggregate[metric] = mean(values)
                aggregate[f"{metric}_sd"] = stdev(values)
        if reference is not None:
            w = aggregate["weighted_f1"]
            radius = 2.7764451051977987 * aggregate["weighted_f1_sd"] / sqrt(len(members))
            aggregate.update(weighted_f1_ci95_low=w - radius, weighted_f1_ci95_high=w + radius,
                             positive_weighted_f1_pairs=sum(x["weighted_f1"] > 0 for x in members))
        yield aggregate


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(path, dataset, seeds, output):
    os.environ.setdefault("MPLCONFIGDIR", str(DIRECTORY / "local/matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams["svg.hashsalt"] = "cmerc_test_selected_diagnostic"
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.2), sharex=True, sharey=True)
    for ax, seed in zip(axes.flat, SEEDS):
        series, best = seeds[seed], output[seed]
        epochs = [x["epoch"] for x in series]
        scores = [x["weighted_f1"] for x in series]
        old, new = best["historical_cmerc_validation_epoch"], best["test_selected_epoch"]
        ax.axhline(best["historical_cmerc_w_f1"], color="#76787b", linestyle="--", linewidth=1)
        ax.plot(epochs, scores, color="#236891", linewidth=1.35)
        ax.scatter(old, scores[old - 1], s=26, color="#b46113", marker="D", zorder=4)
        ax.scatter(new, scores[new - 1], s=34, color="#08774c", marker="o", zorder=5)
        ax.set_title(f"Seed {seed}", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Test W-F1 (%)", fontsize=9)
    axes.flat[5].axis("off")
    legend = [Line2D([0], [0], color="#236891", label="Diagnostic run"),
              Line2D([0], [0], color="#76787b", linestyle="--", label="Archived CMERC Test W-F1"),
              Line2D([0], [0], color="#b46113", marker="D", linestyle="None", label="Former Validation epoch"),
              Line2D([0], [0], color="#08774c", marker="o", linestyle="None", label="Test-selected epoch")]
    axes.flat[5].legend(handles=legend, loc="center left", frameon=False, fontsize=9)
    fig.suptitle(f"{dataset} CMERC Test-selected diagnostic", fontsize=14)
    fig.tight_layout()
    svg = BytesIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    with path.open("xb") as handle:
        handle.write(b"\n".join(line.rstrip(b" \t") for line in svg.getvalue().splitlines()) + b"\n")
    plt.close(fig)


def summary_cell(row, metric="weighted_f1", digits=2, signed=False):
    flag = "+" if signed else ""
    return f"{row[metric]:{flag}.{digits}f} ± {row[metric + '_sd']:.{digits}f}"


def report_text(means, selections):
    lines = ["# CMERC_TEST_SELECTED_DIAGNOSTIC", "",
             "IEMOCAP D 与 MELD MinMax B 的历史档案仅保留选中和最后轮权重，本轮从头训练 10 次 CMERC。"
             "两组各五个 Seed，预算为 80 和 40 轮。"
             "仅用 Canonical Train 计算梯度。每个 Seed 以完整 Test 前向得到的未四舍五入 W-F1 选择最早最高轮。"
             "Test 标签参与选轮，结果描述固定 Test 上的选择偏差。", "",
             "M³Net 训练和评价运行均为 0。参照分数直接来自原有 Validation-selected 的逐 Seed Test 指标。"
             "已核验十组原 M³Net、对应 Train Difficulty 及同 Seed 的历史 CMERC 权重。每个新 CMERC 复用匹配的原 Difficulty。"
             " [来源哈希与原选轮](../manifests/SOURCE_ASSETS.json) · [实验协议](../PROTOCOL.md)", "",
             "## 五 Seed Test W-F1", "",
             "表中的 `±` 是样本标准差，配对差用未四舍五入的每 Seed 分数计算。",
             "", "| 数据集 | 原 M³Net | 原 CMERC（Validation-selected） | 新 CMERC（Test-selected） | 新减原 CMERC（百分点） | 同轨迹仅换选轮（百分点） |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group, (dataset, *_rest) in GROUPS.items():
        rows = means[group]
        cells = [summary_cell(rows[variant], signed=variant in ("test_selected_minus_historical", "epoch_choice_within_rerun"))
                 for variant in ("historical_m3net", "historical_cmerc", "test_selected_cmerc",
                                 "test_selected_minus_historical", "epoch_choice_within_rerun")]
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")
    lines += ["", "同轨迹仅换选轮用本次重训的 Test 最佳轮减去本次重训在原 Validation 最佳轮的分数。"
              "这一差值由在同一 Test 上取最大值产生。历史对照差值还包含重训在原轮次上的轨迹差异，两项在下文分别报告。", ""]
    for group, (dataset, _, known, forwarded) in GROUPS.items():
        contrast = means[group]["test_selected_minus_historical"]
        rerun = means[group]["trajectory_at_historical_epoch"]
        precision_hits = sum(x["test_selected_epoch"] != x["upstream_rounded_test_selected_epoch"] for x in selections[group])
        lines += [f"## {dataset} 逐 Seed", "", f"每轮对 {forwarded:,} 条话语前向，固定 {known:,} 条已知标签计分。"
                  f" 新减历史的 95% 配对 t 区间为 [{contrast['weighted_f1_ci95_low']:+.2f}, "
                  f"{contrast['weighted_f1_ci95_high']:+.2f}] 个百分点，{contrast['positive_weighted_f1_pairs']}/5 个 Seed 提高。"
                  f" 按相同轮次比较的重训轨迹差为 {summary_cell(rerun, signed=True)} 个百分点。只模拟发布代码的两位选轮精度时，"
                  f"{precision_hits}/5 个 Seed 的最早最佳轮会变化。", "",
                  "| Seed | 原 Validation Epoch | 原 CMERC Test W-F1 | 重训同轮 Test W-F1 | 新 Test Epoch | 新 Test W-F1 | 新减历史（百分点） |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in selections[group]:
            lines.append(f"| {r['seed']} | {r['historical_cmerc_validation_epoch']} | {r['historical_cmerc_w_f1']:.4f} | "
                         f"{r['rerun_at_historical_epoch_w_f1']:.4f} | {r['test_selected_epoch']} | "
                         f"{r['test_selected_cmerc_w_f1']:.4f} | {r['delta_vs_historical_w_f1']:+.4f} |")
        lines += ["", f"[每轮指标](../{group}/EPOCH_METRICS.csv) · [五条曲线](../{group}/TEST_WF1_CURVES.svg) · "
                  f"[选轮与权重哈希](../{group}/SELECTED_EPOCHS.csv)", ""]
    lines += ["## 分类与校准", "", "Accuracy、Macro-F1、ECE 和 MCE 使用百分数，NLL 和多分类 Brier 保留原量纲。"
              "表中同时保留原 M³Net 参照和每项同 Seed 配对变化。Test Loss 是按固定顺序对各 Test batch 的分类损失求平均。"
              "历史 Test 的直接归档指标见来源清单。", "",
              "| 数据集 | 模型与选轮 | Accuracy | Macro-F1 | ECE | MCE | NLL | Brier |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    variants = {"historical_m3net": "原 M³Net", "historical_cmerc": "原 CMERC",
                "test_selected_cmerc": "新 CMERC", "test_selected_minus_historical": "新减原 CMERC"}
    for group, variant in product(GROUPS, variants):
        row = means[group][variant]
        values = [summary_cell(row, name, 2 if name in PERCENT else 4, variant == "test_selected_minus_historical")
                  for name in ("accuracy", "macro_f1", "ece", "mce", "nll", "brier_multiclass")]
        lines.append(f"| {GROUPS[group][0]} | {variants[variant]} | " + " | ".join(values) + " |")
    lines += ["", "ECE 和 MCE 使用 15 个等宽置信度箱。配对区间描述这五个 Seed 在固定 Test 上的波动。"
              " [全部逐 Seed 与聚合指标](../results/VALIDATION_VS_TEST_SELECTION.csv)", "",
              "## 与 CMERC 发布代码的差异", "",
              "发布代码每轮执行 Test 前向并在 Test W-F1 严格提高时更新最好结果。图模型先把 W-F1 四舍五入到两位，"
              "主入口传 `valid=0.0` 和两个 DataLoader worker，IEMOCAP 与 MELD 的训练加载组织依各自 loader 实现。"
              "发布代码在最低 Test Loss 处分支还会更新用于分类报告的标签与预测数组。"
              "本轮保持 LYX 的 Canonical Train/Validation/Test、归档训练顺序、匹配可用性掩码、固定 Seed 和原 Train Difficulty，"
              "使用完整精度选轮，所选模型的分类和校准指标全部来自同一最高 W-F1 轮。原 M³Net Validation 权重和 Test 指标只作为历史参照。"
              " [发布代码主循环](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L737-L773)"
              " · [发布代码的 W-F1 精度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L368-L381)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--assets", type=Path, default=ASSET_MANIFEST)
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    args = parser.parse_args()
    source = read_json(args.assets)
    if (source["experiment"] != "CMERC_TEST_SELECTED_DIAGNOSTIC" or tuple(source["seeds"]) != SEEDS
            or source["audit_read_target_values"] is not False or source["audit_training_runs"] != 0
            or source["audit_model_forwards"] != 0 or set(source["datasets"]) != set(GROUPS)):
        raise ValueError("Expected the audit-only complete historical source manifest")
    source_digest = file_sha(args.assets)
    histories, selections, summaries, means = {}, {}, {}, {}
    for group, (dataset, epochs, rows, full_rows) in GROUPS.items():
        entry = source["datasets"][group]
        if entry["dataset"] != dataset or entry["arm"] != "D" or entry["epochs"] != epochs or set(entry["seeds"]) != set(map(str, SEEDS)):
            raise ValueError(f"The historical roster has an unexpected group, training budget or Seed: {group}")
        if entry["test_utterances"] != full_rows or entry["test_known_utterances"] != rows:
            raise ValueError(f"Historical Test counts differ: {group}")
        histories[group], selections[group], seed_rows = {}, [], {}
        for seed in SEEDS:
            history, best, scores = read_run(args.runs, group, dataset, epochs, rows, full_rows, seed,
                                            entry["seeds"][str(seed)], source_digest, entry["known_keys_sha256"])
            histories[group][seed] = history
            selections[group].append(best)
            seed_rows[seed] = scores
        summaries[group] = list(summary_rows(dataset, group, rows, seed_rows))
        means[group] = {r["variant"]: r for r in summaries[group] if r["aggregate"] == "mean"}
    outputs = [args.out / group / name for group in GROUPS for name in
               ("EPOCH_METRICS.csv", "SELECTED_EPOCHS.csv", "SEED_SUMMARY.csv", "TEST_WF1_CURVES.svg")]
    outputs += [args.out / "results/VALIDATION_VS_TEST_SELECTION.csv", args.out / "reports/FINAL_REPORT.md"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("The diagnostic report export has already been written")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=args.out) as staged:
        staging = Path(staged)
        for group, (dataset, *_rest) in GROUPS.items():
            target = staging / group
            write_csv(target / "EPOCH_METRICS.csv", EPOCH_FIELDS, (row for seed in SEEDS for row in histories[group][seed]))
            write_csv(target / "SELECTED_EPOCHS.csv", SELECTION_FIELDS, selections[group])
            write_csv(target / "SEED_SUMMARY.csv", (*BASE_FIELDS, *STATS_FIELDS), summaries[group])
            plot_curves(target / "TEST_WF1_CURVES.svg", dataset, histories[group], {r["seed"]: r for r in selections[group]})
        write_csv(staging / outputs[-2].relative_to(args.out), (*BASE_FIELDS, *STATS_FIELDS),
                  (row for group in GROUPS for row in summaries[group]))
        final_report = staging / outputs[-1].relative_to(args.out)
        final_report.parent.mkdir(parents=True, exist_ok=True)
        final_report.write_text(report_text(means, selections), encoding="utf-8")
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.hardlink_to(staging / output.relative_to(args.out))
    print(f"Wrote {len(outputs)} reports and verified {sum(len(rows) for group in histories.values() for rows in group.values())} Test epochs")


if __name__ == "__main__":
    main()
