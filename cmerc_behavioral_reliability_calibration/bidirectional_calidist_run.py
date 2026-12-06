"""Compare a one-slope CaliDist logit adjustment with matched Clean baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from cmerc_behavior_indicator_screening.cv import digest_groups
from cmerc_behavior_indicator_screening.protocol import DATASETS, SEEDS

from .bidirectional_calidist import nested_lodo
from .models import _logit
from .report import TAGS, dump_json, grouped, paired_changes, show, spread, summarize, write_csv
from .run import PENALTIES, collect_metrics
from .six_weight_data import load_behavior
from .six_weight_run import BIAS, PROPOSED, common_primary, verify_baseline

BASE = "4dd033adaf81751333eab91888b353749d813a71"
REFERENCE = "reports/cmerc_behavioral_reliability_calibration/six_weight_revision"
BIDIRECTIONAL = {False: "calidist_bidirectional_signed", True: "calidist_bidirectional_absolute"}
BASELINES = ("e0", "e1_existing_oof", "calidist_signed", "calidist_absolute", BIAS, PROPOSED)
METHOD_ORDER = (*BASELINES[:4], BIAS, *BIDIRECTIONAL.values(), PROPOSED)
LABELS = dict(zip(METHOD_ORDER, ("E0", "既有 E1 OOF", "CaliDist 有符号 δ", "CaliDist 绝对值 δ",
                                 "Bias-only", "双向 CaliDist 有符号 δ", "双向 CaliDist 绝对值 δ",
                                 "六权重 JS/D E2"), strict=True))


def reference_artifacts(repo):
    def read(name):
        return subprocess.check_output(["git", "show", f"{BASE}:{REFERENCE}/{name}"], cwd=repo)

    raw_manifest = read("DATA_SOURCE_MANIFEST.json")
    manifest = json.loads(raw_manifest)
    if (manifest["PRIMARY_MODEL"], manifest["split"], manifest["target"], manifest["test_accessed"]) != (
        "CMERC", "validation", "clean_top1_correct", False
    ):
        raise ValueError("Reference is outside the signed CMERC Validation design")
    hashes = {"DATA_SOURCE_MANIFEST.json": sha256(raw_manifest).hexdigest()}
    sources = {}
    for path in ("PER_SEED_METRICS.csv", "E2_PARAMETERS.json"):
        sources[path] = read(path)
        hashes[path] = sha256(sources[path]).hexdigest()
        if hashes[path] != manifest["output_sha256"][path]:
            raise ValueError("Reference result SHA-256 mismatch")
    rows = {}
    for row in csv.DictReader(io.StringIO(sources["PER_SEED_METRICS.csv"].decode())):
        if (row["cohort"], row["severity"]) != ("common", "primary") or row["method"] not in BASELINES:
            continue
        if (row["PRIMARY_MODEL"], row["split"], row["target"]) != ("CMERC", "validation", "clean_top1_correct"):
            raise ValueError("Reference row violates the frozen scope")
        strings = {*TAGS, "dataset", "cohort", "severity", "method", "metric_source"}
        integral = {"seed", "n_utterances", "n_dialogues"}
        record = {k: v if k in strings else int(v) if k in integral else float(v)
                  for k, v in row.items() if v}
        key = record["dataset"], record["seed"], record["method"]
        if key in rows:
            raise ValueError("Repeated baseline method")
        rows[key] = {**record, "metric_source": "signed_previous_fold_aggregate"}
    if set(rows) != {(d, s, name) for d in DATASETS for s in SEEDS for name in BASELINES}:
        raise ValueError("Reference does not cover all CMERC common-cohort method and seed pairs")
    bias = {}
    for fold in json.loads(sources["E2_PARAMETERS.json"])["folds"]:
        if fold["method"] != BIAS:
            continue
        key = fold["dataset"], fold["seed"], fold["held_dialogue_sha256"]
        if key in bias or fold["coefficients"] or fold["l2_penalty"] != 0.:
            raise ValueError("Invalid archived Brier Bias-only fold")
        bias[key] = fold["intercept"]
    return manifest, hashes, rows, bias


def prepare_jobs(behavior, manifest):
    jobs = []
    for dataset in DATASETS:
        reference = None
        for seed in SEEDS:
            cohort = common_primary([r for r in behavior[dataset] if r["seed"] == seed])
            digest = sha256(json.dumps(cohort.keys, separators=(",", ":")).encode()).hexdigest()
            if digest != manifest["main_validation_rosters"][f"{dataset}/{seed}"]:
                raise ValueError("Common-cohort utterance keys differ from the signed comparison")
            if reference is not None and cohort.keys != reference:
                raise ValueError("Dialogue roster changed across five seeds")
            reference = cohort.keys
            jobs.append((dataset, seed, cohort))
    return jobs


def run_job(job):
    dataset, seed, cohort = job
    groups = np.asarray([key[0] for key in cohort.keys])
    folds = {group: i for i, group in enumerate(np.unique(groups))}
    params, results = [], []
    c0, y = cohort.confidence, cohort.correct
    for absolute, method in BIDIRECTIONAL.items():
        p, fits = nested_lodo(c0, y, *cohort.instability.T, groups, PENALTIES[dataset], absolute=absolute)
        if len(fits) != len(folds) or {f["held_dialogue"] for f in fits} != set(folds):
            raise ValueError("Missing or repeated leave-one-Dialogue fit")
        tags = {**TAGS, "dataset": dataset, "seed": seed, "method": method, "cohort": "common",
                "severity": "primary", "n_utterances": len(p), "n_dialogues": len(folds)}
        results.append({**tags, **collect_metrics(y, c0, p), "metric_source": "new_grouped_brier_fit"})
        for fold in fits:
            params.append({**tags, "fold": folds[fold["held_dialogue"]],
                           **{k: v for k, v in fold.items() if k != "held_dialogue"}})
    return results, params


def baseline_error(jobs, rows, bias):
    maximum = 0.
    for dataset, seed, cohort in jobs:
        groups = [key[0] for key in cohort.keys]
        b = {g: bias[dataset, seed, digest_groups([g])] for g in set(groups)}
        c0, y = cohort.confidence, cohort.correct
        saved_bias = expit(_logit(c0) + np.asarray([b[g] for g in groups]))
        for method, p in (("e0", c0), (BIAS, saved_bias)):
            current = {
                "dataset": dataset, "seed": seed, "method": method, "n_utterances": len(p),
                "n_dialogues": len(b), **collect_metrics(y, c0, p),
            }
            maximum = max(maximum, verify_baseline(current, rows[dataset, seed, method]))
    return maximum


def write_results(output, rows, folds, manifest):
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    by_summary = {(row["dataset"], row["method"]): row for row in summary}
    table = ["| 数据集 | 方法 | Brier | NLL | ECE | AUROC | AUPRC |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    comparisons = ["| 数据集 | 双向版 | 对照 | Δ Brier | Δ NLL | 改善 Seed（Brier / NLL） |",
                   "| --- | --- | --- | ---: | ---: | ---: |"]
    shifts = ["| 数据集 | 双向版 | 上调比例 | 下调比例 | 原过置信箱误差 Δ | 原欠置信箱误差 Δ |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    comparisons_csv = []
    for (dataset,), block in sorted(grouped(rows, ("dataset",)).items()):
        by_method = {m[0]: r for m, r in grouped(block, ("method",)).items()}
        for method in METHOD_ORDER:
            row = by_summary[dataset, method]
            table.append(f"| {dataset} | {LABELS[method]} | " +
                         " | ".join(spread(row, key) for key in ("brier", "nll", "ece", "auroc", "auprc")) + " |")
        for absolute, new in BIDIRECTIONAL.items():
            original = "calidist_absolute" if absolute else "calidist_signed"
            for baseline in (original, BIAS):
                changes = paired_changes(by_method[new], by_method[baseline], ("brier", "nll", "ece"))
                stats = {}
                for metric, values in changes.items():
                    stats[f"delta_{metric}_mean"] = float(np.mean(values))
                    stats[f"delta_{metric}_sd"] = float(np.std(values, ddof=1))
                    stats[f"improved_{metric}_seeds"] = sum(v < -1e-12 for v in values)
                comparisons_csv.append({**TAGS, "dataset": dataset, "method": new, "reference": baseline, **stats})
                comparisons.append(f"| {dataset} | {LABELS[new]} | {LABELS[baseline]} | "
                                   f"{show(stats['delta_brier_mean'], signed=True)} | "
                                   f"{show(stats['delta_nll_mean'], signed=True)} | "
                                   f"{stats['improved_brier_seeds']}/5、{stats['improved_nll_seeds']}/5 |")
            row = by_summary[dataset, new]
            shifts.append(f"| {dataset} | {LABELS[new]} | {row['up_rate_mean']:.2%} | {row['down_rate_mean']:.2%} | "
                          f"{show(row.get('e0_over_bin_abs_error_delta_vs_e0_mean'), signed=True)} | "
                          f"{show(row.get('e0_under_bin_abs_error_delta_vs_e0_mean'), signed=True)} |")
    decisions = []
    for row in comparisons_csv:
        if row["reference"] != BIAS:
            continue
        stable = all(row[f"delta_{m}_mean"] < 0 and row[f"improved_{m}_seeds"] >= 4 for m in ("brier", "nll"))
        decision = "达到描述性增益门槛" if stable else "未达到描述性增益门槛"
        decisions.append(f"- {row['dataset']} {LABELS[row['method']]} 相对 Bias-only {decision}。")
    report = [
        "# CMERC 双向 CaliDist 小规模对照", "`PRIMARY_MODEL=CMERC` · `Validation`",
        "沿用之前的主三模态共同队列。IEMOCAP 每 Seed 为 214 条话语、12 个 Dialogue，"
        "MELD 每 Seed 为 152 条话语、69 个 Dialogue。监督为原始 Clean Top-1 正确性。",
        "保留有符号和绝对值 δ 两版 CaliDist 的可靠性分数。训练折拟合 MinMax×10 和标准化，"
        "留出 λ 裁剪到 [0,10]。双向版在 Clean 原始 logit 上加入偏置与单个标准化 λ 项，再用 Sigmoid 得到概率。"
        "只拟合两个参数，偏置不受 L2 惩罚。外层留一 Dialogue，内层三折按 Brier 选择 L2。"
        "两库沿用各自原六权重实验的 L2 网格。E1 仅使用旧汇总作独立对照。",
        "## 五 Seed 汇总", "\n".join(table),
        "## 同 Seed 配对差值", "\n".join(comparisons),
        "负差值表示双向版较好。描述性增益要求 Brier、NLL 均值均下降，且各自在至少 4/5 Seed 下降。",
        "\n".join(decisions),
        "## 上下调与固定 E0 分箱误差", "\n".join(shifts),
        "分箱和过置信／欠置信归类固定在 E0。误差差值小于零表示对应的原分箱误差下降。",
        "未访问 Test、重新拟合 E1、运行基础模型或重新生成干扰。",
        "[逐 Seed 指标](PER_SEED_METRICS.csv) · [配对汇总](PAIRED_COMPARISON.csv) · "
        "[拟合参数](FOLD_PARAMETERS.json) · [来源与哈希](DATA_SOURCE_MANIFEST.json)",
    ]
    (output / "FINAL_REPORT.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    write_csv(output / "PER_SEED_METRICS.csv", rows)
    write_csv(output / "SUMMARY.csv", summary)
    write_csv(output / "PAIRED_COMPARISON.csv", comparisons_csv)
    dump_json(output / "FOLD_PARAMETERS.json", {**TAGS, "folds": folds})
    dump_json(output / "DATA_SOURCE_MANIFEST.json", {**manifest, **TAGS,
        "output_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="Private signed formal Validation artifacts")
    parser.add_argument("--output", type=Path,
                        default=Path("reports/cmerc_behavioral_reliability_calibration/bidirectional_calidist"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists() and any(args.output.iterdir()):
        parser.error("Use at least one worker and an empty output directory")
    repo = Path(__file__).resolve().parents[1]
    try:
        manifest, reference_hashes, archived, bias = reference_artifacts(repo)
        behavior, proof = load_behavior(args.stage, repo)
        jobs = prepare_jobs(behavior, manifest)
        error = baseline_error(jobs, archived, bias)
        print(f"Authenticated 10 CMERC Validation rosters and replayed Bias-only (max metric error: {error:g}).", flush=True)
        rows, folds = list(archived.values()), []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for (dataset, seed, _), (metrics, parameters) in zip(jobs, pool.map(run_job, jobs), strict=True):
                rows.extend(metrics)
                folds.extend(parameters)
                print(f"{dataset} {seed}: signed and absolute bidirectional folds passed", flush=True)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"BLOCKED: {exc}\n")
    write_results(args.output, rows, folds, {
        **proof, "reference_commit": BASE, "reference_sha256": reference_hashes,
        "validation_only": True, "test_accessed": False, "base_model_forwards": 0,
        "e1_fit_or_use_as_input": False, "perturbations_regenerated": 0,
        "baseline_replay_max_absolute_metric_difference": error,
        "evaluation_roster_sha256": manifest["main_validation_rosters"],
        "outer_folds": "leave_one_dialogue_out", "inner_folds": 3, "inner_criterion": "Brier",
        "l2_grid": PENALTIES, "objective": "Mean Brier + 0.5 * L2 * squared slope",
        "code_sha256": {str(p.relative_to(repo)): sha256(p.read_bytes()).hexdigest()
                        for p in sorted(Path(__file__).parent.glob("*bidirectional_calidist*.py"))},
    })


if __name__ == "__main__":
    main()
