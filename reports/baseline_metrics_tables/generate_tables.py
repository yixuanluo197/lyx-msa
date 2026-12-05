"""Reproduce six frozen Clean Test tables without model forwards or metric fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from downstream_v2.metrics import CLASSES, VIEWS, evaluate
from extractor_reconstruction_v2.full_generation.store import sha256

INDEX_PATH = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
INDEX_REVISION = "2d7477e795e1adfeb3d0c7261fcdf007c286b109"
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
GROUPS = {"IEMOCAP": "iemocap_d", "MELD": "meld_minmax_b"}
RUNS = ("m3net", "cmerc")
MODEL = {"m3net": "M³Net", "cmerc": "CMERC"}
COHORTS = ("all_known", "common_visual_known")
CLASSIFICATION = ("accuracy", "weighted_f1", "macro_f1")
CALIBRATION = ("ece", "mce", "rmsce", "auroc_correctness", "auprc_correctness")
EXPECTED = {
    ("IEMOCAP", "m3net"): (66.60, 0.56), ("IEMOCAP", "cmerc"): (66.00, 1.01),
    ("MELD", "m3net"): (64.82, 0.75), ("MELD", "cmerc"): (64.53, 0.31),
}
EXPECTED_COMMIT = {
    "iemocap": "82cc74aa8f7533fbb91e77319f9c1e9064a7e9af",
    "meld_validation": "d38b868d3ac9d16fc3c52089da3bfe3f187d49e3",
    "meld_test": "d0c3c401cb407eafdd64db2bfa8e70c9c76c0353",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys_sha(keys):
    return hashlib.sha256(json.dumps(keys, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def keys_of(archive, index="source_utterance_index"):
    return list(zip(*(archive[k].tolist() for k in ("dialogue_id", "utterance_id", index)), strict=True))


def same_metrics(actual, expected):
    for part, fields in (("classification", (*CLASSIFICATION, "labeled_rows", "excluded_rows")),
                         ("calibration", ("n_bins", *CALIBRATION))):
        for field in fields:
            require(np.isclose(actual[part][field], expected[part][field], rtol=0, atol=1e-10),
                    f"Archived Test metric differs: {part}/{field}")
    require(actual["classification"]["classwise"] == expected["classification"]["classwise"],
            "Archived per-class metrics differ")
    for metric in ("cel", "cel_reference_logp"):
        require(np.isclose(actual["calibration"][metric]["total"],
                           expected["calibration"][metric]["total"], rtol=0, atol=1e-10),
                f"Archived CEL differs: {metric}")


def check_publication(dataset, source, publications):
    if dataset == "IEMOCAP":
        released = publications[EXPECTED_COMMIT["iemocap"]]
        expected_lock = released["global_test_lock_sha256"]
        expected_target = released["private_test_target_seal_sha256"]
    else:
        released = publications[EXPECTED_COMMIT["meld_test"]]
        expected_lock = released["input_lock"]["file"]["sha256"]
        expected_target = released["private_targets_sha256"]
    require((source["test_lock"]["sha256"], source["label_file"]["sha256"]) == (expected_lock, expected_target),
            f"{dataset} Test lock or private target digest differs from its published release")
    for model in RUNS:
        for seed in SEEDS:
            entry = source["seeds"][str(seed)][model]
            if dataset == "IEMOCAP":
                run = released["runs"][f"D/{dataset}/{model}/{seed}"]
                prediction_sha, receipt_sha = run["test_predictions_sha256"], run["evaluation_receipt_sha256"]
            else:
                key = f"minmax_b/{model}/{seed}"
                run = publications[EXPECTED_COMMIT["meld_validation"]]["models"][key]
                evaluation = released["evaluation"][key]
                prediction_sha, receipt_sha = evaluation["predictions"]["sha256"], evaluation["metrics"]["sha256"]
            require(all(entry[field] == run[field] for field in ("checkpoint_sha256", "selection_sha256",
                        "effective_config_sha256", "selected_epoch")) and
                    (entry["test_predictions"]["sha256"], entry["test_metrics"]["sha256"]) ==
                    (prediction_sha, receipt_sha), f"{dataset}/{model}/{seed} differs from the original publication")


def vision_cohorts(source, paths, reference, keys, known):
    dataset = source["dataset"]
    visual_record = source["test_binding"]["sources"][f"{dataset}/visual"]
    official_valid = reference["visual_valid"]
    with np.load(paths(visual_record), allow_pickle=False) as visual:
        index = "source_utterance_index" if "source_utterance_index" in visual.files else "utterance_index"
        rebuilt_keys = keys_of(visual, index)
        ref_visual_keys = keys_of(reference, index if index == "source_utterance_index" else "canonical_utterance_index")
        rebuilt_map = {key: i for i, key in enumerate(rebuilt_keys)}
        require(len(rebuilt_map) == len(rebuilt_keys) == len(keys) and set(rebuilt_map) == set(ref_visual_keys),
                f"{dataset} rebuilt visual Test keys differ")
        reorder = [rebuilt_map[key] for key in ref_visual_keys]
        raw_valid = visual["valid"][reorder]
        reasons = visual["missing_reason"][reorder]
        vectors = visual["features"][reorder]
    require(not np.any(vectors[~raw_valid] != 0) and not np.any(reasons[~raw_valid] == ""),
            f"{dataset} missing vision has invalid zero placeholders or empty explanations")
    require(np.isfinite(vectors).all() and not np.any(~np.any(vectors[raw_valid] != 0, axis=1)),
            f"{dataset} valid visual rows contain nonfinite or zero values")
    common = raw_valid & official_valid
    expected = source["test_binding"]["coverage"][dataset]["visual"]
    require(int(raw_valid.sum()) == expected["rebuilt_valid"] and int(official_valid.sum()) == expected["official_valid"]
            and int(common.sum()) == expected["common_valid"]
            and keys_sha([key for key, active in zip(keys, common, strict=True) if active])
            == expected["common_keys_sha256"], f"{dataset} frozen availability cohort changed")
    return raw_valid, common, common & known


def prepare_group(source, paths, canonical_sha):
    dataset = source["dataset"]
    lock = read_json(paths(source["test_lock"]))
    paths(source["tv_alignment"])
    for feature in source["test_binding"]["sources"].values():
        paths(feature)
    label_path = paths(source["label_file"])
    require(label_path.stat().st_mode & 0o077 == 0, "Private Test labels must remain owner-only")
    archive = read_json(label_path)
    labels = np.asarray(archive["datasets"][dataset]["raw"] if dataset == "IEMOCAP" else archive["masked"])
    require(labels.dtype.kind in "iu" and (labels >= -1).all() and (labels < len(CLASSES[dataset])).all(),
            f"{dataset} invalid label schema")
    known = labels >= 0
    with np.load(paths(source["ref_test_feature_shard"]), allow_pickle=False) as reference:
        keys = keys_of(reference)
        require(len(labels) == len(keys) == len(set(keys)) == source["test_utterances"]
                and len({key[0] for key in keys}) == source["test_dialogues"]
                and int(known.sum()) == source["test_known_utterances"]
                and keys_sha(keys) == source["test_keys_sha256"]
                and keys_sha([key for key, active in zip(keys, known, strict=True) if active])
                == source["known_keys_sha256"], f"{dataset} Test cohort mismatch")
        raw_vision, common_vision, scored_vision = vision_cohorts(source, paths, reference, keys, known)
    lock_canonical = lock["canonical_sha256"]
    require(lock_canonical == canonical_sha, f"{dataset} Test lock uses a different split")
    return labels, keys, {"all_known": known, "common_visual_known": scored_vision}, raw_vision, common_vision


def seed_metrics(dataset, source, seed, model, paths, labels, keys, masks, canonical_sha):
    entry = source["seeds"][str(seed)][model]
    checkpoint = entry["checkpoint_sha256"]
    for name, digest in (("checkpoint", checkpoint), ("effective_config", entry["effective_config_sha256"]),
                         ("selection", entry["selection_sha256"])):
        paths({"path": entry[name], "sha256": digest})
    selection = read_json(paths({"path": entry["selection"], "sha256": entry["selection_sha256"]}))
    require(all(selection[field] == value for field, value in
                {"model": model, "seed": seed, "dataset": dataset, "test_labels_read": False,
                "checkpoint_sha256": checkpoint, "criterion": "validation_weighted_f1",
                "selected_epoch": entry["selected_epoch"]}.items()), "Unexpected selection receipt")
    persisted = read_json(paths(entry["test_metrics"]))
    require(all(persisted[field] == value for field, value in
                {"canonical_sha256": canonical_sha, "dataset": dataset, "model": model, "seed": seed, "role": "test",
                 "checkpoint_sha256": checkpoint, "selected_epoch": entry["selected_epoch"],
                 "keys_sha256": source["test_keys_sha256"], "known_keys_sha256": source["known_keys_sha256"],
                 "lock_sha256": source["test_lock"]["sha256"], "target_sha256": source["label_file"]["sha256"],
                 "predictions_sha256": entry["test_predictions"]["sha256"]}.items()),
            f"Invalid Test receipt for {dataset}/{model}/{seed}")
    with np.load(paths(entry["test_predictions"]), allow_pickle=False) as archive:
        require(keys_of(archive) == keys, f"{dataset}/{model}/{seed} Test prediction order changed")
        if "known" in archive.files:
            require(np.array_equal(archive["known"], masks["all_known"]), "Prediction label mask changed")
        archived_visual = (archive["common_visual_known"] if "common_visual_known" in archive.files
                           else archive["visual_valid"] & masks["all_known"])
        require(np.array_equal(archived_visual, masks["common_visual_known"]), "Prediction visual mask changed")
        logs = archive["log_probabilities"]
        removals = {name: archive[f"logp_{name}"] for name in VIEWS}
        probabilities = np.exp(logs.astype(np.float64))
    provenance = {"dataset": dataset, "model": model, "seed": seed, "group": GROUPS[dataset],
                  "checkpoint_sha256": checkpoint, "effective_config_sha256": entry["effective_config_sha256"],
                  "selection_sha256": entry["selection_sha256"], "selected_epoch": entry["selected_epoch"],
                  "prediction_sha256": entry["test_predictions"]["sha256"],
                  "metric_receipt_sha256": entry["test_metrics"]["sha256"]}
    rows = []
    for cohort, mask in masks.items():
        metrics = evaluate(labels, probabilities, dataset=dataset, label_mask=mask, log_probabilities=logs,
                           removed_log_probabilities=removals, n_bins=15)
        same_metrics(metrics, persisted[cohort])
        cls, cal = metrics["classification"], metrics["calibration"]
        rows.append({**provenance, "split": "test", "condition": "Clean", "cohort": cohort, "samples": int(mask.sum()),
                     **{key: cls[key] for key in CLASSIFICATION}, **{key: cal[key] for key in CALIBRATION},
                     "cel_probability": cal["cel"]["total"], "cel_reference_logp": cal["cel_reference_logp"]["total"],
                     **{f"f1_{row['class_name']}": row["f1"] for row in cls["classwise"]}})
    return rows, provenance


def summarize(rows):
    results = []
    for dataset in GROUPS:
        for model in RUNS:
            for cohort in COHORTS:
                selected = [r for r in rows if (r["dataset"], r["model"], r["cohort"]) == (dataset, model, cohort)]
                require(tuple(r["seed"] for r in selected) == SEEDS, "Seed roster differs")
                metrics = (*CLASSIFICATION, *CALIBRATION, "cel_probability", "cel_reference_logp",
                           *(f"f1_{n}" for n in CLASSES[dataset]))
                row = {k: selected[0][k] for k in ("dataset", "group", "split", "model", "cohort", "samples")}
                row.update(seed_count=len(selected), condition="Clean", status="measured")
                for metric in metrics:
                    values = [r[metric] for r in selected]
                    row[f"{metric}_mean"] = float(np.mean(values))
                    row[f"{metric}_sd"] = float(np.std(values, ddof=1))
                if cohort == "all_known":
                    observed = tuple(round(row[f"weighted_f1_{k}"], 2) for k in ("mean", "sd"))
                    require(observed == EXPECTED[dataset, model], f"W-F1 verification failed: {dataset}/{model}")
                results.append(row)
                results.append({**{k: row[k] for k in ("dataset", "group", "split", "model", "cohort")},
                                "samples": "N/A", "seed_count": 0, "condition": "Corrupted",
                                "status": "full_test_not_run",
                                **{f"{m}_{k}": "N/A" for m in metrics for k in ("mean", "sd")}})
    return results


def coverage_row(scope, labels, raw, common):
    return {**scope, "utterances": int(labels.sum()), "raw_visual_valid": int((labels & raw).sum()),
            "raw_visual_missing": int((labels & ~raw).sum()), "frozen_visual_valid": int((labels & common).sum()),
            "frozen_visual_missing": int((labels & ~common).sum())}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def show(row, metric):
    if row["status"] != "measured":
        return "N/A"
    return f"{row[f'{metric}_mean']:.2f} ± {row[f'{metric}_sd']:.2f}"


def table_rows(summary, dataset, f1_first=False):
    ordering = (("m3net", "Clean"), ("m3net", "Corrupted"), ("cmerc", "Clean"), ("cmerc", "Corrupted")) if f1_first else (
        ("m3net", "Clean"), ("cmerc", "Clean"), ("m3net", "Corrupted"), ("cmerc", "Corrupted"))
    return [next(r for r in summary if (r["dataset"], r["model"], r["condition"], r["cohort"]) ==
                 (dataset, model, condition, "all_known")) for model, condition in ordering]


def write_tables(out, summary, coverage):
    md = ["# 冻结模型 Test 指标表", "",
          "所有 Clean 数值来自五个原验证集选模权重的归档 Test 预测。表中为五 Seed 均值 ± 样本标准差（ddof=1）。Corrupted 全量 Test 尚未运行，统一标为 N/A。", ""]
    tex = ["% Include \\usepackage{booktabs,graphicx} in the preamble.",
           "% Five seeds. Entries are mean plus/minus sample standard deviation (ddof=1).",
           "% N/A indicates no full corrupted Test run. CEL uses the probability definition.", ""]
    names = ("分类性能", "分类别 F1", "置信度校准")
    en = ("classification", "per-class F1", "confidence calibration")
    for i, (name, english) in enumerate(zip(names, en, strict=True), start=1):
        md += [f"## 表 {i}　{name}", ""]
        for dataset in GROUPS:
            if i == 1:
                headings, metric = ("Accuracy", "Weighted-F1", "Macro-F1"), CLASSIFICATION
            elif i == 2:
                headings, metric = tuple(n.title() for n in CLASSES[dataset]), tuple(f"f1_{n}" for n in CLASSES[dataset])
            else:
                headings, metric = ("Weighted-F1", "CEL", "ECE ↓", "MCE ↓", "RMSCE ↓", "AUROC ↑", "AUPRC ↑"), (
                    "weighted_f1", "cel_probability", *CALIBRATION)
            titles = ("模型与条件", *headings)
            md += [f"### {dataset}", "", "| " + " | ".join(titles) + " |",
                   "| --- | " + " | ".join("---:" for _ in headings) + " |"]
            units = r"Percentages except CEL, a total on the probability scale." if i == 3 else r"Scores are percentages."
            tex += ["\\begin{table*}[t]", "\\centering",
                    f"\\caption{{{dataset} Test {english}. Mean $\\pm$ sample standard deviation over five seeds. {units}}}",
                    f"\\label{{tab:{dataset.lower()}-test-{i}}}",
                    "\\resizebox{\\textwidth}{!}{%" if len(headings) >= 6 else "",
                    "\\begin{tabular}{l" + "r" * len(headings) + "}", "\\toprule"]
            latex_heads = tuple(h.replace("↓", r"$\downarrow$").replace("↑", r"$\uparrow$") for h in headings)
            tex += [" & ".join(("Model / condition", *latex_heads)) + r" \\", "\\midrule"]
            for row in table_rows(summary, dataset, f1_first=i == 2):
                label = f"{MODEL[row['model']]} {row['condition']}"
                values = [show(row, m) for m in metric]
                md.append("| " + " | ".join((label, *values)) + " |")
                latex = [v if v == "N/A" else "$" + v.replace("±", r"\pm") + "$" for v in values]
                tex.append(" & ".join((label.replace("M³Net", r"M$^3$Net"), *latex)) + r" \\")
            md += [""]
            tex += ["\\bottomrule", "\\end{tabular}", "}" if len(headings) >= 6 else "",
                    "\\end{table*}", ""]
        if i == 3:
            md += ["Weighted-F1 是分类参照列。除 CEL 为总量外，表中指标均用百分数。CEL 为论文概率尺度，发布实现使用的对数概率尺度另列于 CSV。ECE、MCE、RMSCE 使用 15 个等宽置信度箱。AUROC、AUPRC 以预测正确性为目标，使用 Top-1 Softmax 置信度。", ""]
    md += ["## 计分样本与视觉覆盖", "",
           "| 数据集 | Test 总话语 | 已知标签话语 | 原始重建视觉有效 | 冻结视觉掩码有效且标签已知 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for dataset, values in coverage.items():
        md.append(f"| {dataset} | {values['test_utterances']} | {values['test_known_utterances']} | "
                  f"{values['raw_visual_valid']} | {values['scored_visual_valid']} |")
    md += ["", "V、TV、AV、TAV 应在对应条件中报告 Clean/Corrupted 共用的实际视觉有效样本数。"
           "本次尚无此类 Test 配对，各条件的实际数均为 N/A。固定视觉掩码下的 Clean 参考值见 CSV 中的 `common_visual_known`。",
           "", "[计算口径与审计](METRIC_AND_DATA_AUDIT.md) · [逐 Seed 指标](per_seed_metrics.csv) · [汇总指标](summary_metrics.csv)", ""]
    (out / "TABLES.md").write_text("\n".join(md), encoding="utf-8")
    (out / "TABLES.tex").write_text("\n".join(tex), encoding="utf-8")


def generate(out, asset_root):
    payload = subprocess.check_output(["git", "show", f"{INDEX_REVISION}:{INDEX_PATH}"], cwd=REPO)
    historical = json.loads(payload)
    archived_root = Path(historical["canonical"]["path"]).parent.parent

    def paths(record):
        relative = Path(record["path"]).relative_to(archived_root)
        path = asset_root / relative
        require(sha256(path) == record["sha256"] and ("bytes" not in record or path.stat().st_size == record["bytes"]),
                f"Asset bytes differ from the frozen record: {relative}")
        return path

    require(historical["base_revisions"] == EXPECTED_COMMIT and tuple(historical["seeds"]) == SEEDS,
            "Frozen publication or Seed lineage changed")
    canonical_sha = sha256(paths(historical["canonical"]))
    all_runs, all_rows, coverage = [], [], {}
    for dataset, group in GROUPS.items():
        source = historical["datasets"][group]
        publications, original_sources = [], {}
        for item in source["sources"]:
            relative = Path(item["path"]).relative_to(archived_root).as_posix()
            published = subprocess.check_output(["git", "show", f"{item['commit']}:{relative}"], cwd=REPO)
            require(hashlib.sha256(published).hexdigest() == item["sha256"], "Original publication mismatch")
            publications.append({"revision": item["commit"], "file": relative, "sha256": item["sha256"]})
            original_sources[item["commit"]] = json.loads(published)
        check_publication(dataset, source, original_sources)
        labels, keys, masks, raw, common = prepare_group(source, paths, canonical_sha)
        for model in RUNS:
            for seed in SEEDS:
                rows, proof = seed_metrics(dataset, source, seed, model, paths, labels, keys, masks, canonical_sha)
                all_rows.extend(rows)
                all_runs.append(proof)
        coverage[dataset] = {**{key: source[key] for key in
                               ("test_dialogues", "test_utterances", "test_known_utterances", "test_keys_sha256",
                                "known_keys_sha256")},
                             "raw_visual_valid": int(raw.sum()), "frozen_visual_valid": int(common.sum()),
                             "scored_visual_valid": int(masks["common_visual_known"].sum()),
                             "scored_visual_keys_sha256": keys_sha([key for key, use in
                                 zip(keys, masks["common_visual_known"], strict=True) if use]),
                             "source_publications": publications,
                             "test_lock_sha256": source["test_lock"]["sha256"],
                             "test_reference_features_sha256": source["ref_test_feature_shard"]["sha256"],
                             "test_modal_feature_sha256": {mode: value["sha256"] for mode, value in
                                 source["test_binding"]["sources"].items()}}
        if dataset == "MELD":
            by_class = [coverage_row({"emotion": name.title()}, labels == i, raw, common)
                        for i, name in enumerate(CLASSES[dataset])]
            dialogues = np.asarray([key[0] for key in keys])
            by_dialogue = [coverage_row({"dialogue_id": d}, dialogues == d, raw, common)
                           for d in dict.fromkeys(dialogues.tolist())]
            write_csv(out / "MELD_TEST_VISUAL_BY_CLASS.csv", by_class)
            write_csv(out / "MELD_TEST_VISUAL_BY_DIALOGUE.csv", by_dialogue)
    require(coverage["MELD"]["raw_visual_valid"] == 1034 and coverage["MELD"]["scored_visual_valid"] == 1008,
            "Frozen MELD Test visual support changed")
    summary = summarize(all_rows)
    write_csv(out / "per_seed_metrics.csv", all_rows)
    write_csv(out / "summary_metrics.csv", summary)
    write_tables(out, summary, coverage)
    registry = {"scope": "frozen clean test archived predictions only", "canonical_split_sha256": canonical_sha,
                "input_metadata_index_revision": INDEX_REVISION,
                "input_metadata_index_sha256": hashlib.sha256(payload).hexdigest(), "datasets": coverage,
                "runs": all_runs, "source_code_sha256": sha256(Path(__file__)),
                "n_test_forwards": 0, "n_corrupted_test_runs": 0, "model_training_runs": 0}
    (out / "SOURCE_HASHES.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--asset-root", type=Path, default=REPO, help="Root of the archived repository layout")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    generate(args.output, args.asset_root.resolve())


if __name__ == "__main__":
    main()
