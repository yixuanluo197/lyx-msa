"""Verify and summarize Canonical Train/Validation IEMOCAP Conv3D runs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
REPORTS = Path(__file__).resolve().parent
RUNTIME = ROOT / "features_reconstructed_v2/iemocap_optimization"
HISTORICAL = REPORTS.parent / "formal/iemocap/TRAINING_EVIDENCE.json"
HISTORICAL_SHA256 = "631ebf588b96880cc5ce7cad7b41d5c40271edd6ca5dc80a64aac63f9df18c98"
CANONICAL = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
CLASS_ORDER = ("hap", "sad", "neu", "ang", "exc", "fru")
MAIN_METRICS = ("accuracy", "macro_f1", "weighted_f1")
CONFIG_FIELDS = (
    "resolution", "fps", "frames", "window_stride", "width", "lr", "class_weight",
    "readout_dropout", "weight_decay", "batch_size", "amp", "epochs", "min_epochs", "patience",
)
ARCHIVE_ARTIFACTS = {
    "weights_sha256": "frozen_best.npz",
    "checkpoint_best_sha256": "checkpoint_best.pt",
    "checkpoint_last_sha256": "checkpoint_last.pt",
    "epoch_metrics_sha256": "epoch_metrics.jsonl",
}
ARTIFACTS = ("effective.json", "epochs.jsonl", "selected_weights.npz", "checkpoint_best.pt", "checkpoint_last.pt")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_epochs(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def verify(path, expected, *, required=True):
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(f"Invalid SHA-256 listed for {path}")
    if not required and not path.is_file():
        return False
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return True


def compute_metrics(confusion):
    n_classes = len(CLASS_ORDER)
    if (len(confusion) != n_classes or any(len(row) != n_classes for row in confusion)
            or any(type(count) is not int or count < 0 for row in confusion for count in row)):
        raise ValueError("Expected a six-by-six nonnegative integer confusion matrix")
    support = [sum(row) for row in confusion]
    predicted = [sum(column) for column in zip(*confusion)]
    correct = [confusion[i][i] for i in range(n_classes)]
    if not all(support):
        raise ValueError("All six classes must be represented in every observed split")
    precision = [tp / max(count, 1) for tp, count in zip(correct, predicted)]
    recall = [tp / count for tp, count in zip(correct, support)]
    f1 = [2 * tp / max(actual + guess, 1) for tp, actual, guess in zip(correct, support, predicted)]
    return {
        "accuracy": sum(correct) / sum(support),
        "macro_f1": statistics.mean(f1),
        "weighted_f1": sum(value * count for value, count in zip(f1, support)) / sum(support),
        "precision": precision, "recall": recall, "class_f1": f1,
        "support": support, "predicted": predicted, "confusion": confusion,
    }


def audit_metrics(report, expected_total, identifier):
    actual = compute_metrics(report["confusion"])
    for name in MAIN_METRICS:
        if not math.isclose(actual[name], report[name], abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"{identifier}: {name} does not match confusion-derived result")
    for name in ("precision", "recall", "class_f1"):
        if name in report and (len(report[name]) != len(CLASS_ORDER)
                               or any(not math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
                                      for a, b in zip(report[name], actual[name]))):
            raise ValueError(f"{identifier}: {name} does not match confusion-derived result")
    if sum(actual["support"]) != expected_total:
        raise ValueError(f"{identifier}: utterance denominator differs from effective dataset count")
    for name in ("support", "predicted"):
        if name in report and report[name] != actual[name]:
            raise ValueError(f"{identifier}: {name} does not match confusion-derived counts")
    return {**report, **actual}


def validate_history(epochs, selected, counts, name):
    if [row["epoch"] for row in epochs] != list(range(1, len(epochs) + 1)):
        raise ValueError(f"{name}: missing or unordered epochs")
    best = max(epochs, key=lambda row: (row["validation"]["macro_f1"], row["validation"]["weighted_f1"], -row["epoch"]))
    if best != selected:
        raise ValueError(f"{name}: selected epoch does not match the documented ranking or receipt")
    for row in epochs:
        for split in ("train", "validation"):
            if split in row:
                identity = f"{name} epoch {row['epoch']} {split}"
                row[split] = audit_metrics(row[split], counts[split], identity)
                for loss in ("loss", "weighted_loss"):
                    if loss in row[split] and (not math.isfinite(row[split][loss]) or row[split][loss] < 0):
                        raise ValueError(f"{identity}: invalid {loss}")

def historic_runs(require_artifacts):
    verify(HISTORICAL, HISTORICAL_SHA256)
    archive = read_json(HISTORICAL)
    result = []
    for profile, block in archive["profiles"].items():
        pixels = int(profile.removesuffix("px"))
        protocol_name = "protocol_48px.json" if pixels == 48 else "protocol.json"
        protocol_path = HISTORICAL.with_name(protocol_name)
        verify(protocol_path, block["protocol_sha256"])
        protocol = read_json(protocol_path)
        if protocol["class_order"] != list(CLASS_ORDER):
            raise ValueError(f"{profile}: historic class order differs")
        for width, run in block["candidates"].items():
            name = f"v2_{pixels}px_{width}d"
            epochs = run["epochs"]
            selected = run["selected"]
            directory = ROOT / run["run"]
            receipt_path = directory / "training_receipt.json"
            receipt_available = verify(receipt_path, run["receipt_sha256"], required=require_artifacts)
            for key, artifact in ARCHIVE_ARTIFACTS.items():
                verify(directory / artifact, run["artifacts"][key], required=require_artifacts)
            if receipt_available:
                receipt = read_json(receipt_path)
                if (receipt["selected"] != selected or receipt["epochs_completed"] != protocol["epochs"]
                        or receipt["validation_usable"] != sum(block["validation_target_counts"])
                        or any(receipt[key] != value for key, value in run["artifacts"].items())):
                    raise ValueError(f"{name}: archive and historical receipt disagree")
            if (directory / "epoch_metrics.jsonl").is_file():
                if read_epochs(directory / "epoch_metrics.jsonl") != epochs:
                    raise ValueError(f"{name}: archive and historical epoch data disagree")
            counts = {"validation": sum(block["validation_target_counts"])}
            validate_history(epochs, selected, counts, name)
            config = {"resolution": pixels, "fps": 8, "frames": 16, "window_stride": 8,
                      "width": int(width), "lr": protocol["learning_rate"], "class_weight": "sqrt_inverse",
                      "readout_dropout": 0, "weight_decay": protocol["weight_decay"],
                      "batch_size": protocol["batch_size"], "amp": True, "epochs": protocol["epochs"]}
            if len(epochs) != config["epochs"]:
                raise ValueError(f"{name}: historical checkpoint history is incomplete")
            result.append({
                "name": name, "stage": "v2_history", "config": config, "epochs": epochs,
                "seed": protocol["seed"], "best_epoch": selected["epoch"], "parameters": run["model_parameters"],
                "receipt_sha256": run["receipt_sha256"], "epoch_sha256": run["artifacts"]["epoch_metrics_sha256"],
                "weights_sha256": run["artifacts"]["weights_sha256"], "cache_receipt_sha256": block["cache_receipt_sha256"],
            })
    return result


def completed_run(runtime, name, require_artifacts):
    if re.fullmatch(r"[a-zA-Z0-9_]+", name) is None:
        raise ValueError(f"Invalid run name: {name}")
    directory = runtime / "runs" / name
    receipt_path = directory / "training_receipt.json"
    receipt = read_json(receipt_path)
    checked = []
    for artifact in ARTIFACTS:
        required = require_artifacts or artifact in {"effective.json", "epochs.jsonl"}
        if verify(directory / artifact, receipt["sha256"][artifact], required=required):
            checked.append(artifact)
    config = read_json(directory / "effective.json")
    counts = config["usable_rows"]
    if (receipt["effective"] != config or config["class_order"] != list(CLASS_ORDER)
            or config["name"] != name or config["canonical_sha256"] != CANONICAL
            or config["test_used"] is not False or set(counts) != {"train", "validation"}):
        raise ValueError(f"{name}: mismatched effective configuration, scope or split")
    logs = runtime / "logs"
    status = logs / f"{name}.exit"
    if status.is_file() and status.read_text().strip() != "0":
        finalize_status = logs / f"{name}_finalize.exit"
        if (status.read_text().strip() != "1" or not finalize_status.is_file()
                or finalize_status.read_text().strip() != "0"
                or "Unsupported operand 71" not in (logs / f"{name}.log").read_text(encoding="utf-8")):
            raise ValueError(f"{name}: unsuccessful training status or unverified checkpoint export recovery")
    if (directory / "exit_code").is_file() and (directory / "exit_code").read_text().strip() != "0":
        raise ValueError(f"{name}: unsuccessful run status")
    origin_config = runtime / "configs" / f"{name}.json"
    if origin_config.is_file():
        verify(origin_config, config["experiment_config_sha256"])
    epochs = read_epochs(directory / "epochs.jsonl")
    stop_epoch, best = receipt["epochs_completed"], receipt["best"]
    if not 0 < len(epochs) == stop_epoch <= config["epochs"]:
        raise ValueError(f"{name}: completed epochs and configured budget disagree")
    stopped_early = stop_epoch < config["epochs"]
    if receipt["early_stopped"] is not stopped_early:
        raise ValueError(f"{name}: early stop flag and history disagree")
    if stopped_early and (stop_epoch < config["min_epochs"] or stop_epoch - best["epoch"] < config["patience"]):
        raise ValueError(f"{name}: run ended before checkpoint patience")
    validate_history(epochs, best, counts, name)
    return {
        "name": name, "stage": config["stage"], "config": config, "epochs": epochs, "seed": config["seed"],
        "best_epoch": best["epoch"], "parameters": config["parameters"], "receipt_sha256": sha256(receipt_path),
        "epoch_sha256": receipt["sha256"]["epochs.jsonl"], "weights_sha256": receipt["sha256"]["selected_weights.npz"],
        "cache_receipt_sha256": config["cache_receipt_sha256"], "verified_artifacts": checked,
    }


def majority_baseline(anchor):
    # The class decision is fitted from Train and then scored on Validation.
    train_counts = anchor["config"]["train_counts"]
    if train_counts != anchor["epochs"][0]["train"]["support"]:
        raise ValueError("Train support disagrees with the baseline fit")
    index = max(range(len(CLASS_ORDER)), key=train_counts.__getitem__)
    val_counts = anchor["epochs"][0]["validation"]["support"]
    confusion = [[count if j == index else 0 for j in range(len(CLASS_ORDER))] for count in val_counts]
    return {
        "name": f"train_majority_{CLASS_ORDER[index]}", "stage": "baseline", "seed": None, "best_epoch": 0,
        "epochs": [{"epoch": 0, "validation": compute_metrics(confusion)}], "config": {},
        "receipt_sha256": anchor["receipt_sha256"], "epoch_sha256": anchor["epoch_sha256"],
        "cache_receipt_sha256": anchor["cache_receipt_sha256"], "majority_label": CLASS_ORDER[index],
        "train_class_support": dict(zip(CLASS_ORDER, train_counts)),
    }


def picked(run):
    return run["epochs"][max(run["best_epoch"] - 1, 0)]


def ablation_rows(runs, baseline, confirmation):
    confirmation_names = {name for group in confirmation.values() for name in group}
    baseline_metrics = picked(baseline)["validation"]
    for run in runs:
        row = picked(run)
        train, validation, last = row.get("train", {}), row["validation"], run["epochs"][-1]
        yield {
            "run": run["name"], "stage": run["stage"], "paired_confirmation": run["name"] in confirmation_names,
            "seed": run["seed"], **{key: run["config"].get(key, 0 if key == "readout_dropout" else None) for key in CONFIG_FIELDS},
            "parameters": run.get("parameters"), "epochs_completed": len(run["epochs"]) if run["best_epoch"] else 0,
            "best_epoch": row["epoch"], "train_accuracy": train.get("accuracy"),
            "train_macro_f1": train.get("macro_f1"), "train_weighted_f1": train.get("weighted_f1"),
            "train_ce": train.get("loss"), "train_weighted_ce": train.get("weighted_loss"),
            "historical_train_batch_weighted_loss": row.get("train_loss"),
            "validation_ce": validation.get("loss"), "validation_weighted_ce": validation.get("weighted_loss"),
            "validation_utterances": sum(validation["support"]), "validation_windows": validation.get("windows"),
            **{f"validation_{metric}": validation[metric] for metric in MAIN_METRICS},
            **{f"delta_vs_majority_{metric}_pp": 100 * (validation[metric] - baseline_metrics[metric])
               for metric in MAIN_METRICS},
            "last_train_ce": last.get("train", {}).get("loss"),
            "last_validation_ce": last["validation"].get("loss"),
            "last_validation_macro_f1": last["validation"]["macro_f1"],
            "amp_skips": sum(epoch.get("train", {}).get("amp_skips", 0) for epoch in run["epochs"])
            if "train" in row else None,
            "receipt_sha256": run["receipt_sha256"], "epoch_metrics_sha256": run["epoch_sha256"],
            "cache_receipt_sha256": run["cache_receipt_sha256"], "weights_sha256": run.get("weights_sha256"),
        }


def class_rows(runs):
    for run in runs:
        for epoch in run["epochs"]:
            for role in ("train", "validation"):
                if role not in epoch:
                    continue
                result = epoch[role]
                for i, emotion in enumerate(CLASS_ORDER):
                    yield {
                        "run": run["name"], "stage": run["stage"], "seed": run["seed"], "epoch": epoch["epoch"],
                        "selected_epoch": epoch["epoch"] == run["best_epoch"], "split": role,
                        "evaluation": "online_sampled_train_windows" if role == "train" else "utterance",
                        "emotion": emotion, "support": result["support"][i], "predicted": result["predicted"][i],
                        "true_positive": result["confusion"][i][i], "precision": result["precision"][i],
                        "recall": result["recall"][i], "f1": result["class_f1"][i],
                        **{f"pred_{target}": result["confusion"][i][j] for j, target in enumerate(CLASS_ORDER)},
                        **{f"split_{metric}": result[metric] for metric in MAIN_METRICS},
                        "utterance_ce": result.get("loss"), "utterance_weighted_ce": result.get("weighted_loss"),
                        "historical_train_batch_weighted_loss": epoch.get("train_loss"),
                    }


def finite_stats(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
            "min": min(values), "max": max(values)}


def training_diagnostics(run):
    train_epochs = [row["train"] for row in run["epochs"]]
    result = {"optimizer_steps_attempted": sum(
        math.ceil(epoch["windows"] / run["config"]["batch_size"]) for epoch in train_epochs),
        "amp_skips": sum(epoch["amp_skips"] for epoch in train_epochs),
        "amp_end_scales": [epoch["amp_end_scale"] for epoch in train_epochs],
        "gradient_norm_probes": {},
    }
    probes = [probe for epoch in train_epochs for probe in epoch.get("gradient_norm_first_last", [])]
    for layer in ("spatio_temporal", "dense", "classifier"):
        values = [probe[layer] for probe in probes]
        finite = [value for value in values if value is not None]
        result["gradient_norm_probes"][layer] = {
            "finite": len(finite), "nonfinite": len(values) - len(finite), "zero": finite.count(0),
            "median_finite": statistics.median(finite) if finite else None,
            "min_finite": min(finite) if finite else None, "max_finite": max(finite) if finite else None,
        }
    return result


def confirm_groups(cohort, names_by_width, fixed_seeds, baseline):
    if not names_by_width:
        return {}
    selected = {}
    match_fields = tuple(field for field in CONFIG_FIELDS if field != "width") + ("cache_receipt_sha256",)
    for width, names in names_by_width.items():
        runs = [cohort[name] for name in names]
        if any(run["config"]["width"] != width for run in runs) or {run["seed"] for run in runs} != set(fixed_seeds):
            raise ValueError(f"{width}d confirmation requires that width and exactly three fixed distinct seeds")
        selected[width] = {run["seed"]: run for run in runs}
    matched = [run["config"] for group in selected.values() for run in group.values()]
    if any(any(cfg.get(key, 0) != matched[0].get(key, 0) for key in match_fields) for cfg in matched[1:]):
        raise ValueError("Confirmation configurations differ beyond readout width and seed")
    baseline_result = picked(baseline)["validation"]
    fresh = [seed for seed in fixed_seeds
             if all(group[seed]["stage"] == "paired_confirmation" for group in selected.values())]
    summaries = {}
    for width, group in selected.items():
        by_seed = {}
        for seed in fixed_seeds:
            run = group[seed]
            val = picked(run)["validation"]
            by_seed[seed] = {
                "run": run["name"], "best_epoch": run["best_epoch"], "values": {key: val[key] for key in MAIN_METRICS},
                "class_f1": dict(zip(CLASS_ORDER, val["class_f1"])), "validation_ce": val["loss"],
                "confusion": val["confusion"], "epochs_completed": len(run["epochs"]),
                "reused_from_screening": run["stage"] != "paired_confirmation",
                "beats_all_majority_metrics": all(val[key] > baseline_result[key] for key in MAIN_METRICS),
                "weights_sha256": run["weights_sha256"],
            }
        metrics = {name: finite_stats([row["values"][name] for row in by_seed.values()]) for name in MAIN_METRICS}
        classes = {emotion: finite_stats([row["class_f1"][emotion] for row in by_seed.values()]) for emotion in CLASS_ORDER}
        summaries[width] = {
            "by_seed": by_seed, "metrics": metrics, "per_class_f1": classes,
            "fresh_paired_seed_metrics": {
                key: finite_stats([by_seed[seed]["values"][key] for seed in fresh]) for key in MAIN_METRICS
            } if len(fresh) >= 2 else None,
            "three_seed_majority_gate_passed": all(row["beats_all_majority_metrics"] for row in by_seed.values()),
        }
    return {
        "groups": summaries, "fresh_paired_seeds": fresh,
        "matched_config": {key: matched[0].get(key, 0) for key in match_fields},
        "paired_delta_512_minus_100": {
            key: finite_stats([summaries[512]["by_seed"][seed]["values"][key] -
                               summaries[100]["by_seed"][seed]["values"][key] for seed in fixed_seeds])
            for key in MAIN_METRICS
        },
    }


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--output", type=Path, default=REPORTS)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--anchor", default="anchor_100")
    parser.add_argument("--confirm-100", nargs=3)
    parser.add_argument("--confirm-512", nargs=3)
    parser.add_argument("--verify-all-artifacts", action="store_true",
                        help="Require and re-hash binaries as well as mandatory available run metadata")
    args = parser.parse_args()
    if len(args.runs) != len(set(args.runs)):
        parser.error("Run names cannot repeat")
    if bool(args.confirm_100) != bool(args.confirm_512):
        parser.error("Pass both paired confirmation groups or neither")
    confirmation = {100: args.confirm_100, 512: args.confirm_512} if args.confirm_100 else {}
    if set(confirmation.get(100, []) + confirmation.get(512, [])) - set(args.runs):
        parser.error("Confirmation run names must also be enumerated in --runs")
    if args.anchor not in args.runs:
        parser.error("Anchor must be included in --runs")
    verify(ROOT / "canonical_split/canonical_split_manifest.json", CANONICAL)
    cohort = {name: completed_run(args.runtime, name, args.verify_all_artifacts) for name in args.runs}
    baseline = majority_baseline(cohort[args.anchor])
    historic = historic_runs(args.verify_all_artifacts)
    for run in (*historic, *cohort.values()):
        if any(epoch["validation"]["support"] != picked(baseline)["validation"]["support"] for epoch in run["epochs"]):
            raise ValueError(f"{run['name']}: Validation class supports differ, which prevents direct comparison")
    protocol = read_json(REPORTS / "protocol.json")
    summary = {
        "class_order": CLASS_ORDER, "test_used": False, "canonical_sha256": CANONICAL,
        "baseline": {"name": baseline["name"], "train_class_support": baseline["train_class_support"],
                     **picked(baseline)["validation"]},
        "new_runs": [
            {**{key: run[key] for key in ("name", "stage", "seed", "best_epoch", "receipt_sha256", "epoch_sha256",
                                         "weights_sha256", "cache_receipt_sha256", "verified_artifacts")},
             "training_diagnostics": training_diagnostics(run)}
            for run in cohort.values()
        ],
        "confirmation": confirm_groups(cohort, confirmation, protocol["confirmation"]["fixed_seeds"], baseline),
    }
    runs = [baseline, *historic, *cohort.values()]
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary or args.runtime / "results_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "IEMOCAP_3DCNN_ABLATION_RESULTS.csv", ablation_rows(runs, baseline, confirmation))
    write_csv(args.output / "IEMOCAP_3DCNN_CLASS_ANALYSIS.csv", class_rows(runs))
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified and summarized {len(cohort)} new runs, {len(historic)} historical runs and the Train-majority baseline")


if __name__ == "__main__":
    main()
