"""Verify all diagnostic runs, preserved history, and lightweight deliverables."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import read_json, sha256
from hybrid_feature_reproduction import data as identities, evaluate as hybrid
from iemocap_denseface_reproduction.evaluate import keys_sha256, write_exclusive

from .evaluate_epoch import select_best
from .train_cmerc_test_selected import ASSETS, CRITERION, DIR, LOCAL, record


def read_rows(path):
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify_run(group_key, group, seed, source, targets):
    output = LOCAL / "runs" / group_key / seed
    history = read_rows(output / "epochs.jsonl")
    selection = read_json(output / "selection.json")
    row = select_best(history)
    expected = {"group": group_key, "seed": int(seed), "model": "cmerc", "dataset": group["dataset"],
                "criterion": CRITERION, "selected_epoch": row["epoch"], "epochs_completed": group["epochs"],
                "weighted_f1": row["test"]["weighted_f1"], "selected_predictions_sha256": row["predictions_sha256"],
                "difficulty": source["cmerc"]["difficulty"], "m3net_checkpoint_sha256": source["m3net"]["checkpoint_sha256"],
                "gradients_roles": ["train"], "test_participated_in_epoch_selection": True,
                "validation_participated_in_epoch_selection": False, "source_assets_sha256": sha256(ASSETS),
                "known_keys_sha256": group["known_keys_sha256"], "training_mode": "fresh_cmerc_only"}
    if len(history) != group["epochs"] or any(selection[k] != v for k, v in expected.items()):
        raise ValueError(f"Invalid diagnostic selection: {group_key}/{seed}")
    for filename, digest in (("checkpoint_best.pt", "checkpoint_sha256"),
                             ("checkpoint_last.pt", "last_checkpoint_sha256"),
                             ("effective.json", "effective_config_sha256"), ("epochs.jsonl", "epochs_sha256")):
        if sha256(output / filename) != selection[digest]:
            raise ValueError(f"Invalid diagnostic artifact: {output / filename}")
    if (sha256(source["m3net"]["checkpoint"]) != source["m3net"]["checkpoint_sha256"]
            or sha256(source["m3net"]["effective_config"]) != source["m3net"]["effective_config_sha256"]
            or sha256(source["m3net"]["selection"]) != source["m3net"]["selection_sha256"]
            or sha256(source["difficulty"]["path"]) != selection["difficulty"]["sha256"]
            or sha256(source["m3net"]["test_predictions"]["path"]) != source["m3net"]["test_predictions"]["sha256"]
            or sha256(source["m3net"]["test_metrics"]["path"]) != source["m3net"]["test_metrics"]["sha256"]):
        raise ValueError(f"Historical M³Net or Difficulty changed: {group_key}/{seed}")
    source_run = Path(source["cmerc"]["checkpoint"]).parent
    old_history = read_rows(source_run / "epochs.jsonl")
    if sha256(source_run / "epochs.jsonl") != source["cmerc"]["epochs_sha256"] or len(old_history) != len(history):
        raise ValueError(f"Historical CMERC epoch reference changed: {group_key}/{seed}")
    predictions = {}
    checks = ("train_batches", "train_dialogues", "train_utterances", "train_supervised", "course_ratio")
    highest, earliest = -1., None
    for old, current in zip(old_history, history, strict=True):
        epoch = current["epoch"]
        if current["test"]["weighted_f1"] > highest:
            highest, earliest = current["test"]["weighted_f1"], epoch
        if (any(old[name] != current[name] for name in checks) or current["chosen_epoch"] != earliest
                or current["test"]["rows"] != group["test_known_utterances"]):
            raise ValueError(f"Training partition, Test denominator or running selection differs: {group_key}/{seed}/{epoch}")
        file = output / "predictions" / f"epoch_{epoch:03d}.npz"
        value = record(file)
        if value["sha256"] != current["predictions_sha256"]:
            raise ValueError(f"Unverified diagnostic prediction digest: {file}")
        with np.load(file, allow_pickle=False) as arrays:
            keys = [hybrid.source_key(*item) for item in zip(*(arrays[k] for k in identities.TEXT_KEYS), strict=True)]
            known, scores = arrays["known"], arrays["log_probabilities"]
            if (keys_sha256(keys) != group["test_keys_sha256"] or known.dtype != np.bool_
                    or not np.array_equal(known, targets >= 0)
                    or keys_sha256([key for key, keep in zip(keys, known, strict=True) if keep]) != group["known_keys_sha256"]
                    or scores.shape != (group["test_utterances"], 6 if group["dataset"] == "IEMOCAP" else 7)
                    or not np.isfinite(scores).all()
                    or not np.allclose(np.exp(scores.astype(np.float64)).sum(axis=-1), 1, atol=2e-6, rtol=0)):
                raise ValueError(f"Predicted Test keys, masks or scores changed: {file}")
            # Independently derive the selection metric directly from the stored confusion counts.
            labels, prediction = targets[known], scores[known].argmax(axis=1)
            classes = scores.shape[1]
            confusion = np.bincount(classes * labels + prediction, minlength=classes**2).reshape(classes, classes)
            support = confusion.sum(axis=1)
            f1 = 2 * confusion.diagonal() / np.maximum(support + confusion.sum(axis=0), 1)
            w_f1 = 100 * float((f1 @ support) / support.sum())
            if abs(w_f1 - current["test"]["weighted_f1"]) > 1e-10:
                raise ValueError(f"Independent reserved Test W-F1 replay disagrees: {file}")
        predictions[str(epoch)] = value
    return {"selected_epoch": row["epoch"], "selection": record(output / "selection.json"),
            "effective_config": record(output / "effective.json"), "epochs": record(output / "epochs.jsonl"),
            "best_checkpoint": record(output / "checkpoint_best.pt"), "last_checkpoint": record(output / "checkpoint_last.pt"),
            "predictions": predictions,
            "max_abs_train_loss_difference_from_historical_trajectory": max(
                abs(a["train"]["loss"] - b["train"]["loss"]) for a, b in zip(old_history, history, strict=True))}


def verify():
    archived = read_json(ASSETS)
    config_path = DIR / "manifests/DIAGNOSTIC_CONFIG.json"
    prescribed = read_json(config_path)
    launch = read_json(LOCAL / "launcher/COMPLETE.json")
    if (launch["completed"] != 10 or launch["cmerc_trainings"] != 10 or launch["m3net_trainings"] != 0
            or launch["source_assets_sha256"] != sha256(ASSETS) or prescribed["source_assets_sha256"] != sha256(ASSETS)
            or prescribed["selection"]["criterion"] != CRITERION):
        raise ValueError("Diagnostic launch roster or experiment count differs")
    post = LOCAL / "POST_RUN_SOURCE_ASSETS.json"
    if sha256(post) != sha256(ASSETS):
        raise ValueError("Reaudited historical assets differ from the pre-run manifest")
    entries = {}
    for group, data in archived["datasets"].items():
        entries[group] = {}
        label_file = Path(data["label_file"]["path"])
        if sha256(label_file) != data["label_file"]["sha256"] or label_file.stat().st_mode & 0o077:
            raise ValueError(f"The original private Test label seal changed: {group}")
        label_record = read_json(label_file)
        if data["label_schema"] == "av":
            label_record = label_record["datasets"][data["dataset"]]
            labels = np.asarray(label_record["raw"], dtype=np.int64)
        else:
            labels = np.asarray(label_record["masked"], dtype=np.int64)
        if label_record["keys_sha256"] != data["test_keys_sha256"]:
            raise ValueError(f"Diagnostic Test target key digest changed: {group}")
        for seed, source in data["seeds"].items():
            code = LOCAL / "launcher" / f"{group}_{seed}" / "exit_code"
            if code.read_text().strip() != "0":
                raise ValueError(f"Diagnostic worker failed: {code}")
            entries[group][seed] = verify_run(group, data, seed, source, labels)
            actual = read_json(entries[group][seed]["effective_config"]["path"])
            if actual["config"] != prescribed["groups"][group]["historical_training_configuration_by_seed"][seed]:
                raise ValueError(f"Published diagnostic configuration differs from the executed run: {group}/{seed}")
    expected = [DIR / group / name for group, name in product(entries, ("EPOCH_METRICS.csv", "SELECTED_EPOCHS.csv",
                                                                        "SEED_SUMMARY.csv", "TEST_WF1_CURVES.svg"))]
    expected += [DIR / "results/VALIDATION_VS_TEST_SELECTION.csv", DIR / "reports/FINAL_REPORT.md",
                 DIR / "README.md", DIR / "PROTOCOL.md", ASSETS, config_path]
    if not all(path.is_file() for path in expected):
        raise FileNotFoundError("One or more required lightweight diagnostic deliverables are absent")
    for group, count in (("iemocap_d", 400), ("meld_minmax_b", 200)):
        with (DIR / group / "EPOCH_METRICS.csv").open(encoding="utf-8", newline="") as handle:
            if len(list(csv.DictReader(handle))) != count:
                raise ValueError(f"Reported Epoch metric rows mismatch: {group}")
    publish = [path for path in sorted(DIR.rglob("*"))
               if path.is_file() and not path.is_relative_to(LOCAL) and "__pycache__" not in path.parts
               and path.name != "SHA256_MANIFEST.json"]
    report = {"experiment": "CMERC_TEST_SELECTED_DIAGNOSTIC", "status": "COMPLETE_DIAGNOSTIC",
              "canonical_sha256": archived["canonical_sha256"], "source_assets": record(ASSETS),
              "post_run_source_audit": record(post), "cmerc_trainings": 10, "m3net_trainings": 0,
              "m3net_test_evaluations": 0, "test_epoch_metrics": 600, "actual_train_gradients": "Canonical Train only",
              "independent_cmerc_epoch_weighted_f1_replays": 600,
              "test_selected_cmerc_only": True, "runs": entries,
              "published": {path.relative_to(DIR).as_posix(): sha256(path) for path in publish}}
    write_exclusive(DIR / "manifests/SHA256_MANIFEST.json", report)
    print("Verified 10 CMERC runs, 600 Test prediction archives, unchanged original M³Net and Difficulty assets.")


if __name__ == "__main__":
    verify()
