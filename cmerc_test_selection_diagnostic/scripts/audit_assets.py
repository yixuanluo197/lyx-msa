"""Verify the immutable CMERC diagnostic inputs with no model training or forward passes."""

import argparse
import hashlib
import json
import os
import re
from types import SimpleNamespace
from pathlib import Path
import subprocess

import numpy as np

from audio_visual_reconstruction import downstream as av, downstream_data as data
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256
from hybrid_feature_reproduction import data as hybrid_data, evaluate as hybrid_eval, train
from iemocap_denseface_reproduction.evaluate import keys_sha256


PROJECT = REPO / "cmerc_test_selection_diagnostic"
IEMOCAP_REV = "82cc74aa8f7533fbb91e77319f9c1e9064a7e9af"
MELD_VALIDATION_REV = "d38b868d3ac9d16fc3c52089da3bfe3f187d49e3"
MELD_TEST_REV = "d0c3c401cb407eafdd64db2bfa8e70c9c76c0353"
IEMOCAP_PUBLIC = "audio_visual_reconstruction/UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json"
MELD_PUBLIC = "meld_minmax_final/MELD_AUDIO_FINAL_SHA256.json"
MELD_MODELS = "meld_scaler_ablation/evidence/downstream_validation_receipt.json"
ARM = "D"
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
COUNTS = {"IEMOCAP": (108, 31, 1623, 1622, 80), "MELD": (1038, 280, 2610, 2610, 40)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def receipt(path, expected=None, byte_count=None):
    resolved = (REPO / path).resolve()
    digest, size = sha256(resolved), resolved.stat().st_size
    check(expected is None or digest == expected, f"SHA-256 mismatch: {resolved}")
    check(byte_count is None or size == byte_count, f"File size mismatch: {resolved}")
    return {"path": str(resolved), "sha256": digest, "bytes": size}


def released_json(revision, relative_path):
    payload = subprocess.check_output(["git", "show", f"{revision}:{relative_path}"], cwd=REPO)
    proof = receipt(relative_path, hashlib.sha256(payload).hexdigest(), len(payload))
    return json.loads(payload), {**proof, "commit": revision}


def verified_record(record):
    return receipt(record["path"], record["sha256"], record.get("bytes"))


def verify_seal(path, digest, *, private=False):
    result = receipt(path, digest)
    check(path.with_suffix(".sha256").read_text().strip() == digest, f"Broken historical seal: {path}")
    if private:
        check((path.stat().st_mode & 0o077) == 0, f"Reference label seal is not private: {path}")
    return result


def historical_iemocap():
    published, release = released_json(IEMOCAP_REV, IEMOCAP_PUBLIC)
    check(published["canonical_sha256"] == CANONICAL_SHA, "IEMOCAP release uses a different canonical split")
    root = Path(published["runtime_directory"]) / "formal"
    aligned = root / "aligned"
    signed_inputs = verified_record(published["formal_input_manifest"])
    check(Path(signed_inputs["path"]) == aligned / data.MANIFEST, "IEMOCAP Test manifest belongs elsewhere")
    lock_path = root / av.LOCK_NAME
    pin = verify_seal(lock_path, published["global_test_lock_sha256"])
    lock = read_json(lock_path)
    with av.inherited_trainer("IEMOCAP"):
        for name, value in av.binding(SimpleNamespace(root=root, aligned=aligned)).items():
            check(lock[name] == value, f"IEMOCAP historic test lock does not bind {name}")
    check(lock["test_labels_opened_at_lock"] is False, "IEMOCAP release lacks a prior label-free test lock")
    labels = verify_seal(root / av.LABEL_NAME, published["private_test_target_seal_sha256"], private=True)
    records = {}
    for seed in SEEDS:
        for model in av.MODELS:
            key = av.key_for(ARM, "IEMOCAP", model, seed)
            details = published["runs"][key]
            expected = lock["checkpoints"][key]
            check(all(details[field] == value for field, value in expected.items()),
                  f"IEMOCAP publication and original model lock diverge for {key}")
            folder = av.run_dir(SimpleNamespace(root=root), "evaluation", ARM, "IEMOCAP", model, seed)
            records[model, seed] = (expected, folder / "test_metrics.json", details["evaluation_receipt_sha256"],
                                    folder / "test_predictions.npz", details["test_predictions_sha256"])
    return {
        "root": root, "aligned": aligned, "labels": labels, "label_schema": "av",
        "test_lock": pin, "test_binding": lock["test_features"],
        "public_records": (release,), "records": records,
    }


def historical_meld():
    published, release = released_json(MELD_TEST_REV, MELD_PUBLIC)
    validation, validation_release = released_json(MELD_VALIDATION_REV, MELD_MODELS)
    check(published["canonical_split_sha256"] == validation["canonical_sha256"] == CANONICAL_SHA,
          "MELD release uses a different canonical split")
    check(validation["test_opened"] is False and published["status"] == "FROZEN_MINMAX_B",
          "Expected the historical frozen MELD MinMax B releases")
    locked = published["validation_models_lock"]
    pinned_models = verified_record(locked["file"])
    model_path = Path(pinned_models["path"])
    check(verify_seal(model_path, pinned_models["sha256"]) == pinned_models
          and read_json(model_path) == locked["details"], "MELD frozen model roster changed")
    check(locked["details"]["base_commit"] == MELD_VALIDATION_REV
          and locked["details"]["validation_receipt_sha256"] == validation_release["sha256"],
          "MELD Test model seal does not reference the historical Validation results")
    group = locked["details"]["groups"]["minmax_b"]
    root, aligned = Path(group["root"]), Path(group["aligned"])
    verified_record(group["manifest"])
    input_lock = published["input_lock"]
    pin = verified_record(input_lock["file"])
    lock_path = Path(pin["path"])
    check(verify_seal(lock_path, pin["sha256"]) == pin and read_json(lock_path) == input_lock["details"]
          and input_lock["details"]["models_lock_sha256"] == pinned_models["sha256"]
          and input_lock["details"]["no_test_labels_opened"], "MELD test feature seal changed")
    labels = verify_seal(lock_path.parent / av.LABEL_NAME, published["private_targets_sha256"], private=True)
    predictions = verified_record(published["prediction_lock"])
    check(verify_seal(Path(predictions["path"]), predictions["sha256"]) == predictions,
          "MELD test probability roster seal changed")
    rows = read_json(predictions["path"])
    check(rows["lock_sha256"] == pin["sha256"] and rows["test_labels_read"] is False,
          "MELD historical probabilities were not generated behind the signed input barrier")
    records = {}
    for seed in SEEDS:
        for model in av.MODELS:
            key = f"minmax_b/{model}/{seed}"
            expected = validation["models"][key]
            check(expected == locked["details"]["checkpoints"][key], f"MELD evaluation used a different model: {key}")
            reported = published["evaluation"][key]
            check(rows["records"][key]["predictions_sha256"] == reported["predictions"]["sha256"],
                  f"MELD sealed Test probability archive differs: {key}")
            records[model, seed] = (expected, REPO / reported["metrics"]["path"], reported["metrics"]["sha256"],
                                    REPO / reported["predictions"]["path"], reported["predictions"]["sha256"])
    return {
        "root": root, "aligned": aligned, "labels": labels, "label_schema": "meld",
        "test_lock": pin, "test_binding": input_lock["details"]["bindings"]["minmax_b"],
        "public_records": (release, validation_release), "records": records,
    }


def archive_inventory(folder, best_epoch, last_epoch):
    weights = {path.name: receipt(path) for path in sorted(folder.glob("*.pt"))}
    explicit = {}
    for name, item in weights.items():
        match = re.fullmatch(r"(?:best_)?(?:checkpoint_)?epoch_(\d+)\.pt", name)
        if match:
            explicit[int(match[1])] = item
    explicit.setdefault(best_epoch, weights["checkpoint_best.pt"])
    explicit.setdefault(last_epoch, weights["checkpoint_last.pt"])
    full = sorted(explicit) == list(range(1, last_epoch + 1))
    return {"mode": "evaluate_saved_epochs" if full else "retrain_cmerc",
            "full_epoch_archive_available": full, "available_epochs": sorted(explicit), "files": weights}


def verify_historical_test(dataset, model, seed, selected, source, keys_sha, known_keys_sha):
    _, _, words, known, _ = COUNTS[dataset]
    _, metric_path, metric_sha, prediction_path, prediction_sha = source["records"][model, seed]
    metrics_file = receipt(metric_path, metric_sha)
    predictions = receipt(prediction_path, prediction_sha)
    metrics = read_json(metric_path)
    expected = {"dataset": dataset, "model": model, "seed": seed, "role": "test", "rows": words,
                "checkpoint_sha256": selected["checkpoint_sha256"], "selected_epoch": selected["selected_epoch"],
                "keys_sha256": keys_sha, "known_keys_sha256": known_keys_sha,
                "predictions_sha256": predictions["sha256"], "target_sha256": source["labels"]["sha256"],
                "lock_sha256": source["test_lock"]["sha256"]}
    check(all(metrics[field] == value for field, value in expected.items())
          and metrics["all_known"]["classification"]["labeled_rows"] == known,
          f"Historical Test receipt does not match the locked {dataset}/{model}/{seed}")
    with np.load(prediction_path, allow_pickle=False) as rows:
        keys = list(zip(*(rows[name].tolist() for name in hybrid_data.TEXT_KEYS), strict=True))
        logs = rows["log_probabilities"]
        check(keys_sha256(keys) == keys_sha and len(keys) == len(set(keys)) == words
              and logs.shape == (words, 6 if dataset == "IEMOCAP" else 7) and np.isfinite(logs).all(),
              f"Historical Test predictions are incomplete: {dataset}/{model}/{seed}")
        if "known" in rows:
            check(keys_sha256([key for key, keep in zip(keys, rows["known"], strict=True) if keep]) == known_keys_sha,
                  f"Historical known-label cohort changed: {dataset}/{model}/{seed}")
    return metrics_file, predictions


def verify_group(dataset, source):
    expected_train, dialogue_count, words, known, epochs = COUNTS[dataset]
    root, aligned = source["root"], source["aligned"]
    params = SimpleNamespace(root=root, aligned=aligned)
    manifest_sha, alignment = data.read_manifest(aligned)
    reference = data.reference_folder(alignment)
    history = hybrid_data.read_alignment(reference)
    ref_test = history["datasets"][dataset]["roles"]["test"]
    verified_record({"path": reference / ref_test["path"], "sha256": ref_test["sha256"]})
    sources = {key: verified_record(value) for key, value in source["test_binding"]["sources"].items()
               if key.startswith(dataset + "/")}
    test_binding = {"sources": sources, "coverage": {dataset: source["test_binding"]["coverage"][dataset]}}
    test = data.prepare("test", ARM, dataset, aligned=aligned, test_binding=test_binding)
    keys = hybrid_eval.ordered_keys(test)
    check(len(test) == dialogue_count and len(keys) == len(set(keys)) == words
          and all("labels" not in item and not item["label_mask"].any() for item in test),
          f"{dataset}: Test features were not fully matched and label-redacted")
    test_keys = keys_sha256(keys)
    historical_known = {read_json(run[1])["known_keys_sha256"] for run in source["records"].values()}
    check(len(historical_known) == 1, f"{dataset}: historical comparison uses inconsistent known-label cohorts")
    known_keys = next(iter(historical_known))
    # Access is limited to the signed bytes of the private label file. No labels enter this audit.
    train_items = data.prepare("train", ARM, dataset, aligned=aligned)
    check(len(train_items) == expected_train, f"{dataset}: Canonical Train count differs")
    roster = {}
    with av.inherited_trainer(dataset):
        for seed in SEEDS:
            seed_row = {}
            for model in av.MODELS:
                expected, *_ = source["records"][model, seed]
                actual = av.checkpoint_record(params, ARM, dataset, model, seed)
                check(all(expected[field] == value for field, value in actual.items()),
                      f"{dataset}/{model}/{seed} changed since its published Validation selection")
                checkpoint = train.run_dir(root, ARM, model, seed, dataset) / "checkpoint_best.pt"
                fit = read_json(checkpoint.parent / "selection.json")
                check(fit["epochs_completed"] == epochs and fit["test_labels_read"] is False,
                      f"{dataset}/{model}/{seed}: changed historical selection procedure")
                metrics, predictions = verify_historical_test(dataset, model, seed, actual, source, test_keys, known_keys)
                seed_row[model] = {**actual, "checkpoint": str(checkpoint),
                                   "effective_config": str(checkpoint.parent / "effective.json"),
                                   "selection": str(checkpoint.parent / "selection.json"),
                                   "test_metrics": metrics, "test_predictions": predictions}
                if model == "cmerc":
                    archived = archive_inventory(checkpoint.parent, actual["selected_epoch"], epochs)
                    seed_row[model]["epoch_archive"] = archived
            curriculum = train.difficulty_path(root, ARM, seed, dataset)
            rank, proof = train.verified_difficulty(root, ARM, seed, aligned, dataset, train_items)
            check(sorted(rank) == list(range(expected_train)) and proof == seed_row["cmerc"]["difficulty"]
                  and proof["teacher_sha256"] == seed_row["m3net"]["checkpoint_sha256"],
                  f"{dataset}/{seed}: Train Difficulty has wrong teacher, group or key coverage")
            seed_row["difficulty"] = receipt(curriculum, proof["sha256"])
            seed_row["cmerc"]["difficulty_path"] = str(curriculum)
            print(f"Verified {dataset} {seed}: teacher and {expected_train} Train dialogue keys, "
                  f"{len(seed_row['cmerc']['epoch_archive']['available_epochs'])}/{epochs} epoch weights retained", flush=True)
            roster[str(seed)] = seed_row
    return {"dataset": dataset, "arm": ARM, "epochs": epochs, "root": str(root), "aligned": str(aligned),
            "tv_alignment": receipt(aligned / data.MANIFEST, manifest_sha),
            "ref_test_feature_shard": receipt(reference / ref_test["path"], ref_test["sha256"]),
            "test_keys_sha256": test_keys, "known_keys_sha256": known_keys,
            "train_dialogues": expected_train, "test_dialogues": dialogue_count, "test_utterances": words,
            "test_known_utterances": known, "test_binding": test_binding, "test_lock": source["test_lock"],
            "label_file": source["labels"], "label_schema": source["label_schema"],
            "sources": source["public_records"], "seeds": roster}


def build_manifest():
    check(tuple(av.SEEDS) == SEEDS, "Historical model roster changed")
    canonical = receipt(hybrid_data.CANONICAL, CANONICAL_SHA)
    return {"experiment": "CMERC_TEST_SELECTED_DIAGNOSTIC", "schema": 1, "canonical": canonical,
            "canonical_sha256": CANONICAL_SHA, "seeds": list(SEEDS),
            "base_revisions": {"iemocap": IEMOCAP_REV, "meld_validation": MELD_VALIDATION_REV, "meld_test": MELD_TEST_REV},
            "audit_read_target_values": False, "audit_training_runs": 0, "audit_model_forwards": 0,
            "datasets": {"iemocap_d": verify_group("IEMOCAP", historical_iemocap()),
                         "meld_minmax_b": verify_group("MELD", historical_meld())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "manifests/SOURCE_ASSETS.json")
    args = parser.parse_args()
    check(args.output.resolve().is_relative_to(PROJECT), "Keep diagnostic artifacts inside the task directory")
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = build_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".partial")
    with pending.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.rename(pending, args.output)
    print(f"Verified 20 historical model assets and 10 Train Difficulty ledgers. Manifest {sha256(args.output)}", flush=True)


if __name__ == "__main__":
    main()
