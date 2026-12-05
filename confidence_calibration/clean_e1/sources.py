"""Bind Clean-E1 inputs to the released Validation-selected checkpoints and Task A."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import sha256
from reports.baseline_metrics_tables import generate_tables as task_a


TASK_A_REVISION = "f5c182dcaffcec08decf10ab33a937640081199f"
TASK_A_DIR = "reports/baseline_metrics_tables"
IDENTITY = ("dialogue_id", "utterance_id", "source_utterance_index")
KNOWN_COUNTS = {"IEMOCAP": {"validation": 646, "test": 1622},
                "MELD": {"validation": 1109, "test": 2610}}


def _blob(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=task_a.REPO)


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _checked_path(root, recorded_root, record):
    relative = Path(record["path"]).relative_to(recorded_root)
    path = root / relative
    task_a.require(path.is_file(), f"Missing frozen source: {relative}")
    task_a.require(("bytes" not in record or path.stat().st_size == record["bytes"])
                   and sha256(path) == record["sha256"], f"Frozen bytes differ: {relative}")
    return path


def _require_fields(record, expected, message):
    for field, value in expected.items():
        task_a.require(field in record and record[field] == value, f"{message}: {field}")


def _check_seal(path, expected, message):
    seal = path.with_suffix(".sha256")
    task_a.require(seal.is_file() and seal.read_text(encoding="ascii").strip() == expected, message)


def _role_identity(keys, split, dataset, role):
    task_a.require(len(keys) == len(set(keys)) == split["utterance_count"]
                   and {key[0] for key in keys} == set(split["dialogue_ids"]),
                   f"{dataset}/{role} identity differs from Canonical Split")


def _validation_reference(root, historical_root, av, dataset, canonical_sha):
    reference = _checked_path(root, historical_root, av["reference"])
    digest = av["reference"]["sha256"]
    _check_seal(reference, digest, "Hybrid reference seal changed")
    record = task_a.read_json(reference)
    _require_fields(record, {"schema": "lyx_hybrid_text_official_av_v1",
                             "canonical_sha256": canonical_sha, "test_labels_indexed": False},
                    "Hybrid reference mismatch")
    shard = record["datasets"][dataset]["roles"]["validation"]
    recorded_parent = Path(av["reference"]["path"]).parent
    path = _checked_path(root, historical_root, {"path": recorded_parent / shard["path"],
                                                "sha256": shard["sha256"]})
    with np.load(path, allow_pickle=False) as archive:
        keys = task_a.keys_of(archive)
        labels = archive["masked_labels"]
    return keys, labels, shard["sha256"]


def _task_a_history():
    index_payload = _blob(task_a.INDEX_REVISION, task_a.INDEX_PATH)
    receipt_payload = _blob(TASK_A_REVISION, f"{TASK_A_DIR}/SOURCE_HASHES.json")
    metrics_payload = _blob(TASK_A_REVISION, f"{TASK_A_DIR}/per_seed_metrics.csv")
    index = json.loads(index_payload)
    receipt = json.loads(receipt_payload)
    _require_fields(receipt, {"input_metadata_index_revision": task_a.INDEX_REVISION,
                              "input_metadata_index_sha256": _sha(index_payload),
                              "canonical_split_sha256": index["canonical_sha256"],
                              "model_training_runs": 0, "n_corrupted_test_runs": 0},
                    "Task A source receipt mismatch")
    _require_fields(index, {"base_revisions": task_a.EXPECTED_COMMIT, "seeds": list(task_a.SEEDS)},
                    "Publication lineage mismatch")
    metrics = [row for row in csv.DictReader(io.StringIO(metrics_payload.decode("utf-8")))
               if row["cohort"] == "all_known"]
    rows = {(row["dataset"], row["model"], int(row["seed"])): row for row in metrics}
    runs = {(row["dataset"], row["model"], int(row["seed"])): row for row in receipt["runs"]}
    expected = {(dataset, model, seed) for dataset in task_a.GROUPS for model in task_a.RUNS for seed in task_a.SEEDS}
    task_a.require(set(rows) == set(runs) == expected and len(metrics) == len(receipt["runs"]) == len(expected),
                   "Task A does not have exactly one all-known Clean Test metric and receipt for every run")
    digests = {"source_index_revision": task_a.INDEX_REVISION, "source_index_sha256": _sha(index_payload),
               "task_a_revision": TASK_A_REVISION, "task_a_receipt_sha256": _sha(receipt_payload),
               "task_a_metrics_sha256": _sha(metrics_payload)}
    return index, rows, runs, digests


def _check_group(dataset, source, canonical, canonical_sha, checked, root, recorded_root):
    publications = {}
    for item in source["sources"]:
        relative = Path(item["path"]).relative_to(recorded_root).as_posix()
        payload = _blob(item["commit"], relative)
        task_a.require(_sha(payload) == item["sha256"], f"{dataset} original publication digest differs")
        publications[item["commit"]] = json.loads(payload)
    task_a.check_publication(dataset, source, publications)

    val_split = canonical["splits"]["validation"]
    test_split = canonical["splits"]["test"]
    av_path = checked(source["tv_alignment"])
    _check_seal(av_path, source["tv_alignment"]["sha256"], f"{dataset} Train/Validation feature seal changed")
    av = task_a.read_json(av_path)
    _require_fields(av, {"canonical_sha256": canonical_sha, "test_labels_read": False,
                         "test_features_read": False}, f"{dataset} Train/Validation feature binding")
    validation_feature_sha = {"text_and_identity_reference": av["reference"]["sha256"]}
    for name, item in av["sources"].items():
        if name.startswith(f"{dataset}/"):
            checked(item["validation"])
            validation_feature_sha[name.partition("/")[2]] = item["validation"]["sha256"]
    lock_path = checked(source["test_lock"])
    _check_seal(lock_path, source["test_lock"]["sha256"], f"{dataset} Test lock seal changed")
    lock = task_a.read_json(lock_path)
    _require_fields(lock, {"canonical_sha256": canonical_sha}, f"{dataset} Test lock")
    lock_field, lock_value = (("test_labels_opened_at_lock", False) if source["label_schema"] == "av"
                              else ("no_test_labels_opened", True))
    _require_fields(lock, {lock_field: lock_value}, f"{dataset} Test lock sealing")
    test_feature_sha = {mode: record["sha256"] for mode, record in source["test_binding"]["sources"].items()}
    for record in source["test_binding"]["sources"].values():
        checked(record)
    private_test = checked(source["label_file"])
    _check_seal(private_test, source["label_file"]["sha256"], f"{dataset} private Test label seal changed")
    task_a.require(private_test.stat().st_mode & 0o077 == 0, f"{dataset} private Test label seal is not owner-only")

    val_keys, labels, val_shard_sha = _validation_reference(root, recorded_root, av, dataset, canonical_sha)
    _role_identity(val_keys, val_split, dataset, "validation")
    val_known = _known(labels, dataset, "validation", len(val_keys))
    val_key_sha = task_a.keys_sha(val_keys)
    val_known_sha = task_a.keys_sha([key for key, keep in zip(val_keys, val_known, strict=True) if keep])
    # Key-only access to the Test feature shard does not deserialize prediction or label archives.
    with np.load(checked(source["ref_test_feature_shard"]), allow_pickle=False) as archive:
        task_a.require(not {"cache_labels", "masked_labels"}.intersection(archive.files),
                       f"{dataset} Test feature shard contains labels")
        test_keys = task_a.keys_of(archive)
    _role_identity(test_keys, test_split, dataset, "test")
    task_a.require(task_a.keys_sha(test_keys) == source["test_keys_sha256"], f"{dataset} Test key digest changed")
    evidence = {
        "canonical_sha256": canonical_sha, "validation_features_sha256": validation_feature_sha,
        "validation_label_reference_sha256": val_shard_sha, "tv_alignment_sha256": source["tv_alignment"]["sha256"],
        "test_features_sha256": test_feature_sha, "test_lock_sha256": source["test_lock"]["sha256"],
        "test_label_seal_sha256": source["label_file"]["sha256"],
        "test_reference_features_sha256": source["ref_test_feature_shard"]["sha256"],
        "validation_keys_sha256": val_key_sha, "validation_known_keys_sha256": val_known_sha,
        "test_keys_sha256": source["test_keys_sha256"], "test_known_keys_sha256": source["known_keys_sha256"],
        "released_source_sha256": {item["commit"]: item["sha256"] for item in source["sources"]},
    }
    return {"validation_keys": val_keys, "validation_labels": labels, "test_keys": test_keys,
            "private_test": private_test, "label_schema": source["label_schema"], "paths": {}, "evidence": evidence}


def _check_run(dataset, model, seed, source, group, row, task_a_receipt, digests, checked):
    key = f"{dataset}/{model}/{seed}"
    entry = source["seeds"][str(seed)][model]
    checked({"path": entry["checkpoint"], "sha256": entry["checkpoint_sha256"]})
    official_model = {"dataset": dataset, "model": model, "seed": seed, "arm": source["arm"]}
    selected = task_a.read_json(checked({"path": entry["selection"], "sha256": entry["selection_sha256"]}))
    config = task_a.read_json(checked({"path": entry["effective_config"], "sha256": entry["effective_config_sha256"]}))
    difficulty = entry["difficulty"]
    _require_fields(selected, {**official_model, "test_labels_read": False,
                               "criterion": "validation_weighted_f1", "epochs_completed": source["epochs"],
                               "difficulty": difficulty, "effective_config_sha256": entry["effective_config_sha256"],
                               "checkpoint_sha256": entry["checkpoint_sha256"],
                               "selected_epoch": entry["selected_epoch"]}, f"{key} selection")
    _require_fields(config, {**official_model, "test_labels_read": False,
                             "epochs": source["epochs"], "feature_manifest_sha256": selected["feature_manifest_sha256"],
                             "difficulty": difficulty}, f"{key} effective config")
    if model == "cmerc":
        teacher = source["seeds"][str(seed)]["m3net"]
        task_a.require(difficulty["teacher_sha256"] == teacher["checkpoint_sha256"],
                       f"{key} difficulty teacher changed")
        difficulty_path = Path(source["root"]) / source["arm"] / "difficulty" / f"{dataset}_{seed}.json"
        frozen_difficulty = task_a.read_json(checked({"path": difficulty_path, "sha256": difficulty["sha256"]}))
        _require_fields(frozen_difficulty, {"dataset": dataset, "arm": source["arm"], "seed": seed,
            "role": "train", "test_labels_read": False, "m3net_checkpoint_sha256": teacher["checkpoint_sha256"],
            "m3net_selection_sha256": teacher["selection_sha256"], "alignment_sha256": config["alignment_sha256"]},
            f"{key} frozen Train difficulty")

    pretest = Path(source["root"]) / "pretest" / source["arm"] / f"{model}_{dataset}_{seed}"
    val_prediction = checked({"path": pretest / "validation_predictions.npz",
                              "sha256": entry["validation_predictions_sha256"]})
    proof = {**official_model, "canonical_sha256": group["evidence"]["canonical_sha256"],
             "checkpoint_sha256": entry["checkpoint_sha256"], "selected_epoch": entry["selected_epoch"]}
    val_metrics = task_a.read_json(checked({"path": pretest / "validation_metrics.json",
                                          "sha256": entry["validation_receipt_sha256"]}))
    _require_fields(val_metrics, {**proof, "role": "validation", "lock_sha256": None, "target_sha256": None,
                                  "alignment_sha256": config["alignment_sha256"],
                                  "keys_sha256": group["evidence"]["validation_keys_sha256"],
                                  "known_keys_sha256": group["evidence"]["validation_known_keys_sha256"],
                                  "predictions_sha256": entry["validation_predictions_sha256"],
                                  "rows": len(group["validation_keys"]),
                                  "dialogues": len({key[0] for key in group["validation_keys"]})},
                    f"{key} Validation receipt")
    _require_fields(entry, {"validation_keys_sha256": val_metrics["keys_sha256"],
                             "validation_known_keys_sha256": val_metrics["known_keys_sha256"]}, f"{key} source index")
    _require_fields(val_metrics["all_known"]["classification"], {"labeled_rows": KNOWN_COUNTS[dataset]["validation"],
        "excluded_rows": len(group["validation_keys"]) - KNOWN_COUNTS[dataset]["validation"]}, f"{key} Validation cohort")

    test_prediction = checked(entry["test_predictions"])
    test_metrics = task_a.read_json(checked(entry["test_metrics"]))
    _require_fields(test_metrics, {**{k: v for k, v in proof.items() if k != "arm"}, "role": "test",
                                   "lock_sha256": group["evidence"]["test_lock_sha256"],
                                   "target_sha256": group["evidence"]["test_label_seal_sha256"],
                                   "keys_sha256": group["evidence"]["test_keys_sha256"],
                                   "known_keys_sha256": group["evidence"]["test_known_keys_sha256"],
                                   "predictions_sha256": entry["test_predictions"]["sha256"]}, f"{key} Test receipt")
    ece = float(row["ece"])
    _require_fields(test_metrics["all_known"]["calibration"], {"n_bins": 15, "ece": ece}, f"{key} Test ECE")
    _require_fields(test_metrics["all_known"]["classification"], {"labeled_rows": KNOWN_COUNTS[dataset]["test"],
        "excluded_rows": len(group["test_keys"]) - KNOWN_COUNTS[dataset]["test"]}, f"{key} Test cohort")
    run_digests = {field: entry[field] for field in ("checkpoint_sha256", "effective_config_sha256",
        "selection_sha256", "selected_epoch", "validation_receipt_sha256", "validation_predictions_sha256")}
    published = {field: run_digests[field] for field in ("checkpoint_sha256", "effective_config_sha256",
                                                         "selection_sha256", "selected_epoch")}
    published.update({"prediction_sha256": entry["test_predictions"]["sha256"],
                      "metric_receipt_sha256": entry["test_metrics"]["sha256"]})
    _require_fields(task_a_receipt, {**published, "group": task_a.GROUPS[dataset]}, f"{key} Task A source receipt")
    _require_fields(row, {**{field: str(value) for field, value in published.items()},
                          "split": "test", "condition": "Clean",
                          "samples": str(KNOWN_COUNTS[dataset]["test"])}, f"{key} Task A source row")
    group["paths"][key] = {"validation": val_prediction, "test": test_prediction}
    return {**official_model, "group": task_a.GROUPS[dataset], **digests, **group["evidence"], **run_digests,
            "training_feature_manifest_sha256": config["feature_manifest_sha256"], "difficulty": difficulty,
            "test_predictions_sha256": entry["test_predictions"]["sha256"],
            "test_receipt_sha256": entry["test_metrics"]["sha256"], "test_task_a_ece": ece,
            "test_task_a_classification": {metric: float(row[metric]) for metric in task_a.CLASSIFICATION}}


def open_sources(asset_root=task_a.REPO):
    """Verify source hashes, cohort identity and provenance. Keep Test labels and predictions sealed."""
    asset_root = Path(asset_root).resolve()
    history, rows, receipts, digests = _task_a_history()
    recorded_root = Path(history["canonical"]["path"]).parent.parent

    def checked(record):
        return _checked_path(asset_root, recorded_root, record)

    canonical_sha = history["canonical_sha256"]
    _require_fields(history["canonical"], {"sha256": canonical_sha}, "Canonical Split digest")
    canonical = task_a.read_json(checked(history["canonical"]))["datasets"]
    groups, registry = {}, {}
    for dataset, arm in task_a.GROUPS.items():
        source = history["datasets"][arm]
        group = _check_group(dataset, source, canonical[dataset], canonical_sha, checked, asset_root, recorded_root)
        for model in task_a.RUNS:
            for seed in task_a.SEEDS:
                index = (dataset, model, seed)
                key = f"{dataset}/{model}/{seed}"
                registry[key] = _check_run(*index, source, group, rows[index], receipts[index], digests, checked)
        groups[dataset] = group
    return groups, registry


def _known(labels, dataset, role, row_count):
    task_a.require(labels.shape == (row_count,) and labels.dtype.kind in "iu"
                   and (labels >= -1).all() and (labels < len(task_a.CLASSES[dataset])).all(),
                   f"{dataset}/{role} invalid target schema")
    known = labels >= 0
    task_a.require(int(known.sum()) == KNOWN_COUNTS[dataset][role], f"{dataset}/{role} supervised cohort mismatch")
    return known


def _read_test_labels(dataset, group):
    """Deserialize the signed private labels within an explicitly requested Test evaluation."""
    path = group["private_test"]
    task_a.require(path.stat().st_mode & 0o077 == 0
                   and sha256(path) == group["evidence"]["test_label_seal_sha256"],
                   f"{dataset} private Test label seal changed")
    labels = task_a.read_json(path)
    return np.asarray(labels["datasets"][dataset]["raw"] if group["label_schema"] == "av" else labels["masked"])


def _load_role(group, proof, key, role, labels):
    dataset = proof["dataset"]
    keys = group[f"{role}_keys"]
    known = _known(labels, dataset, role, len(keys))
    path = group["paths"][key][role]
    task_a.require(sha256(path) == proof[f"{role}_predictions_sha256"], f"{key}/{role} prediction digest changed")
    with np.load(path, allow_pickle=False) as archive:
        task_a.require(task_a.keys_of(archive) == keys, f"{key}/{role} ordered identities differ")
        if role == "validation" or "known" in archive.files:
            task_a.require(np.array_equal(archive["known"], known), f"{key}/{role} prediction mask differs")
        logs = archive["log_probabilities"]
        task_a.require(logs.dtype.kind == "f" and logs.shape == (len(keys), len(task_a.CLASSES[dataset]))
                       and np.isfinite(logs).all() and (logs <= 0).all(), f"{key}/{role} malformed log probabilities")
        probs = np.exp(logs[known].astype(np.float64))
        ids = {field: archive[field][known] for field in IDENTITY}
    task_a.require(np.allclose(probs.sum(axis=1), 1, rtol=0, atol=2e-6), f"{key}/{role} invalid Softmax")
    all_digest = task_a.keys_sha(keys)
    known_digest = task_a.keys_sha(task_a.keys_of(ids))
    task_a.require((all_digest, known_digest) == (proof[f"{role}_keys_sha256"], proof[f"{role}_known_keys_sha256"]),
                   f"{key}/{role} cohort digest changed")
    return {**ids, "labels": labels[known], "probabilities": probs, "keys_sha256": all_digest,
            "known_keys_sha256": known_digest}


def load_test(groups, registry, key):
    """Open Test for a frozen run. Call only after the Clean Validation fitting stage is complete."""
    proof = registry[key]
    group = groups[proof["dataset"]]
    return _load_role(group, proof, key, "test", _read_test_labels(proof["dataset"], group))


def load_predictions(groups, registry, key, role):
    """Return only known-label rows with their signed original key order."""
    if role == "test":
        return load_test(groups, registry, key)
    task_a.require(role == "validation", "Expected validation or explicit test evaluation")
    proof = registry[key]
    group = groups[proof["dataset"]]
    return _load_role(group, proof, key, role, group["validation_labels"])
