"""Bind formal CMERC perturbation pairs to immutable Clean E1 Validation OOF rows."""

from collections import defaultdict
from hashlib import sha256
import io
import json
from math import fsum
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from cmerc_behavior_indicator_screening.assets import (
    CANONICAL, DATASETS, MODEL, SEEDS, _committed, _original_labels, load_screening_data,
)
from formal_modality_interference.report import CLASS_COUNT, ensure, prediction_key

E1_COMMIT = "9eec3c17906459dc623189dde2042afef4fba46e"
E1_DIRECTORY = "confidence_calibration/clean_e1"
E1_AUDIT = "reports/clean_e1_confidence_calibration/INDEPENDENT_AUDIT.json"
E1_MANIFEST = "reports/clean_e1_confidence_calibration/SHA256_MANIFEST.json"
REPLAY_TOLERANCE = 1e-4


def digest(content):
    return sha256(content).hexdigest()


def pinned_e1(repo, path):
    return subprocess.check_output(["git", "show", f"{E1_COMMIT}:{path}"], cwd=repo)


def open_e1_lock(repo, e1_dir):
    parameter_path = f"{E1_DIRECTORY}/E1_PARAMETERS.json"
    protocol_path = f"{E1_DIRECTORY}/protocol.json"
    source = {path: pinned_e1(repo, path) for path in (E1_MANIFEST, E1_AUDIT, parameter_path, protocol_path)}
    signatures = {path: digest(content) for path, content in source.items()}
    manifest = json.loads(source[E1_MANIFEST])["files"]
    for path in (E1_AUDIT, parameter_path, protocol_path):
        ensure(signatures[path] == manifest[path]["sha256"], "Pinned Clean E1 source SHA-256 mismatch")
    lock_raw = (e1_dir / "FIT_LOCK.json").read_bytes()
    lock = json.loads(lock_raw)
    audit = json.loads(source[E1_AUDIT])
    parameters = json.loads(source[parameter_path])
    protocol = json.loads(source[protocol_path])
    ensure(
        digest(lock_raw) == audit["fit_lock_sha256"]
        and lock["parameters_sha256"] == signatures[parameter_path]
        and lock["protocol_sha256"] == parameters["protocol_sha256"] == signatures[protocol_path]
        and lock["test_arrays_opened"] is False
        and protocol["oof"] == "leave_one_dialogue_out"
        and parameters["fit_split"] == "validation"
        and parameters["original_checkpoints_only"] is True,
        "Clean E1 fit lock is outside the signed Validation LODO protocol",
    )
    return lock, parameters, audit, signatures


def replay_existing_oof(archive, folds):
    """Check saved E1 scores using their saved coefficients, with no fitting."""
    held_groups = archive["dialogue_id"]
    correctness = archive["correct"]
    confidence = archive["confidence"]
    ensure(folds["selection"] == "leave_one_dialogue_out", "E1 held fold selection differs")
    records = folds["folds"]
    ensure(len(records) == len(set(held_groups)) and {row["dialogue_id"] for row in records} == set(held_groups),
           "E1 fold ledger does not cover each Validation Dialogue once")
    expected = np.empty_like(confidence)
    for record in records:
        held = held_groups == record["dialogue_id"]
        ensure(record["status"] == "success"
               and record["holdout_rows"] == int(held.sum())
               and record["training_rows"] == int((~held).sum())
               and record["training_correct"] == int(correctness[~held].sum()),
               "E1 fold ledger does not isolate the held Dialogue")
        expected[held] = expit(record["a"] + record["b"] * confidence[held])
    ensure(np.allclose(expected, archive["calibrated"], rtol=0, atol=5e-15),
           "Stored E1 OOF score does not match existing held Dialogue coefficients")


def read_oof(path, expected_sha, fit, original_labels, n_classes):
    contents = path.read_bytes()
    ensure(digest(contents) == expected_sha, f"{path.name}: Clean E1 OOF SHA-256 mismatch")
    with np.load(io.BytesIO(contents), allow_pickle=False) as reader:
        names = ("dialogue_id", "utterance_id", "source_utterance_index", "labels", "probabilities",
                 "predicted", "confidence", "correct", "calibrated")
        archive = {name: reader[name] for name in names}
    keys = list(zip(*(archive[name].tolist() for name in names[:3]), strict=True))
    serialized_keys = json.dumps(keys, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    n = len(keys)
    ensure(n == fit["validation_samples"]
           and digest(serialized_keys) == fit["validation_row_keys_sha256"],
           f"{path.name}: E1 OOF scoring roster differs")
    p = archive["probabilities"]
    labels = archive["labels"]
    clean = archive["confidence"]
    correct = archive["correct"]
    q = archive["calibrated"]
    ensure(p.shape == (n, n_classes)
           and all(archive[name].shape == (n,) for name in names if name != "probabilities")
           and all(np.isfinite(array).all() and np.all((array >= 0) & (array <= 1)) for array in (p, q))
           and np.allclose(p.sum(axis=1), 1, rtol=0, atol=2e-6)
           and np.array_equal(archive["predicted"], p.argmax(axis=1))
           and np.array_equal(clean, p.max(axis=1))
           and np.array_equal(correct, (p.argmax(axis=1) == labels).astype(int)),
           f"{path.name}: E1 OOF confidence, class or correctness differs")
    canonical = [(str(d), str(u), int(i)) for d, u, i in keys]
    known = {key for key, label in original_labels.items() if label is not None}
    ensure(len(set(canonical)) == n and set(canonical) == known
           and all(original_labels[key] == label for key, label in zip(canonical, labels, strict=True)),
           f"{path.name}: E1 OOF labels differ from frozen original labels")
    fold_path = path.with_suffix(".folds.json")
    fold_raw = fold_path.read_bytes()
    replay_existing_oof(archive, json.loads(fold_raw))
    observations = {key: (float(c), int(r), float(s)) for key, c, r, s in zip(canonical, clean, correct, q, strict=True)}
    return observations, digest(fold_raw)


def behavior(rows, c0):
    k = len(rows)
    return {
        "mu": fsum(row["flip"] * row["confidence"] for row in rows) / k,
        "delta": c0 - fsum(row["confidence"] for row in rows) / k,
        "js": fsum(row["js"] for row in rows) / k,
        "drop": c0 - fsum(row["clean_confidence"] - row["drop"] for row in rows) / k,
    }


def reduce_conditions(rows, e1_by_seed):
    """Reduce physical variants within fixed condition. K excludes other strengths and model seeds."""
    grouped = defaultdict(list)
    errors = []
    for row in rows:
        seed = row["seed"]
        key = prediction_key(row)
        ensure(seed in e1_by_seed and key in e1_by_seed[seed], "Formal Clean utterance has no aligned E1 OOF record")
        c0 = e1_by_seed[seed][key][0]
        error = abs(row["clean_confidence"] - c0)
        errors.append(error)
        ensure(error <= REPLAY_TOLERANCE, "Formal Clean confidence differs from original E1 archive beyond tolerance")
        grouped[seed, key, row["condition"]].append(row)
    reduced = []
    for (seed, key, condition), versions in grouped.items():
        k = len(versions)
        role = versions[0]["role"]
        ensure(len({row["pair_id"] for row in versions}) == k
               and all(row["k"] == k and row["role"] == role for row in versions),
               "Formal condition K or strength provenance differs")
        c0, r0, e1 = e1_by_seed[seed][key]
        anchor = [row for row in versions if row["is_joint_anchor"]]
        ensure(len(anchor) <= 1, "Formal joint anchors must select one physical version per condition")
        reduced.append({
            "seed": seed, "dialogue_id": key[0], "utterance_id": key[1], "source_utterance_index": key[2],
            "condition": condition, "role": role, "k": k, "c0": c0, "r0": r0, "e1": e1,
            "is_joint_anchor": bool(anchor), "anchor": behavior(anchor, c0) if anchor else None,
            **behavior(versions, c0),
        })
    return reduced, max(errors, default=0.0)


def load(stage, repo, e1_dir, raw_roster=None):
    """Read only signed Validation rows and return per-condition behavioral observations."""
    stage, repo, e1_dir = map(Path, (stage, repo, e1_dir))
    if raw_roster is None:
        formal_roster = json.loads(_committed(repo, "reports/formal_perturbation_protocol/DATA_SOURCE_MANIFEST.json"))
        raw_roster = stage.parent.parent / formal_roster["verified_original_raw_roster"]["relative_path"]
    data, provenance = load_screening_data(stage, repo, raw_roster=Path(raw_roster))
    canonical = json.loads(_committed(repo, CANONICAL))["datasets"]
    expected_roster_sha, = provenance["original_label_roster_sha256"].values()
    labels = _original_labels(Path(raw_roster), expected_roster_sha, canonical)
    lock, parameters, audit, signatures = open_e1_lock(repo, e1_dir)
    ensure(parameters["canonical_split_sha256"] == provenance["git_source_sha256"][CANONICAL],
           "E1 and formal Validation use different canonical splits")
    result, evidence = {}, {}
    for dataset in DATASETS:
        evidence[dataset] = {
            "canonical_validation_rows": len(labels[dataset]),
            "unknown_original_label_rows_excluded": sum(label is None for label in labels[dataset].values()),
        }
        by_seed = {}
        for seed in SEEDS:
            key = f"{dataset}/{MODEL}/{seed}"
            fit = parameters["calibrators"][key]
            formal = provenance["source_checkpoint_records"][dataset][str(seed)]
            expected = audit["sources"][key]
            ensure((fit["dataset"], fit["model"], fit["seed"], fit["fit_status"]) == (dataset, MODEL, seed, "success")
                   and all(fit[name] == formal[name] == expected[name]
                           for name in ("checkpoint_sha256", "validation_predictions_sha256"))
                   and fit["validation_row_keys_sha256"] == expected["validation_known_keys_sha256"],
                   f"{key}: E1 archive does not bind the formal frozen checkpoint and Validation roster")
            path = e1_dir / "validation" / f"{key}.npz"
            expected_sha = lock["validation_prediction_exports_sha256"][key]
            by_seed[seed], folds_sha = read_oof(path, expected_sha, fit, labels[dataset], CLASS_COUNT[dataset])
            evidence[dataset][str(seed)] = {
                "archive_sha256": expected_sha,
                "fold_ledger_sha256": folds_sha,
                "clean_validation_oof_rows": len(by_seed[seed]),
                "checkpoint_sha256": formal["checkpoint_sha256"],
            }
        result[dataset], maximum = reduce_conditions(data[dataset], by_seed)
        evidence[dataset]["max_original_vs_replay_clean_confidence_difference"] = maximum
    provenance["existing_clean_e1_oof"] = {
        "source_commit": E1_COMMIT,
        "source_branch": "codex/clean-e1-confidence-calibration",
        "source_file_sha256": signatures,
        "fit_lock_sha256": audit["fit_lock_sha256"],
        "calibrated_probability_used_for_comparison_only": True,
        "raw_c0_source": "Original frozen Clean Validation Softmax from the signed export",
        "drop_corrupted_term": "Original-class probability recovered from Clean replay confidence minus signed pair drop",
        "js_source": "Formal paired Clean replay and Corrupted Softmax",
        "clean_reference_probability_tolerance": REPLAY_TOLERANCE,
        "dataset_coverage": evidence,
    }
    return result, provenance
