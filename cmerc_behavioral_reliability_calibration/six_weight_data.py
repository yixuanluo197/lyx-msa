"""Open frozen CMERC behavior inputs and the Clean-E1 comparator separately."""

from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np

from cmerc_behavior_indicator_screening.assets import (
    CANONICAL, DATASETS, MODEL, PLANNING_MANIFEST, SEEDS, _committed,
    _original_labels, load_screening_data,
)
from formal_modality_interference.report import CLASS_COUNT, ensure, prediction_key

from .data import E1_COMMIT, REPLAY_TOLERANCE, behavior, digest, open_e1_lock, read_oof


MODEL_REGISTRY = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
IDENTITY = ("dialogue_id", "utterance_id", "source_utterance_index")


def _key_digest(keys):
    return digest(json.dumps(keys, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _raw_inputs(stage, repo, raw_roster):
    planning = json.loads(_committed(repo, PLANNING_MANIFEST))
    original = planning["verified_original_raw_roster"]
    roster = Path(raw_roster) if raw_roster is not None else stage.parent.parent / original["relative_path"]
    labels = _original_labels(roster, original["sha256"], json.loads(_committed(repo, CANONICAL))["datasets"])
    return planning, roster, labels


def read_original_clean(path, record, original_labels, class_count):
    """Read the CMERC prediction archive before any calibrator was applied."""
    content = path.read_bytes()
    archive_sha = record["validation_predictions_sha256"]
    ensure(digest(content) == archive_sha, "Original CMERC Validation archive SHA-256 mismatch")
    with np.load(io.BytesIO(content), allow_pickle=False) as reader:
        keys = list(zip(*(reader[field].tolist() for field in IDENTITY), strict=True))
        known = reader["known"]
        logs = reader["log_probabilities"]
    canonical = [(str(d), str(u), int(i)) for d, u, i in keys]
    ensure(len(canonical) == len(set(canonical)) and set(canonical) == set(original_labels),
           "Original CMERC Validation roster differs from the signed labels")
    expected_mask = np.array([original_labels[key] is not None for key in canonical], dtype=bool)
    ensure(known.dtype == np.bool_ and np.array_equal(known, expected_mask)
           and _key_digest(keys) == record["validation_keys_sha256"]
           and _key_digest([key for key, keep in zip(keys, expected_mask, strict=True) if keep])
           == record["validation_known_keys_sha256"], "Original CMERC Validation mask or order differs")
    ensure(logs.shape == (len(keys), class_count) and logs.dtype.kind == "f"
           and np.isfinite(logs).all() and (logs <= 0).all(), "Malformed original CMERC Validation log probabilities")
    probabilities = np.exp(logs[known].astype(np.float64))
    ensure(np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=2e-6),
           "Malformed original CMERC Validation Softmax")
    labeled_keys = [key for key, keep in zip(canonical, known, strict=True) if keep]
    return {
        key: (float(c0), int(top1 == original_labels[key]))
        for key, c0, top1 in zip(labeled_keys, probabilities.max(axis=1), probabilities.argmax(axis=1), strict=True)
    }


def _condition_features(physical_rows, original_by_seed):
    """Reduce physical variants inside each fixed condition without E1 records."""
    grouped = defaultdict(list)
    max_replay_error = 0.0
    for row in physical_rows:
        seed = row["seed"]
        key = prediction_key(row)
        ensure(seed in original_by_seed and key in original_by_seed[seed],
               "Formal perturbation has no matching original Clean CMERC prediction")
        c0, _ = original_by_seed[seed][key]
        error = abs(row["clean_confidence"] - c0)
        ensure(error <= REPLAY_TOLERANCE, "Formal Clean replay diverges from original Clean CMERC prediction")
        max_replay_error = max(max_replay_error, error)
        grouped[seed, key, row["condition"]].append(row)
    result = []
    for (seed, key, condition), variants in grouped.items():
        k = len(variants)
        role = variants[0]["role"]
        ensure(len({row["pair_id"] for row in variants}) == k
               and all(row["k"] == k and row["role"] == role for row in variants),
               "Formal feature reduction has inconsistent K or strength provenance")
        c0, r0 = original_by_seed[seed][key]
        result.append({
            "seed": seed, "dialogue_id": key[0], "utterance_id": key[1], "source_utterance_index": key[2],
            "condition": condition, "role": role, "k": k, "c0": c0, "r0": r0, **behavior(variants, c0),
        })
    return result, max_replay_error


def load_behavior(stage, repo, raw_roster=None, model_source_root=None):
    """Return behavior rows and raw CMERC targets with no E1 input."""
    stage, repo = Path(stage), Path(repo)
    planning, roster, labels = _raw_inputs(stage, repo, raw_roster)
    physical_rows, provenance = load_screening_data(stage, repo, raw_roster=roster)
    registry_content = _committed(repo, MODEL_REGISTRY)
    registry_sha = digest(registry_content)
    ensure(registry_sha == planning["source_sha256"][MODEL_REGISTRY],
           "CMERC model registry differs from the signed formal protocol")
    registry = json.loads(registry_content)
    ensure(tuple(registry["seeds"]) == SEEDS and registry["canonical_sha256"] == provenance["git_source_sha256"][CANONICAL],
           "CMERC model registry has different Validation seeds or canonical split")
    sources = {group["dataset"]: group for group in registry["datasets"].values()}
    recorded_root = Path(registry["canonical"]["path"]).parent.parent
    result, evidence = {}, {}
    for dataset in DATASETS:
        group = sources[dataset]
        model_dir = Path(group["root"])
        if model_source_root is not None:
            model_dir = Path(model_source_root) / model_dir.relative_to(recorded_root)
        original_by_seed = {}
        cover = {}
        for seed in SEEDS:
            record = group["seeds"][str(seed)][MODEL]
            formal = provenance["source_checkpoint_records"][dataset][str(seed)]
            ensure(all(record[name] == formal[name] for name in ("checkpoint_sha256", "validation_predictions_sha256")),
                   f"{dataset}/{seed}: original CMERC Validation archive does not match formal replay")
            path = model_dir / "pretest" / group["arm"] / f"{MODEL}_{dataset}_{seed}" / "validation_predictions.npz"
            original_by_seed[seed] = read_original_clean(path, record, labels[dataset], CLASS_COUNT[dataset])
            cover[str(seed)] = {
                "validation_archive_sha256": record["validation_predictions_sha256"],
                "validation_known_keys_sha256": record["validation_known_keys_sha256"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "clean_rows": len(original_by_seed[seed]),
            }
        result[dataset], replay_error = _condition_features(physical_rows[dataset], original_by_seed)
        evidence[dataset] = {
            "canonical_validation_rows": len(labels[dataset]),
            "unknown_original_label_rows_excluded": sum(label is None for label in labels[dataset].values()),
            "max_original_vs_formal_clean_confidence": replay_error,
            "seeds": cover,
        }
    provenance["original_clean_inputs"] = {
        "registry": MODEL_REGISTRY,
        "registry_sha256": registry_sha,
        "source": "Original frozen CMERC validation_predictions.npz signed by the formal protocol",
        "raw_confidence": "Maximum of exp(log_probabilities) in float64",
        "target": "Original label equality with Clean Top-1 CMERC prediction",
        "js": "Signed formal paired Clean replay and Corrupted Softmax",
        "drop": "Original Clean maximum minus the signed Corrupted probability for Clean Top-1",
        "clean_reference_probability_tolerance": REPLAY_TOLERANCE,
        "coverage": evidence,
    }
    return result, provenance


def load_e1(stage, repo, e1_dir, behavior_provenance, raw_roster=None, *, expected_behavior=None):
    """Return previously saved Clean-E1 OOF scores for metric comparison only."""
    stage, repo, e1_dir = map(Path, (stage, repo, e1_dir))
    _, _, labels = _raw_inputs(stage, repo, raw_roster)
    lock, parameters, audit, signatures = open_e1_lock(repo, e1_dir)
    ensure(parameters["canonical_split_sha256"] == behavior_provenance["git_source_sha256"][CANONICAL],
           "E1 comparator and E2 use different canonical splits")
    out, evidence = {}, {}
    for dataset in DATASETS:
        out[dataset], evidence[dataset], verified = {}, {}, {}
        for seed in SEEDS:
            key = f"{dataset}/{MODEL}/{seed}"
            fit = parameters["calibrators"][key]
            formal = behavior_provenance["source_checkpoint_records"][dataset][str(seed)]
            source = audit["sources"][key]
            ensure((fit["dataset"], fit["model"], fit["seed"], fit["fit_status"]) == (dataset, MODEL, seed, "success")
                   and all(fit[name] == formal[name] == source[name]
                           for name in ("checkpoint_sha256", "validation_predictions_sha256"))
                   and fit["validation_row_keys_sha256"] == source["validation_known_keys_sha256"],
                   f"{key}: E1 OOF provenance differs from original Clean predictions")
            archive_sha = lock["validation_prediction_exports_sha256"][key]
            verified[seed], folds_sha = read_oof(
                e1_dir / "validation" / f"{key}.npz", archive_sha, fit, labels[dataset], CLASS_COUNT[dataset],
            )
            out[dataset][seed] = {utterance: value[2] for utterance, value in verified[seed].items()}
            evidence[dataset][str(seed)] = {
                "archive_sha256": archive_sha,
                "fold_ledger_sha256": folds_sha,
                "clean_validation_oof_rows": len(verified[seed]),
                "checkpoint_sha256": formal["checkpoint_sha256"],
            }
        if expected_behavior is not None:
            for row in expected_behavior[dataset]:
                original = verified[row["seed"]].get(prediction_key(row))
                ensure(original is not None and original[:2] == (row["c0"], row["r0"]),
                       "Clean-E1 comparator does not share the bit-identical raw CMERC target")
    return out, {
        "source_commit": E1_COMMIT,
        "source_branch": "codex/clean-e1-confidence-calibration",
        "source_file_sha256": signatures,
        "fit_lock_sha256": audit["fit_lock_sha256"],
        "calibrated_probability_used_for_comparison_only": True,
        "bit_exact_clean_endpoints_checked": expected_behavior is not None,
        "dataset_coverage": evidence,
    }
