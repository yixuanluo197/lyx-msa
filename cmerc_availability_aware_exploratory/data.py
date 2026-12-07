"""Authenticate V0 Validation behavior separately from the E1 comparator."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from cmerc_availability_aware_indicator_screening.core import MODALITIES, build_availability
from cmerc_availability_aware_indicator_screening.run import full_original
from cmerc_behavior_indicator_screening.assets import DATASETS, SEEDS
from cmerc_behavioral_reliability_calibration.six_weight_data import load_behavior, load_e1
from formal_modality_interference.report import prediction_key

BASE = "f5c43c0dec428ad0933916678515298f044b542b"
STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
OLD_REPORT = "reports/cmerc_availability_aware_indicator_screening"
FORMAL_PROTOCOL = "formal_modality_interference/protocol.json"
FEATURE_NAMES = tuple(f"{mode}:{metric}" for mode in MODALITIES
                      for metric in ("JS", "D_pred", "mu", "delta_signed", "delta_absolute"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _git(repo, path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=repo)


def _frozen_archive(repo, source_root):
    """Bind old private descriptive assets to the published f5c43 source manifest."""
    inventory_raw = _git(repo, f"{OLD_REPORT}/SHA256_MANIFEST.json")
    inventory = json.loads(inventory_raw)["files"]
    manifest_path = f"{OLD_REPORT}/DATA_SOURCE_MANIFEST.json"
    raw = _git(repo, manifest_path)
    if sha(raw) != inventory[manifest_path]:
        raise ValueError("Pinned source manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if (manifest["visual_version"] != "V0" or manifest["allowed_data_split"] != "validation"
            or manifest["human_review_status"] != "PENDING_HUMAN_REVIEW"
            or manifest["human_approved_versions"] != 0 or tuple(manifest["seeds"]) != SEEDS
            or manifest["test_data_accessed"]):
        raise ValueError("Pinned availability source is outside the unreviewed V0 Validation scope")
    private = source_root / "formal_modality_interference/local/cmerc_availability_aware_indicator_screening"
    checkpoint = private / "DESCRIPTIVE_CHECKPOINT.json"
    if sha(checkpoint.read_bytes()) != manifest["descriptive_checkpoint_sha256"]:
        raise ValueError("Signed descriptive checkpoint SHA-256 mismatch")
    for name, digest in manifest["private_output_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected private descriptive artifact path")
        if sha((private / name).read_bytes()) != digest:
            raise ValueError(f"Signed descriptive asset changed: {name}")
    protocol = _git(repo, FORMAL_PROTOCOL)
    # Exploratory permission must not promote the immutable formal-review gate.
    formal = json.loads(protocol)
    if formal["e2_training_allowed"] is not False or formal["supervision"] != "PENDING_HUMAN_REVIEW":
        raise ValueError("Original formal review gate was unexpectedly changed")
    current = repo / FORMAL_PROTOCOL
    if current.read_bytes() != protocol:
        raise ValueError("Working-tree formal protocol differs from the pinned source")
    return manifest, private, {
        f"{OLD_REPORT}/SHA256_MANIFEST.json": sha(inventory_raw), manifest_path: sha(raw),
        FORMAL_PROTOCOL: sha(protocol), "DESCRIPTIVE_CHECKPOINT.json": sha(checkpoint.read_bytes()),
    }


def _cached_matrix(path, matrix, observed):
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as archive:
        previous, mask = archive["values"], archive["observed"]
    if (mask.dtype != np.bool_ or previous.shape != matrix.shape or mask.shape != observed.shape
            or not np.array_equal(mask, observed)
            or not np.array_equal(previous, matrix, equal_nan=True)):
        raise ValueError("Fresh signed behavior differs from the authenticated descriptive matrix")


def _job(dataset, seed, rows, original, canonical, old_private):
    """Preserve canonical order; fit/evaluate only the original known-label subset."""
    if any(any(str(name).lower().startswith("e1") for name in row) for row in rows):
        raise ValueError("E1 is forbidden in behavior inputs")
    selected = [row for row in rows if row["seed"] == seed
                and row["condition"] not in {"TA", "TV", "AV", "TAV"}]
    for row in selected:
        endpoint = original.get(prediction_key(row))
        if endpoint is None or endpoint != (row["c0"], row["r0"]):
            raise ValueError("Behavior target is not the original Clean C0/correctness endpoint")
    matrix, observed, metadata = build_availability(selected, canonical, seed)
    _cached_matrix(old_private / f"{dataset}_{seed}_descriptive_indicators.npz", matrix, observed)
    known = np.array([key in original for key in canonical], dtype=bool)
    keys = tuple(key for key, keep in zip(canonical, known, strict=True) if keep)
    if set(keys) != set(original) or len(set(keys)) != len(keys):
        raise ValueError("Original Clean known-label keys do not align to the canonical roster")
    c0 = np.asarray([original[key][0] for key in keys], dtype=np.float64)
    r0 = np.asarray([original[key][1] for key in keys], dtype=np.int8)
    if (not np.isfinite(c0).all() or np.any((c0 < 0) | (c0 > 1)) or not np.isin(r0, (0, 1)).all()):
        raise ValueError("Invalid original Clean confidence or binary correctness")
    job = {"dataset": dataset, "seed": seed, "keys": keys, "groups": np.asarray([key[0] for key in keys]),
           "c0": c0, "r0": r0, "features": matrix[known], "observed": observed[known]}
    return job, matrix, observed, metadata, known


def _availability(dataset, seed, canonical, observed, metadata, known):
    modality_mask = np.column_stack([observed[:, 5 * i:5 * i + 5].any(axis=1) for i in range(3)])
    pattern = ["".join(letter for letter, keep in zip("TAV", flags) if keep) or "NONE"
               for flags in modality_mask]
    counts, known_counts = Counter(pattern), Counter(p for p, keep in zip(pattern, known) if keep)
    common = {"dataset": dataset, "seed": seed, "split": "validation", "visual": "V0",
              "status": STATUS, "human_review_status": "PENDING_HUMAN_REVIEW",
              "formal_approved_versions": 0, "canonical_denominator": len(canonical),
              "known_label_denominator": int(known.sum()), "unknown_label_rows": int((~known).sum())}
    public = [{**common, "type": "exclusive_pattern", "pattern": name,
               "n_utterances": counts[name], "n_known_label": known_counts[name],
               "coverage": counts[name] / len(canonical)}
              for name in ("NONE", "T", "A", "V", "TA", "TV", "AV", "TAV")]
    public += [{**common, "type": "modality_union", "pattern": mode,
                "n_utterances": int(modality_mask[:, i].sum()),
                "n_known_label": int((modality_mask[:, i] & known).sum()),
                "coverage": float(modality_mask[:, i].mean())}
               for i, mode in enumerate(MODALITIES)]
    private = [{"dataset": dataset, "seed": seed, "split": "validation", "key": key,
                "pattern": pattern[i], "known_label": bool(known[i]), "visual": "V0",
                "technical_available": dict(zip(MODALITIES, map(bool, modality_mask[i]))),
                "conditions": metadata[i]["conditions"], "status": STATUS,
                "human_review_status": "PENDING_HUMAN_REVIEW", "formally_approved": False}
               for i, key in enumerate(canonical)]
    return public, private


def load_inputs(source_root, repo, private):
    """Authenticate original Validation sources; E1 is never opened by this API."""
    source_root, repo, private = map(Path, (source_root, repo, private))
    frozen, old_private, frozen_hashes = _frozen_archive(repo, source_root)
    stage = source_root / "formal_modality_interference/local"
    rows, signed = load_behavior(stage, repo, model_source_root=source_root)
    if (signed["source_commit"] != frozen["source"]["source_commit"]
            or signed["private_artifact_sha256"] != frozen["source"]["private_artifact_sha256"]
            or signed["original_clean_inputs"] != frozen["source"]["original_clean_inputs"]):
        raise ValueError("Fresh signed Validation inputs differ from the pinned availability audit")
    original, canonical = full_original(stage, repo, source_root)
    jobs, availability, private_rows, coverage = [], [], [], {}
    for dataset in DATASETS:
        expected_keys, expected_mask, expected_conditions = None, None, None
        coverage[dataset] = {}
        for seed in SEEDS:
            job, matrix, observed, metadata, known = _job(
                dataset, seed, rows[dataset], original[dataset][seed], canonical[dataset], old_private)
            conditions = tuple(tuple((mode, tuple(item["conditions"][mode])) for mode in MODALITIES)
                               for item in metadata)
            if expected_keys is None:
                expected_keys, expected_mask, expected_conditions = job["keys"], observed.copy(), conditions
            elif (job["keys"] != expected_keys or not np.array_equal(observed, expected_mask)
                  or conditions != expected_conditions):
                raise ValueError("Canonical/technical condition coverage changed across original CMERC seeds")
            public, local = _availability(dataset, seed, canonical[dataset], observed, metadata, known)
            jobs.append(job)
            availability.extend(public)
            private_rows.extend(local)
            coverage[dataset][str(seed)] = {"canonical_rows": len(canonical[dataset]),
                                            "known_label_rows": len(job["keys"]),
                                            "unknown_label_rows": int((~known).sum()),
                                            "any_behavior_rows": int(job["observed"].any(axis=1).sum()),
                                            "row_keys_sha256": sha(json.dumps(job["keys"], separators=(",", ":")).encode())}
    private.mkdir(parents=True, exist_ok=True)
    path = private / "UTTERANCE_AVAILABILITY.jsonl"
    with path.open("w") as f:
        for row in private_rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    provenance = {"base_commit": BASE, "status": STATUS, "visual_version": "V0",
                  "split": "validation", "seeds": list(SEEDS), "feature_names": list(FEATURE_NAMES),
                  "target": "original_clean_top1_correct", "confidence": "original_frozen_C0",
                  "human_review_status": "PENDING_HUMAN_REVIEW", "formal_approved_versions": 0,
                  "formal_protocol_unchanged": True, "frozen_source_sha256": frozen_hashes,
                  "signed_behavior_source": signed, "coverage": coverage,
                  "old_private_outputs_sha256": frozen["private_output_sha256"],
                  "private_utterance_availability_sha256": sha(path.read_bytes()),
                  "e1_opened_during_behavior_loading": False, "test_data_accessed": False,
                  "cmerc_forwards": 0, "new_perturbations": 0, "feature_extractions": 0}
    return jobs, provenance, availability


def load_comparator(source_root, repo, provenance, jobs):
    """Load existing E1 OOF solely for comparison after E2 fitting has finished."""
    source_root, repo = Path(source_root), Path(repo)
    expected = {dataset: [] for dataset in DATASETS}
    for job in jobs:
        for key, c0, r0 in zip(job["keys"], job["c0"], job["r0"], strict=True):
            expected[job["dataset"]].append({"seed": job["seed"], "dialogue_id": key[0],
                                              "utterance_id": key[1], "source_utterance_index": key[2],
                                              "c0": float(c0), "r0": int(r0)})
    values, receipt = load_e1(source_root / "formal_modality_interference/local", repo,
                              source_root / "confidence_calibration/clean_e1/local",
                              provenance["signed_behavior_source"], expected_behavior=expected)
    aligned = {dataset: {} for dataset in DATASETS}
    for job in jobs:
        comparator = values[job["dataset"]][job["seed"]]
        if set(comparator) != set(job["keys"]):
            raise ValueError("E1 comparator roster differs from original Clean Validation keys")
        result = np.asarray([comparator[key] for key in job["keys"]], dtype=np.float64)
        if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
            raise ValueError("E1 comparator contains invalid probabilities")
        aligned[job["dataset"]][job["seed"]] = result
    return aligned, {**receipt, "status": STATUS, "loaded_by_comparison_only_api": True,
                     "not_an_e2_input": True}
