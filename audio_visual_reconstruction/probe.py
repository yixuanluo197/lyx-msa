"""Measure held-out representation quality on identical known, observed utterances."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from hybrid_feature_reproduction.data import load_arrays, read_alignment
from scripts.evaluate_checkpoint import classification_metrics, dataset_config


ROLES = ("train", "validation")
BASE_KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
REFERENCE_COLUMNS = (*BASE_KEYS, "canonical_utterance_index", "masked_labels", "lyx_text",
                     "audio", "audio_valid", "visual", "visual_valid")
ARMS = {"A": ("official_audio", "official_visual"), "B": ("rebuilt_audio", "official_visual"),
        "C": ("official_audio", "rebuilt_visual"), "D": ("rebuilt_audio", "rebuilt_visual")}


def aligned_candidate(path, reference, width):
    with np.load(path, allow_pickle=False) as stored:
        if "source_utterance_index" in stored:
            reference_index = "source_utterance_index"
            stored_index = reference_index
        else:
            reference_index = "canonical_utterance_index"
            stored_index = "utterance_index"
        expected = list(zip(reference["dialogue_id"].tolist(), reference["utterance_id"].tolist(),
                            reference[reference_index].tolist(), strict=True))
        source = list(zip(stored["dialogue_id"].tolist(), stored["utterance_id"].tolist(),
                          stored[stored_index].tolist(), strict=True))
        if len(expected) != len(source) or len(set(source)) != len(source) or set(expected) != set(source):
            raise ValueError(f"Candidate and official reference keys differ: {path}")
        location = {key: row for row, key in enumerate(source)}
        order = [location[key] for key in expected]
        features, valid = stored["features"][order], stored["valid"][order]
    if features.shape != (len(expected), width) or features.dtype != np.float32 or valid.dtype != np.bool_:
        raise ValueError(f"Unexpected candidate shape or dtype: {path}")
    if not np.isfinite(features).all() or np.count_nonzero(features[~valid]):
        raise ValueError(f"Non-finite values or nonzero placeholders: {path}")
    return features, valid


def overlap_statistics(reference, candidate):
    left, right = (np.asarray(x, dtype=np.float64) for x in (reference, candidate))
    result = {"rows": len(left), "official_mean": float(left.mean()), "rebuilt_mean": float(right.mean()),
              "official_std": float(left.std()), "rebuilt_std": float(right.std()),
              "official_row_norm_mean": float(np.linalg.norm(left, axis=1).mean()),
              "rebuilt_row_norm_mean": float(np.linalg.norm(right, axis=1).mean())}
    if left.shape != right.shape:
        return result
    both = (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)) > 0
    corr = {}
    for axis, name in ((0, "column_pearson"), (1, "row_pearson")):
        u, v = (x - x.mean(axis=axis, keepdims=True) for x in (left, right))
        norm = np.linalg.norm(u, axis=axis) * np.linalg.norm(v, axis=axis)
        valid = norm > 0
        values = (u * v).sum(axis=axis)[valid] / norm[valid]
        corr[name] = {"defined": int(valid.sum()), "median": float(np.median(values)) if valid.any() else None}
    denom = np.linalg.norm(left[both], axis=1) * np.linalg.norm(right[both], axis=1)
    cosine = (left[both] * right[both]).sum(axis=1) / denom
    return {**result, **corr, "row_cosine_mean": float(cosine.mean()) if both.any() else None,
            "mae": float(np.abs(left - right).mean()), "rmse": float(np.sqrt(np.square(left - right).mean()))}


def fit_probe(features, masks, roles, labels, modes, dataset):
    names = dataset_config(dataset).class_names
    projected = {role: [] for role in roles}
    for mode in modes:
        scaler = StandardScaler().fit(features["train"][mode][masks["train"]])
        width = features["train"][mode].shape[1]
        for role in roles:
            projected[role].append(scaler.transform(features[role][mode][masks[role]]) / np.sqrt(width))
    train, valid = (np.concatenate(projected[role], axis=1) for role in roles)
    model = RidgeClassifier(alpha=1.0).fit(train, labels["train"][masks["train"]])
    predicted = model.predict(valid)
    return classification_metrics(labels["validation"][masks["validation"]], predicted, names)


def evaluate(dataset, reference, recipe):
    evidence = read_alignment(reference)
    shapes = (1582, 342) if dataset == "IEMOCAP" else (300, 342)
    values, labels, validity, evidence_rows = {}, {}, {}, {}
    for role in ROLES:
        rows = load_arrays(dataset, role, reference, evidence, REFERENCE_COLUMNS)
        values[role] = {"text": rows["lyx_text"].mean(axis=1), "official_audio": rows["audio"],
                        "official_visual": rows["visual"]}
        flags = {f"official_{name}": rows[f"{name}_valid"] for name in ("audio", "visual")}
        proof = {"reference_sha256": evidence["datasets"][dataset]["roles"][role]["sha256"]}
        for modal, width in zip(("audio", "visual"), shapes, strict=True):
            candidate = Path(recipe[modal][role])
            values[role][f"rebuilt_{modal}"], flags[f"rebuilt_{modal}"] = aligned_candidate(candidate, rows, width)
            joint = flags[f"official_{modal}"] & flags[f"rebuilt_{modal}"]
            if not joint.any():
                raise ValueError(f"No usable {modal} intersection in {dataset}/{role}")
            proof[modal] = {"candidate_sha256": sha256(candidate), "joint": int(joint.sum()),
                            **overlap_statistics(values[role][f"official_{modal}"][joint],
                                                 values[role][f"rebuilt_{modal}"][joint])}
        if "historical_visual" in recipe:
            candidate = Path(recipe["historical_visual"][role])
            values[role]["historical_visual"], flags["historical_visual"] = aligned_candidate(
                candidate, rows, int(recipe["historical_visual"]["width"]))
            proof["historical_visual_sha256"] = sha256(candidate)
        labels[role] = rows["masked_labels"]
        validity[role] = flags
        evidence_rows[role] = {**proof, "rows": len(labels[role]),
                               "native_observed": {name: int(ok.sum()) for name, ok in flags.items()}}

    common = {role: (labels[role] >= 0) & np.logical_and.reduce(list(validity[role].values())) for role in ROLES}
    if not all(mask.any() for mask in common.values()):
        raise ValueError("The shared labeled feature cohort is empty")
    probes = {name: ("text", *modes) for name, modes in ARMS.items()}
    probes["text_audio_fixed"] = ("text", "official_audio")
    for mode in values["train"]:
        if mode.endswith("visual"):
            probes[f"{mode}_only"] = (mode,)
            probes[f"{mode}_with_text_audio"] = ("text", "official_audio", mode)
    return {"dataset": dataset, "roles": evidence_rows, "seed_free_ridge_alpha": 1.0,
            "shared_rows": {role: int(mask.sum()) for role, mask in common.items()},
            "metrics": {name: fit_probe(values, common, ROLES, labels, modes, dataset) for name, modes in probes.items()},
            "test_opened": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.dataset, args.reference, read_json(args.recipe)[args.dataset])
    result["recipe_sha256"] = sha256(args.recipe)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
