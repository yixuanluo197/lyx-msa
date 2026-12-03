"""Compare reference and V2 features on identical, allowlisted Train/Validation utterances."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment

from canonical_split.verify_split import read_verified_source
from downstream_v2.data import prepare_dialogues
from downstream_v2.run import FEATURES, MANIFEST
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, sha256
from .diagnostic_ablation import DATASET, MODALITIES, ridge_rows, role_arrays


def load_role(items, raw, roberta):
    if not items or any(x["dataset"] != DATASET or x["split"] not in ("train", "validation") for x in items):
        raise ValueError("Reference features are restricted to Canonical Train/Validation")
    y, known, _, v2_valid = role_arrays(items)
    features = {name: [] for name in MODALITIES}
    released_labels, speaker_agrees = [], 0
    differing_order, moved_slots = [], 0
    for row in items:
        key = row["dialogue_id"]
        if not key.startswith(("Ses01", "Ses02", "Ses03", "Ses04")):
            raise ValueError("Reference row outside allowable IEMOCAP training sessions")
        ids = list(raw[0][key])
        if len(set(ids)) != len(ids) or set(ids) != set(row["utterance_ids"]):
            raise ValueError(f"Utterance membership differs for {key}")
        positions = {name: i for i, name in enumerate(ids)}
        order = np.asarray([positions[name] for name in row["utterance_ids"]])
        if ids != row["utterance_ids"]:
            differing_order.append(key)
            moved_slots += int((order != np.arange(len(order))).sum())
        features["text"].append(np.stack([np.asarray(roberta[i][key], dtype=np.float32)[order]
                                          for i in range(2, 6)], axis=1))
        features["audio"].append(np.asarray(raw[4][key], dtype=np.float32)[order])
        features["visual"].append(np.asarray(raw[5][key], dtype=np.float32)[order])
        released_labels.extend(np.asarray(raw[2][key])[order])
        # Match the exact one-hot rows produced by the release IEMOCAPDataset.
        reference = np.asarray([[1, 0] if speaker == "M" else [0, 1] for speaker in raw[1][key]])
        if any(speaker not in ("M", "F") for speaker in raw[1][key]):
            raise ValueError(f"Unknown released speaker for {key}")
        speaker_agrees += int((reference[order] == row["speakers"].numpy()).all(axis=1).sum())
    features = {name: np.concatenate(values) for name, values in features.items()}
    sizes = {"text": (4, 1024), "audio": (1582,), "visual": (342,)}
    for name, x in features.items():
        if x.shape != (len(y), *sizes[name]) or not np.isfinite(x).all():
            raise ValueError(f"Reference feature shape or finite check failed: {name}")
    valid = {"text": v2_valid["text"], "audio": v2_valid["audio"],
             "visual": v2_valid["visual"] & (features["visual"] != 0).any(axis=1)}
    released_labels = np.asarray(released_labels)
    evidence = {"dialogues": len(items), "utterance_id_joined": len(y), "speaker_row_match": speaker_agrees,
                "source_order_differs_dialogues": differing_order, "source_order_moved_rows": moved_slots,
                "v2_known": int(known.sum()), "known_release_label_agreement": int((released_labels[known] == y[known]).sum()),
                "v2_known_class_counts": [int((y[known] == i).sum()) for i in range(6)],
                "released_classes_for_v2_unknown_counts": dict(sorted(Counter(int(x) for x in released_labels[~known]).items())),
                "release_visual_all_zero": int((~(features["visual"] != 0).any(axis=1)).sum()),
                "joint_visual_observed": int(valid["visual"].sum())}
    return features, valid, evidence


def audio_alignment(roles):
    train, valid = [(v2["audio"].astype(np.float64), ref["audio"].astype(np.float64))
                    for _, _, v2, ref, _ in roles]
    a, b = train
    var_a, var_b = a.std(axis=0), b.std(axis=0)
    last_a, last_b = valid
    keep_a, keep_b = var_a > 1e-10, var_b > 1e-10

    def centered_unit(x):
        c = x - x.mean(axis=0)
        scale = np.linalg.norm(c, axis=0)
        out = np.full_like(c, np.nan)
        return np.divide(c, scale, out=out, where=(scale > 1e-10))

    # One-to-one assignment estimated only from Train. Absolute correlation permits sign changes.
    ai, bi = np.flatnonzero(keep_a), np.flatnonzero(keep_b)
    left, right = centered_unit(a[:, ai]), centered_unit(b[:, bi])
    correlation = left.T @ right
    ii, jj = linear_sum_assignment(-np.abs(correlation))
    ia, ib = ai[ii], bi[jj]
    validation_corr = (centered_unit(last_a[:, ia]) * centered_unit(last_b[:, ib])).sum(axis=0)
    common = keep_a & keep_b
    same_train = (centered_unit(a[:, common]) * centered_unit(b[:, common])).sum(axis=0)
    same_val = (centered_unit(last_a[:, common]) * centered_unit(last_b[:, common])).sum(axis=0)

    def quantify(x):
        candidates = len(x)
        x = x[np.isfinite(x)]
        return {"compared": len(x), "undefined": candidates - len(x), "median_pearson": float(np.median(x)),
                "median_abs_pearson": float(np.median(np.abs(x))),
                "abs_pearson_ge_0_90": int((np.abs(x) >= 0.90).sum()),
                "abs_pearson_ge_0_99": int((np.abs(x) >= 0.99).sum())}

    return {"same_index_train": quantify(same_train), "same_index_validation": quantify(same_val),
            "train_assigned_train": quantify(correlation[ii, jj]),
            "train_assigned_validation": quantify(validation_corr),
            "assignment_same_indices": int((ia == ib).sum()),
            "note": "Evidence of numerical correspondence only; correlated fields are ambiguous and release field names are unavailable."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    split = REPO / "canonical_split/canonical_split_manifest.json"
    if sha256(split) != CANONICAL_SHA:
        raise ValueError("Canonical manifest drift")
    metadata = json.loads(split.read_text())["datasets"][DATASET]
    # The pinned monolithic public archives carry other roles. Decode the containers,
    # then index features, labels and speakers only at the allowed Train/Validation IDs.
    raw, roberta = [read_verified_source(args.official / name, metadata["source_files"][name],
                                         lambda f: pickle.load(f, encoding="latin1"))[0]
                    for name in ("IEMOCAP_features.pkl", "iemocap_features_roberta.pkl")]
    roles = []
    evidence = {"canonical_sha256": CANONICAL_SHA, "feature_manifest_sha256": sha256(MANIFEST),
                "roles_used": ["train", "validation"], "official_files":
                {name: src["sha256"] for name, src in metadata["source_files"].items()}}
    for role in evidence["roles_used"]:
        rows = prepare_dialogues(FEATURES, MANIFEST, DATASET, role)
        if [r["dialogue_id"] for r in rows] != metadata["splits"][role]["dialogue_ids"]:
            raise ValueError("Unexpected role membership")
        published, valid, summary = load_role(rows, raw, roberta)
        y, known, v2, _ = role_arrays(rows)
        evidence[role] = summary
        roles.append((y, known, v2, published, valid))
    evidence["audio_column_diagnostic"] = audio_alignment(roles)
    rows = []
    # Each one-modality swap, all released, all V2; one joint visual mask across the conditions.
    for swap in ((), *((name,) for name in MODALITIES), MODALITIES):
        arrays = [(y, known, {name: (official if name in swap else v2)[name] for name in MODALITIES}, valid)
                  for y, known, v2, official, valid in roles]
        for row in ridge_rows(*arrays):
            row["source_condition"] = "+".join(swap) or "v2_only"
            rows.append(row)
    with args.output_csv.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with args.output_json.open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2)
        file.write("\n")
    print(f"Compared {len(rows)} Canonical Validation metric rows. Feature extraction and M³Net/CMERC weights unchanged.")


if __name__ == "__main__":
    main()
