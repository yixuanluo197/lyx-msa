"""Score IEMOCAP visual sources on identical, jointly observed Train/Validation rows."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier

from downstream_v2.metrics import CLASSES
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json
from scripts.evaluate_checkpoint import classification_metrics


REPO = Path(__file__).resolve().parents[1]
ROLE_NAMES = ("train", "validation")
SOURCES = ("official_denseface", "v2_c100", "rebuilt_denseface")


def checked_npz(path, expected_sha256):
    if sha256(path) != expected_sha256:
        raise ValueError(f"Unverified feature shard: {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def pair_keys(rows):
    pairs = list(zip(rows["dialogue_id"].tolist(), rows["utterance_id"].tolist(), strict=True))
    if len(pairs) != len(set(pairs)):
        raise ValueError("Feature shard contains duplicate utterance keys")
    return pairs


def reindex(source, reference, *, verify_source):
    before, after = pair_keys(source), pair_keys(reference)
    indices = {pair: idx for idx, pair in enumerate(before)}
    if indices.keys() != set(after):
        raise ValueError("Utterance ID coverage differs")
    indices = np.asarray([indices[pair] for pair in after])
    if not np.array_equal(source["utterance_index"][indices], reference["canonical_utterance_index"]):
        raise ValueError("Canonical utterance indices differ")
    if verify_source and not np.array_equal(source["source_utterance_index"][indices], reference["source_utterance_index"]):
        raise ValueError("Released utterance indices differ")
    return source["features"][indices], source["valid"][indices]


def read_roles(rebuilt_root):
    original = REPO / "features_reconstructed_v2/hybrid_text_20261204/aligned"
    old = REPO / "features_reconstructed_v2/full_generation/IEMOCAP/visual"
    staged = original / "HYBRID_FEATURE_MANIFEST.json"
    published = REPO / "hybrid_feature_reproduction/HYBRID_FEATURE_MANIFEST.json"
    if sha256(staged) != sha256(published):
        raise ValueError("Published hybrid alignment receipt drift")
    archive = read_json(published)
    if archive["canonical_sha256"] != CANONICAL_SHA:
        raise ValueError("Canonical split differs")
    roles = {}
    for role in ROLE_NAMES:
        member = archive["datasets"]["IEMOCAP"]["roles"][role]
        reference = checked_npz(original / member["path"], member["sha256"])
        archived = read_json(old / f"{role}.json")
        rebuilt = read_json(rebuilt_root / f"{role}.json")
        if (rebuilt["canonical_sha256"] != CANONICAL_SHA or rebuilt["split"] != role
                or rebuilt["test_labels_accessed"] or rebuilt["media_overrides_sha256"] is not None):
            raise ValueError("The reconstructed shard is not the unchanged Canonical Train/Validation media")
        previous = checked_npz(old / f"{role}.npz", archived["feature_sha256"])
        current = checked_npz(rebuilt_root / f"{role}.npz", rebuilt["feature_sha256"])
        values = {SOURCES[0]: (reference["visual"], reference["visual_valid"]),
                  SOURCES[1]: reindex(previous, reference, verify_source=False),
                  SOURCES[2]: reindex(current, reference, verify_source=True)}
        masks = {name: valid for name, (_, valid) in values.items()}
        common = np.logical_and.reduce(list(masks.values()))
        keep = common & (reference["masked_labels"] >= 0) & reference["audio_valid"] & reference["lyx_text_valid"]
        roles[role] = {"labels": reference["masked_labels"], "keep": keep, "visual": values,
                       "text": reference["lyx_text"].mean(axis=1), "audio": reference["audio"],
                       "receipts": {"official": member["sha256"], "c100": archived["feature_sha256"],
                                    "rebuilt": rebuilt["feature_sha256"]}}
    return roles


def standardized(train, validation):
    x, y = train.astype(np.float64), validation.astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    scale *= np.sqrt(x.shape[1])
    return (x - mean) / scale, (y - mean) / scale


def paired_profiles(role):
    keep = role["keep"]
    matrices = {key: value[keep].astype(np.float64) for key, (value, _) in role["visual"].items()}
    norms = {key: np.linalg.norm(value, axis=1) for key, value in matrices.items()}
    left, right = (matrices[key] for key in (SOURCES[0], SOURCES[2]))
    cosine = (left * right).sum(axis=1) / (norms[SOURCES[0]] * norms[SOURCES[2]])
    x, y = (value - value.mean(axis=0) for value in (left, right))
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    channels = (x[:, den > 0] * y[:, den > 0]).sum(axis=0) / den[den > 0]
    # Subsample the same utterance rows for dimension-independent distance geometry.
    sample = np.linspace(0, int(keep.sum()) - 1, min(512, int(keep.sum())), dtype=np.int64)
    triangle = np.triu_indices(len(sample), 1)
    geometry = {}
    for key, values in matrices.items():
        normalized = values[sample] / norms[key][sample, None]
        geometry[key] = (normalized @ normalized.T)[triangle]
    return {
        "rows": int(len(keep)), "visual_valid_rows": {key: int(v.sum()) for key, (_, v) in role["visual"].items()},
        "common_labeled_rows": int(keep.sum()), "shard_sha256": role["receipts"],
        "distributions": {key: {"coordinate_mean": float(values.mean()), "coordinate_std": float(values.std()),
                                 "coordinate_p05_p50_p95": np.quantile(values, [.05, .5, .95]).tolist(),
                                 "row_norm_median": float(np.median(norms[key]))} for key, values in matrices.items()},
        "official_rebuilt_native_coordinate_row_cosine_median": float(np.median(cosine)),
        "official_rebuilt_native_coordinate_channel_pearson_median": float(np.median(channels)),
        "official_rebuilt_native_coordinate_channel_abs_pearson_median": float(np.median(abs(channels))),
        "native_coordinate_channels_nonconstant": int(len(channels)),
        "sample_pair_geometry_rows": int(len(sample)),
        "pearson_of_pairwise_utterance_cosines_to_official": {
            key: float(np.corrcoef(geometry[SOURCES[0]], geometry[key])[0, 1]) for key in SOURCES[1:]},
    }


def fit_probe(roles):
    train, val = (roles[name] for name in ROLE_NAMES)
    a, b = train["keep"], val["keep"]
    yt, yv = train["labels"][a], val["labels"][b]
    text, audio = [standardized(train[name][a], val[name][b]) for name in ("text", "audio")]

    def classify(pairs):
        left, right = (np.concatenate(segments, axis=1) for segments in zip(*pairs, strict=True))
        pred = RidgeClassifier(alpha=1, solver="cholesky").fit(left, yt).predict(right)
        return classification_metrics(yv, pred, CLASSES["IEMOCAP"])

    baseline = classify([text, audio])
    results = {"fixed_text_audio": baseline}
    for name in SOURCES:
        visual = standardized(train["visual"][name][0][a], val["visual"][name][0][b])
        only = classify([visual])
        fusion = classify([text, audio, visual])
        results[name] = {"visual_only": only, "with_fixed_text_audio": fusion,
                         "visual_gain_weighted_f1_pp": fusion["weighted_f1"] - baseline["weighted_f1"]}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roles = read_roles(args.input_directory)
    receipt = {"canonical_sha256": CANONICAL_SHA, "roles": {role: paired_profiles(roles[role]) for role in ROLE_NAMES},
               "probe": "Train-only Ridge alpha=1, standardized blocks, sqrt(width) scaling",
               "selection": "joint visual visibility, raw label known, fixed audio and text observed",
               "validation": fit_probe(roles), "test_labels_read": False}
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
