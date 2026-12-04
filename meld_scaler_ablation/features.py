"""Reproduce StandardScaler and compare MELD representations on Train and Validation."""

import argparse
import csv
from hashlib import sha256 as array_digest
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, verify_arrays, write_json
from meld_audio_official_recovery import minimal, minimal_apply
from meld_audio_official_recovery.evidence import upstream_endpoint_probe as official
from scripts.evaluate_checkpoint import classification_metrics, dataset_config


ROOT = minimal.REPO
PREVIOUS = ROOT / "features_reconstructed_v2/meld_audio_official_recovery_20261204/minimal"
RUNTIME = ROOT / "features_reconstructed_v2/meld_scaler_ablation_20261204"
PUBLISHED = ROOT / "meld_scaler_ablation"
BASE_WEIGHT_SHA = "0fc6b6d794353e3fd9ee82cfe42565f373c57f46d7588d5f10c4839c46be7ca8"
BASE_SHARDS = {
    "train": "101a593d4ff71265c5534f80ffa868eb410f25378395a63511b275adc1156728",
    "validation": "83ef8262974710a1348018e18e70f67be83c8ee9ac7aeb4d408a2c43adba0544",
}
BASE_RECEIPT = ROOT / "meld_audio_official_recovery/evidence/minimal_fit_receipt.json"
ROLES = ("train", "validation")
GROUPS = ("A_standard", "B_minmax", "official_release")
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
QUANTILE_FIELDS = tuple(f"p{round(100 * q):02d}" for q in QUANTILES)
STATS = ("min", "max", "mean", "std", *QUANTILE_FIELDS)
CLASSES = dataset_config("MELD").class_names


def array_sha(values):
    return array_digest(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def read_cache(role):
    return minimal_apply.read_cache_rows(role, minimal.RAW / f"{role}_6373_aligned.npz", minimal.RUNTIME,
                                         minimal.CANONICAL)


def sequence_replay(cache, selector, transformed):
    count = len(cache["features"])
    keys = list(zip(cache["dialogue_id"].tolist(), cache["utterance_id"].tolist(), strict=True))
    layout = dict.fromkeys(dialogue for dialogue, _ in keys)
    expected = {key: j for j, key in enumerate(keys)}
    source_groups = {}
    for dialogue, utterance in keys:
        source_groups.setdefault(dialogue, []).append(utterance)
    x, mask, _, groups = minimal.sequences(cache["features"], cache["valid"], cache["dialogue_id"],
                                          cache["utterance_id"], selector)
    if x.shape != (len(layout), 33, 1611) or x.dtype != np.float32:
        raise ValueError("Frozen Standard input is not the fixed 33-step float32 tensor")
    order = []
    for i, (dialogue, indices) in enumerate(zip(layout, groups, strict=True)):
        want_indices = [expected[dialogue, utterance] for utterance in sorted(source_groups[dialogue])]
        if indices.tolist() != want_indices:
            raise ValueError("Unexpected 33-step dialogue or utterance order")
        if x[i, len(indices):].any() or mask[i, len(indices):].any():
            raise ValueError("Frozen Standard padding is not zero and masked")
        if not np.array_equal(x[i, :len(indices)].view(np.uint32), transformed[indices].view(np.uint32)):
            raise ValueError("Frozen Standard transform differs from the signed source formula")
        if not np.array_equal(mask[i, :len(indices)], cache["valid"][indices]):
            raise ValueError("Frozen Standard mask differs from source audio availability")
        order.extend(want_indices)
    if len(order) != count or set(order) != set(range(count)):
        raise ValueError("Invalid bijective packing of signed sources")
    return {"coordinates_shape": list(transformed.shape), "coordinate_rows_sha256_float32_c_order": array_sha(transformed),
            "padded_input_shape": list(x.shape), "padded_input_sha256_float32_c_order": array_sha(x),
            "mask_sha256_bool_c_order": array_sha(mask), "signed_formula_reassembly_bitwise_equal": True}


def standard_transform(cache, selector):
    coordinates, mean, scale = selector
    valid = cache["valid"]
    dest = np.zeros((len(valid), len(coordinates)), dtype=np.float32)
    # The reference subtract/divide uses the signed float32 parameters and does not fit a scaler.
    dest[valid] = np.subtract(cache["features"][valid][:, coordinates], mean)
    dest[valid] = np.divide(dest[valid], scale)
    return dest


def standard_head(args):
    if sha256(PREVIOUS / "encoder.json") != sha256(BASE_RECEIPT):
        raise ValueError("Original Standard encoder fit receipt differs from published evidence")
    selector = minimal.load_selector(minimal.SELECTOR)
    tf = minimal_apply.tensorflow()
    model, encoder, fit = minimal.load_fitted(PREVIOUS / "encoder.npz", BASE_WEIGHT_SHA, minimal.SELECTOR, tf)
    if fit["selected"]["epoch"] != 10 or len(fit["history"]) != 10:
        raise ValueError("Expected selected original StandardScaler checkpoint at epoch 10")
    output = args.stage / "STANDARD_HEAD_AND_1611.json"
    receipt = {"base_revision": "0652b761c6bbd8af2f5ba78284c8f126e0668f11", "canonical_sha256": CANONICAL_SHA,
               "raw_cache_sha256": minimal.RAW_SHA, "selector_sha256": minimal.SELECTOR_SHA,
               "selector_receipt_sha256": minimal.SELECTOR_RECEIPT_SHA, "fit_checkpoint_sha256": BASE_WEIGHT_SHA,
               "fit_receipt_sha256": sha256(BASE_RECEIPT), "replay_source_sha256": sha256(Path(minimal_apply.__file__)),
               "replay_tensorflow": tf.__version__, "scope": list(ROLES), "test_accessed": False,
               "reference_1611": "Signed float32 original input transform and independent 33-step keyed packing. "
                                 "The baseline release contains no standalone 1611-coordinate checkpoint.",
               "validation_loss_available_for_epochs": [fit["selected"]["epoch"]],
               "training_loss_history_original": fit["history"], "roles": {}}
    for role in ROLES:
        rows, cache = read_cache(role)
        transformed = standard_transform(cache, selector)
        packed = sequence_replay(cache, selector, transformed)
        old_path = PREVIOUS / f"{role}.npz"
        replay_path = args.stage / "standard_replay" / f"{role}.npz"
        if sha256(old_path) != BASE_SHARDS[role] or sha256(replay_path) != BASE_SHARDS[role]:
            raise ValueError(f"{role}: Standard 300D archive reproduction is not byte-identical")
        receipt["roles"][role] = {**packed, "baseline_and_replay_300d_npz_sha256": BASE_SHARDS[role],
                                   "replayed_300d_archive_bitwise_equal": True,
                                   "raw_valid_audio": int(np.count_nonzero(cache["valid"]))}
        if role == "validation":
            out, valid, _, probabilities, _ = minimal_apply.infer(cache["features"], cache["valid"],
                                                                   cache["missing_reason"], rows, selector,
                                                                   (model, encoder), with_head=True)
            with np.load(replay_path, allow_pickle=False) as frozen:
                if (not np.array_equal(out.view(np.uint32), frozen["features"].view(np.uint32))
                        or not np.array_equal(valid, frozen["valid"])):
                    raise ValueError("Independent StandardScaler head pass differs from frozen embedding pass")
            labels, p = cache["label"][valid], probabilities[valid]
            metrics = classification_metrics(labels, p.argmax(axis=-1), CLASSES)
            if abs(metrics["weighted_f1"] / 100 - fit["selected"]["validation_weighted_f1"]) > 1e-10:
                raise ValueError("Recorded StandardScaler score and independent CPU score differ")
            validation_loss = tf.keras.losses.categorical_crossentropy(tf.one_hot(labels, 7), p)
            metrics.update({"validation_loss": float(tf.reduce_mean(validation_loss)),
                            "validation_loss_definition": "Mean categorical cross-entropy over valid Validation audio rows",
                            "validation_loss_epoch": fit["selected"]["epoch"]})
            receipt["validation_head"] = metrics
    write_json(output, receipt)
    print(sha256(output))


def original_in_canonical_order(role, released, cache, canonical):
    offset = canonical["splits"][role]["feature_id_offset"]
    keys = [f"{int(d) - offset}_{int(u)}" for d, u in zip(cache["dialogue_id"], cache["utterance_id"], strict=True)]
    if len(keys) != len(set(keys)) or set(keys) != released.keys():
        raise ValueError(f"Historical {role} coordinates cannot be keyed by the canonical utterances")
    values = np.stack([released[key] for key in keys])
    if values.shape != (len(keys), 1611) or not np.isfinite(values).all():
        raise ValueError(f"Historical {role} coordinates are invalid")
    return values, np.any(values != 0, axis=1)


def minmax_transform(cache, selector_path, coordinates):
    with np.load(selector_path, allow_pickle=False) as data:
        if not np.array_equal(coordinates, data["coordinates"]):
            raise ValueError("MinMax candidate does not use the signed L2 coordinates in the same order")
        lower, upper, denom = (data[key] for key in ("train_min", "train_max", "scale"))
    if any(a.dtype != np.float32 or a.shape != (1611,) or not np.isfinite(a).all() for a in (lower, upper, denom)):
        raise ValueError("MinMax scaler is not finite float32 over 1,611 signed columns")
    if not np.array_equal(denom, np.where(upper == lower, np.float32(1), upper - lower)) or np.any(denom <= 0):
        raise ValueError("MinMax denominators do not match the frozen constant-column rule")
    values = np.zeros((len(cache["valid"]), 1611), dtype=np.float32)
    valid = cache["valid"]
    values[valid] = (cache["features"][valid][:, coordinates] - lower) / denom
    if not np.isfinite(values).all() or np.any(np.all(values[valid] == 0, axis=1)):
        raise ValueError("MinMax would mask a valid utterance or produce non-finite inputs")
    return values, lower, upper


def statistics(values, axis=None):
    summaries = [np.min(values, axis=axis), np.max(values, axis=axis), np.mean(values, axis=axis, dtype=np.float64),
                 np.std(values, axis=axis, dtype=np.float64), *np.quantile(values, QUANTILES, axis=axis)]
    return dict(zip(STATS, summaries, strict=True))


def global_statistics(values, valid):
    available = values[valid]
    norms = np.linalg.norm(available.astype(np.float64), axis=1)
    return {"dtype": str(values.dtype), "all_utterances": len(valid), "observed_utterances": len(available),
            "absent_or_zero_utterances": int((~valid).sum()), "absent_or_zero_fraction": float((~valid).mean()),
            "observed_element_zero_fraction": float(np.mean(available == 0)),
            "all_element_zero_fraction": float(np.mean(values == 0)),
            "observed_matrix_l2": float(np.linalg.norm(norms)),
            "observed_element_distribution": {k: float(value) for k, value in statistics(available).items()},
            "observed_utterance_l2_distribution": {k: float(value) for k, value in statistics(norms).items()}}


def outside(values, minimum, maximum):
    below = np.maximum(minimum - values, 0)
    above = np.maximum(values - maximum, 0)
    total = below.size
    count_below, count_above = np.count_nonzero(below), np.count_nonzero(above)
    outside_range = (below > 0) | (above > 0)
    return {"cells": total, "cells_below": int(count_below), "cells_above": int(count_above),
            "fraction_below": float(count_below / total), "fraction_above": float(count_above / total),
            "cells_outside": int(count_below + count_above), "fraction_outside": float((count_below + count_above) / total),
            "utterances_affected": int(np.count_nonzero(np.any(outside_range, axis=1))),
            "columns_affected": int(np.count_nonzero(np.any(outside_range, axis=0))),
            "maximum_below_distance": float(np.max(below)), "maximum_above_distance": float(np.max(above))}


def distances(values, reference):
    # Integrate absolute differences of empirical quantiles. Historical column identity is unknown.
    points = (np.arange(4096, dtype=np.float64) + 0.5) / 4096

    def distance(x, y):
        return float(np.mean(np.abs(np.quantile(x, points) - np.quantile(y, points))))

    return {"pooled_quantile_w1_midpoint_4096": distance(values, reference),
            "column_mean_distribution_w1_midpoint_4096": distance(values.mean(axis=0), reference.mean(axis=0)),
            "column_std_distribution_w1_midpoint_4096": distance(values.std(axis=0), reference.std(axis=0)),
            "utterance_l2_distribution_w1_midpoint_4096": distance(np.linalg.norm(values, axis=1),
                                                                  np.linalg.norm(reference, axis=1))}


def read300(role, rows, cache, directory, expected_sha=None):
    path = directory / f"{role}.npz"
    if expected_sha and sha256(path) != expected_sha:
        raise ValueError(f"Unexpected signed audio artifact {path}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if arrays.pop("source_utterance_index").tolist() != [row["source_utterance_index"] for row in rows]:
        raise ValueError(f"{role}: 300D feature source indices differ from Canonical order")
    verify_arrays(arrays, "MELD", "audio", rows)
    if not np.array_equal(arrays["valid"], cache["valid"]) or not np.array_equal(arrays["missing_reason"], cache["missing_reason"]):
        raise ValueError(f"{role}: 300D audio availability differs from the signed raw cache")
    return arrays["features"], arrays["valid"]


def per_column(writer, role, arm, layer, values, valid, sources):
    observed = values[valid]
    summaries = statistics(observed, axis=0)
    zeros = (observed == 0).mean(axis=0)
    for i, (index, name) in enumerate(sources):
        writer.writerow([role, arm, layer, i, index, name, len(observed),
                         *[f"{float(summaries[s][i]):.12g}" for s in STATS], f"{zeros[i]:.12g}"])


def norms_by_utterance(writer, role, rows, all_values):
    norms = [np.linalg.norm(v.astype(np.float64), axis=1) for v, _ in all_values]
    for i, row in enumerate(rows):
        writer.writerow([role, row["dialogue_id"], row["utterance_id"], row["source_utterance_index"],
                         *[cell for (_, valid), norm in zip(all_values, norms, strict=True)
                           for cell in (int(valid[i]), f"{norm[i]:.12g}")]])


def ridge(features):
    metrics = {}
    for name, arrays in features.items():
        train, labels = arrays["train"]
        validation, reference = arrays["validation"]
        scaler = StandardScaler().fit(train)
        clf = RidgeClassifier(alpha=1.0, solver="lsqr").fit(scaler.transform(train), labels)
        metrics[name] = classification_metrics(reference, clf.predict(scaler.transform(validation)), CLASSES)
    return metrics


def paired_heads(args, signed_b):
    baseline = read_json(args.stage / "STANDARD_HEAD_AND_1611.json")["validation_head"]
    fit_receipt = args.b / "encoder.json"
    if sha256(fit_receipt) != signed_b["fit_receipt_sha256"]:
        raise ValueError("MinMax encoder fit receipt differs from the replay receipt")
    fit_b = read_json(fit_receipt)
    candidate = signed_b["validation_audio_head"]
    replay = signed_b["validation_prediction_replay"]
    gpu_receipt = args.b / "validation_gpu_replay.json"
    gpu_replay = read_json(gpu_receipt)
    if (replay["identical_per_utterance_class_ids"] is not True
            or sha256(gpu_receipt) != replay["fit_gpu_receipt_sha256"]
            or gpu_replay["class_ids_sha256"] != replay["class_ids_sha256"]
            or gpu_replay["checkpoint_sha256"] != signed_b["fit_sha256"]
            or gpu_replay["test_accessed"] is not False
            or not replay["count"] == candidate["scored"] == fit_b["validation_head"]["scored"] == baseline["num_samples"]
            or not 0 <= replay["max_reported_metric_delta"] <= 1e-14):
        raise ValueError("MinMax head replay lacks exact per-utterance classification parity or has unequal cohort size")
    precision_recall_f1 = ("precision", "recall", "f1")
    per_class = []
    for index, name in enumerate(CLASSES):
        item = candidate["per_emotion"][name]
        per_class.append({"class_id": index, "class_name": name, "support": item["support"],
                          **{metric: 100 * item[metric] for metric in precision_recall_f1}})
    if [row["support"] for row in baseline["per_class"]] != [row["support"] for row in per_class]:
        raise ValueError("MinMax and StandardScaler head cohorts disagree by class")
    return {"units": "Accuracy and F1 in percent; loss is categorical cross-entropy per valid utterance",
            "A_standard": baseline,
            "B_minmax": {"num_samples": candidate["scored"], "per_class": per_class,
                         "validation_predictions_cpu_gpu": replay,
                         "validation_loss": fit_b["selected"]["validation_loss"],
                         "validation_loss_epoch": fit_b["selected"]["epoch"],
                         **{metric: 100 * candidate[metric] for metric in ("accuracy", "weighted_f1", "macro_f1")}}}


def compare(args):
    selector = minimal.load_selector(minimal.SELECTOR)
    coordinates = selector[0]
    export_receipt = args.b / "MINMAX_AUDIO_RECEIPT.json"
    signed_b = read_json(export_receipt)
    if signed_b.get("test_accessed") is not False:
        raise ValueError("The candidate receipt must establish Train/Validation only scope")
    b_scaler_sha = sha256(args.b / "scaler.npz")
    if signed_b["scaler_sha256"] != b_scaler_sha or signed_b["selector_sha256"] != minimal.SELECTOR_SHA:
        raise ValueError("MinMax scaler or coordinate source differs from trained export receipt")
    outputs, stop = official.read_coordinates()
    canonical = read_json(minimal.CANONICAL)["datasets"]["MELD"]
    receipt = {"canonical_sha256": CANONICAL_SHA, "raw_cache_sha256": minimal.RAW_SHA,
               "signed_selector_sha256": minimal.SELECTOR_SHA, "b_scaler_sha256": b_scaler_sha,
               "b_export_receipt_sha256": sha256(export_receipt), "source_sha256": sha256(__file__),
               "historical_1611_sha256": official.SOURCE_SHA256, "historical_pickle_payload_stop_offset": stop,
               "test_accessed": False, "roles": {},
               "distribution_distance": "Empirical quantile Wasserstein-1 approximation with 4096 fixed midpoint quantiles. "
                                        "Match canonical utterance keys and exclude unobserved rows. Compare pooled or "
                                        "column-stat distributions without assuming original column identities.",
               "std_ddof": 0, "column_and_global_feature_statistics_scope": "observed rows only; zeros also reported for all rows",
               "historical_missing_convention": "All-zero rows treated as unobserved in release, unavailable source provenance",
               "audio_head_validation": paired_heads(args, signed_b)}
    ridge_inputs = {name: {} for name in GROUPS[:2]}
    args.distribution.parent.mkdir(parents=True, exist_ok=True)
    with args.distribution.open("x", encoding="utf-8", newline="") as dist, (
            args.stage / "feature_utterance_norms.csv").open("x", encoding="utf-8", newline="") as norms:
        dist_writer, norm_writer = csv.writer(dist, lineterminator="\n"), csv.writer(norms, lineterminator="\n")
        dist_writer.writerow(["role", "arm", "layer", "column_index_zero_based", "source_compare_column_index_zero_based",
                              "source_column_name", "observed_rows", *STATS, "zero_fraction_observed"])
        norm_writer.writerow(["role", "dialogue_id", "utterance_id", "source_utterance_index",
                              *[f"{name}_{dim}_{field}" for dim, names in ((1611, GROUPS), (300, GROUPS[:2])) for name in names
                                for field in ("observed", "l2")]])
        for role, released in zip(ROLES, outputs, strict=True):
            rows, cache = read_cache(role)
            standard = standard_transform(cache, selector)
            scaled, lower, upper = minmax_transform(cache, args.b / "scaler.npz", coordinates)
            valid = cache["valid"]
            historical, historical_valid = original_in_canonical_order(role, released, cache, canonical)
            common = valid & historical_valid
            if role == "train":
                selected = cache["features"][valid][:, coordinates]
                if not np.array_equal(lower, selected.min(axis=0)) or not np.array_equal(upper, selected.max(axis=0)):
                    raise ValueError("MinMax endpoints differ from exact valid Canonical Train extrema")
                del selected
                envelope_std = np.min(standard[valid], axis=0), np.max(standard[valid], axis=0)
                receipt["constant_train_columns"] = int(np.count_nonzero(lower == upper))
            a300 = read300(role, rows, cache, PREVIOUS, BASE_SHARDS[role])
            b300 = read300(role, rows, cache, args.b, signed_b["roles"][role]["sha256"])
            all_values = [(standard, valid), (scaled, valid), (historical, historical_valid), a300, b300]
            sources = list(zip(coordinates.tolist(), cache["column_names"][coordinates].tolist(), strict=True))
            current = {"joint_observed_for_historical_distance": int(common.sum()), "per_arm": {},
                       "minmax_outside_0_1": outside(scaled[valid], 0, 1),
                       "standard_outside_transformed_train_envelope": outside(standard[valid], *envelope_std),
                       "valid_raw_utterance_all_zero_after_minmax": int(np.count_nonzero(~np.any(scaled[valid], axis=1))),
                       "no_clip": True}
            for i, (name, (values, mask)) in enumerate(zip(GROUPS, all_values[:3], strict=True)):
                per_column(dist_writer, role, name, "pre_bigru_1611", values, mask, sources if i < 2 else [("", "")] * 1611)
                metrics = global_statistics(values, mask)
                if i < 2:
                    metrics["distance_to_historical_valid_same_utterances"] = distances(values[common], historical[common])
                current["per_arm"][name] = {"coordinates_1611": metrics}
            for name, (values, mask) in zip(GROUPS[:2], all_values[3:], strict=True):
                per_column(dist_writer, role, name, "utter_300", values, mask, [("", "")] * 300)
                current["per_arm"][name]["utter_300"] = global_statistics(values, mask)
                ridge_inputs[name][role] = values[mask], cache["label"][mask]
            norms_by_utterance(norm_writer, role, rows, all_values)
            receipt["roles"][role] = current
    receipt["audio_only_ridge"] = {"protocol": "Train StandardScaler on 300D outputs then RidgeClassifier(alpha=1, solver=lsqr). "
                                               "Both arms use identical Canonical valid audio masks and labels.",
                                   "fit_utterances": len(ridge_inputs["A_standard"]["train"][1]),
                                   "validation": ridge(ridge_inputs)}
    receipt["distribution_csv_sha256"] = sha256(args.distribution)
    receipt["utterance_norms_csv_sha256"] = sha256(args.stage / "feature_utterance_norms.csv")
    write_json(args.stage / "FEATURE_EVALUATION_RECEIPT.json", receipt)
    print(sha256(args.stage / "FEATURE_EVALUATION_RECEIPT.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("standard-head", "compare"))
    parser.add_argument("--stage", type=Path, default=RUNTIME / "features")
    parser.add_argument("--b", type=Path, default=RUNTIME / "minmax")
    parser.add_argument("--distribution", type=Path, default=PUBLISHED / "MELD_SCALER_FEATURE_DISTRIBUTION.csv")
    args = parser.parse_args()
    args.stage.mkdir(parents=True, exist_ok=True)
    if args.mode == "standard-head":
        standard_head(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
