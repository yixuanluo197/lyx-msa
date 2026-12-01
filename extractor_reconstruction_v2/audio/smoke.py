"""Check acoustic methods and a Train-only selector on bounded Canonical subsets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest_bytes
import json
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from extractor_reconstruction.audio.pipeline import (  # shared, read-only openSMILE frontend
    CANONICAL, CANONICAL_HASH, PROFILES, commands_assets, measure_row, sha256, write_json, write_npz,
)


ROLES = ("train", "validation")
DATASETS = ("IEMOCAP", "MELD")
APPROVED_INPUT_INDEX_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
REFERENCE = {
    "IEMOCAP": ("IEMOCAP_features.pkl", "ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3"),
    "MELD": ("MELD_features_raw1.pkl", "d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0"),
}
LEGACY = {
    "selected": ("features/audio_embeddings_feature_selection_emotion.pkl",
                 "0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e"),
    "reference": ("features/audio_emotion.pkl",
                  "1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73"),
    "weights": ("models/audio_weights_emotion.hdf5",
                "2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da"),
}


def sample_groups(manifest, dataset, split, dialogues):
    rows = {key: [] for key in dialogues}
    fields = ("dialogue_id", "raw_dialogue_id", "utterance_id", "utterance_index",
              "source_utterance_index", "audio_path", "audio_sha256")
    if dataset == "MELD" and split == "train":
        fields += ("label",)
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["dataset"] == dataset and item["split"] == split and item["dialogue_id"] in rows:
                rows[item["dialogue_id"]].append({name: item.get(name) for name in fields})
    for dialogue, members in rows.items():
        if not members or [m["utterance_index"] for m in members] != list(range(len(members))):
            raise ValueError(f"Incomplete Canonical smoke dialogue {dialogue}")
    return rows


def verified_pickle(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected reference asset SHA-256 for {path.name}")
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def comparison(candidate, target):
    if not np.isfinite(candidate).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite acoustic comparison")
    x, y = candidate.astype(np.float64), target.astype(np.float64)
    delta = x - y
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return {
        "rows": len(candidate),
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_mean_nonzero_pairs": float(np.mean(np.sum(x[norms > 0] * y[norms > 0], axis=1)
                                                   / norms[norms > 0])) if norms.any() else None,
        "rows_all_coordinates_close_1e-5": int(np.all(np.isclose(x, y, atol=1e-5, rtol=1e-5), axis=1).sum()),
        "rows_exact": int(np.all(x == y, axis=1).sum()),
    }


def frontend(args, rows_by_role, cmerc_iemocap):
    profiles = {}
    for dataset in DATASETS:
        for role in ROLES:
            rows = [row for members in rows_by_role[dataset, role].values() for row in members]
            for profile, (_, width) in PROFILES.items():
                fs = np.zeros((len(rows), width), dtype=np.float32)
                valid = np.zeros(len(rows), dtype=bool)
                columns, reasons = None, []
                with tempfile.TemporaryDirectory(prefix="pcm-", dir=args.output) as scratch:
                    def run(row):
                        return measure_row(row, args.release, args.ffmpeg, profile, scratch)

                    with ThreadPoolExecutor(max_workers=args.workers) as pool:
                        for i, (fields, vector, _, reason) in enumerate(pool.map(run, rows)):
                            reasons.append(reason)
                            if reason:
                                continue
                            if columns is not None and columns != fields:
                                raise ValueError("openSMILE column order changed")
                            columns = fields
                            fs[i] = vector
                            valid[i] = True
                if columns is None:
                    raise ValueError("No working openSMILE inputs in smoke set")
                out = args.output / f"{dataset}_{role}_{profile}.npz"
                write_npz(out, features=fs, ordered_fields=np.asarray(columns), valid=valid,
                          missing_reason=np.asarray(reasons), dialogue_id=np.asarray([row["dialogue_id"] for row in rows]),
                          utterance_id=np.asarray([row["utterance_id"] for row in rows]))
                data = {"dialogues": len(rows_by_role[dataset, role]), "rows": len(rows), "valid": int(valid.sum()),
                        "width": width, "sha256": sha256(out),
                        "ordered_fields_sha256": digest_bytes("\n".join(columns).encode()).hexdigest()}
                if dataset == "IEMOCAP" and width == 1582:
                    selected = [row for row, keep in zip(rows, valid) if keep]
                    target = np.asarray([cmerc_iemocap[row["dialogue_id"]][row["source_utterance_index"]]
                                         for row in selected], dtype=np.float32)
                    data["diagnostic_same_index_vs_published_IS10"] = comparison(fs[valid], target)
                profiles[f"{dataset}/{role}/{profile}"] = data
    return profiles


def inspect_cached_coordinates(cache):
    x = np.stack(list(cache.values()))
    nonzero = np.any(x != 0, axis=-1)
    live = x[nonzero]
    low, high = live.min(axis=0), live.max(axis=0)
    at_zero = np.isclose(low, 0, rtol=0, atol=1e-12)
    at_one = np.isclose(high, 1, rtol=0, atol=1e-12)
    positions = np.linspace(0, x.shape[1] - 1, 200).astype(int)
    correlations = np.corrcoef(live[:, positions], rowvar=False)
    off_diagonal = np.abs(correlations[~np.eye(len(positions), dtype=bool)])
    return {
        "rows": len(x), "all_zero_rows": int((~nonzero).sum()),
        "columns_with_min_zero_and_max_one": int(np.sum(at_zero & at_one)),
        "columns_with_mean_close_to_zero_1e-6": int(np.sum(np.abs(live.mean(0)) <= 1e-6)),
        "correlation_probe_columns": len(positions),
        "off_diagonal_abs_correlation_median": float(np.median(off_diagonal)),
        "off_diagonal_abs_correlation_above_0.01_fraction": float(np.mean(off_diagonal > 0.01)),
    }


def minmax_selector_smoke(args, rows_by_role):
    import sklearn
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.svm import LinearSVC

    def load(role):
        rows = [row for members in rows_by_role["MELD", role].values() for row in members]
        with np.load(args.output / f"MELD_{role}_compare.npz", allow_pickle=False) as arrays:
            if arrays["utterance_id"].tolist() != [row["utterance_id"] for row in rows]:
                raise ValueError("MELD selector probe rows differ from ComParE input")
            return arrays["features"].astype(np.float64), arrays["valid"], rows

    train, valid, rows = load("train")
    labels = np.asarray([-1 if r["label"] is None else r["label"] for r in rows])
    fit_mask = valid & (labels >= 0)
    if len(np.unique(labels[fit_mask])) < 2:
        raise ValueError("MELD selector smoke needs at least two observed Train classes")
    scaler = MinMaxScaler(clip=False).fit(train[valid])
    svm = LinearSVC(C=0.01, penalty="l2", loss="squared_hinge", multi_class="ovr",
                    dual=False, random_state=67137).fit(
        scaler.transform(train[fit_mask]), labels[fit_mask]
    )
    score = np.linalg.norm(svm.coef_, axis=0)
    indices = np.sort(np.argsort(-score, kind="stable")[:1611])
    out = args.output / "MELD_minmax_l2_candidate_parameters.npz"
    write_npz(out, indices=indices, scale=scaler.scale_, offset=scaler.min_)
    result = {"kind": "train_minmax_l2_candidate_smoke_only", "fixed_c": 0.01,
              "training_valid_rows": int(valid.sum()), "training_labeled_rows": int(fit_mask.sum()),
              "fit_classes": len(svm.classes_), "validation_labels_used": False,
              "compatible_with_legacy_hdf5": False, "sklearn": sklearn.__version__,
              "parameter_sha256": sha256(out), "roles": {}}
    for role in ROLES:
        data, keep, members = load(role)
        projected = np.zeros((len(data), len(indices)), dtype=np.float32)
        projected[keep] = scaler.transform(data[keep])[:, indices]
        if not np.isfinite(projected).all():
            raise ValueError("Nonfinite candidate coordinate values")
        destination = args.output / f"MELD_{role}_minmax_l2_candidate.npz"
        write_npz(destination, new_coordinates=projected, valid=keep,
                  dialogue_id=np.asarray([row["dialogue_id"] for row in members]),
                  utterance_id=np.asarray([row["utterance_id"] for row in members]))
        valid_values = projected[keep]
        result["roles"][role] = {"rows": len(data), "width": len(indices), "sha256": sha256(destination),
                                 "valid_values_outside_0_to_1": int(np.sum((valid_values < -1e-6) | (valid_values > 1 + 1e-6)))}
    return result


def legacy_meld(args, rows_by_role, cmerc_meld):
    import h5py
    import keras
    import tensorflow as tf

    selected = verified_pickle(args.meld_assets / LEGACY["selected"][0], LEGACY["selected"][1])
    reference = verified_pickle(args.meld_assets / LEGACY["reference"][0], LEGACY["reference"][1])
    weight_path = args.meld_assets / LEGACY["weights"][0]
    if sha256(weight_path) != LEGACY["weights"][1]:
        raise ValueError("MELD legacy weight SHA-256 changed")
    with h5py.File(weight_path, "r") as handle:
        original_keras = str(handle.attrs["keras_version"])
    base = keras.models.load_model(weight_path, compile=False)
    base.trainable = False
    layer = base.get_layer("utter")
    encoder = keras.Model(base.input, layer.output)
    layers = layer.forward_layer, layer.backward_layer
    if (tuple(base.input.shape)[1:] != (33, 1611)
            or any(x.units != 150 or x.reset_after or x.recurrent_activation.__name__ != "hard_sigmoid" for x in layers)):
        raise ValueError("Legacy Keras file does not contain the expected masked 2x150 GRU")

    result = {}
    for role_id, role in enumerate(ROLES):
        groups = rows_by_role["MELD", role]
        rows = [sorted(group, key=lambda v: v["utterance_id"]) for group in groups.values()]
        x = np.zeros((len(rows), 33, 1611), dtype=np.float32)
        target, cmerc_rows = [], []
        present = np.zeros((len(rows), 33), dtype=bool)
        for i, group in enumerate(rows):
            for j, item in enumerate(group):
                raw, utt = item["raw_dialogue_id"], item["utterance_id"]
                x[i, j] = selected[role_id][f"{raw}_{utt}"]
                present[i, j] = True
                target.append(reference[role_id][str(raw)][j])
                cmerc_rows.append(cmerc_meld[item["dialogue_id"]][item["source_utterance_index"]])
        official = np.asarray(target, dtype=np.float32)
        if not np.array_equal(official, np.asarray(cmerc_rows, dtype=np.float32)):
            raise ValueError("MELD official baseline and CMERC published audio disagree on sample")

        mask = tf.constant(np.any(x != 0, axis=-1))
        for wrapped in layers:
            wrapped.zero_output_for_mask = True
        modern = encoder(x, training=False).numpy()[present]
        for wrapped in layers:
            wrapped.zero_output_for_mask = False
        forward, backward = (wrapped(x, training=False, mask=mask) for wrapped in layers)
        legacy = tf.concat([forward, tf.reverse(backward, axis=[1])], axis=-1).numpy()[present]

        out = args.output / f"MELD_{role}_legacy_cache_probe.npz"
        write_npz(out, features=legacy, target=official, present=np.any(x != 0, axis=-1)[present],
                  dialogue_id=np.asarray([row["dialogue_id"] for group in rows for row in group]),
                  utterance_id=np.asarray([row["utterance_id"] for group in rows for row in group]))
        result[role] = {"dialogues": len(rows), "rows": len(official),
                        "all_zero_legacy_input_rows": int(np.sum(~np.any(x != 0, axis=-1)[present])),
                        "CMERC_matches_MELD_reference_exact": True,
                        "modern_mask": comparison(modern, official), "legacy_mask": comparison(legacy, official),
                        "sha256": sha256(out)}
    return {"keras_model_file_version": original_keras, "runtime_tensorflow": tf.__version__,
            "runtime_keras": keras.__version__, "roles": result,
            "selected_cache_distribution_only_not_fit": {
                role: inspect_cached_coordinates(selected[i]) for i, role in enumerate(ROLES)
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "release", "engine-receipt", "ffmpeg", "meld-assets", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    approved_output_root = ROOT / "features_reconstructed_v2/audio"
    if not args.output.resolve().is_relative_to(approved_output_root):
        parser.error("output must be under the isolated features_reconstructed_v2/audio directory")
    if sha256(CANONICAL) != CANONICAL_HASH or sha256(args.manifest) != APPROVED_INPUT_INDEX_SHA256:
        parser.error("expected the pinned Canonical Train/Validation file, with Test excluded")
    prefix = json.loads(CANONICAL.read_bytes())["datasets"]
    groups, cache_probe = {}, {}
    for dataset in DATASETS:
        for role in ROLES:
            confirmed = prefix[dataset]["splits"][role]["dialogue_ids"]
            count = 2 if dataset == "MELD" else 1
            groups[dataset, role] = sample_groups(args.manifest, dataset, role, confirmed[:count])
            if dataset == "MELD":
                # Predesignated, independently known quiet/missing-media stress row in each split.
                exception = 125 if role == "train" else 1149
                if exception not in confirmed:
                    raise ValueError("Legacy mask-stress dialogue is outside the correct Canonical split")
                cache_probe[dataset, role] = sample_groups(args.manifest, dataset, role, [confirmed[0], exception])
    engine = commands_assets(args.release.resolve(), args.ffmpeg.resolve())
    if engine["files"] != json.loads(args.engine_receipt.read_bytes())["files"]:
        raise ValueError("openSMILE and FFmpeg are not byte-identical to the verified reference tools")
    selected = {ds: verified_pickle(ROOT / "data" / name, digest)[4] for ds, (name, digest) in REFERENCE.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"kind": "v2_audio_method_smoke", "source_sha256": sha256(Path(__file__)),
              "canonical_split_sha256": CANONICAL_HASH,
              "canonical_input_sha256": sha256(args.manifest),
              "reference_audio_pkl_sha256": {ds: values[1] for ds, values in REFERENCE.items()},
              "legacy_meld_asset_sha256": {key: values[1] for key, values in LEGACY.items()},
              "engine_receipt_sha256": sha256(args.engine_receipt),
              "frontend": frontend(args, groups, selected["IEMOCAP"]),
              "new_meld_candidate": minmax_selector_smoke(args, groups),
              "legacy_meld": legacy_meld(args, cache_probe, selected["MELD"])}
    write_json(args.output / "smoke_evidence.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
