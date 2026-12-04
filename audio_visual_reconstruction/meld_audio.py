"""Audit MELD coordinates and compare matched encoders on Canonical Train/Validation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from extractor_reconstruction.audio import pipeline


REPO = Path(__file__).resolve().parent.parent
RUNTIME = REPO / "features_reconstructed_v2/av_rebuild_20261204/meld_audio"
RAW = REPO / "features_reconstructed/assets/audio/meld_fit"
FROZEN = REPO / "features_reconstructed_v2/formal/audio/runs_20261201"
LEGACY = Path("/data2/yb/OpenDataLab___MELD/raw/MELD/MELD.Features.Models")
ROLES = ("train", "validation")
RAW_SHA = {
    "train": "198c3c3deef3350d0daa23ec0b536de087b2d498849a6d3528e379a84ee1ae0d",
    "validation": "cea0761357d0cad5c34bfe2d2930b4befcff4df29738bfcb5505675cd9b66163",
}
CASES = {
    "standard_l2": ("standard", "23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9",
                    "1d24ac319a6e4408dc1e9bc030ec51028a02ece442fd6c99e513bfb5b4e11311"),
    "minmax_l2": ("minmax", "a8922350eb5af560a979d37a13c3d9494983632a95dc96e989171eaac169a552",
                  "3f7f562872d98b74c03860e1ff791dd6f8c7bd04d28765b208332cf6acaf897f"),
}
HISTORICAL_FILES = {
    "selected": (LEGACY / "features/audio_embeddings_feature_selection_emotion.pkl",
                 "0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e"),
    "embeddings": (LEGACY / "features/audio_emotion.pkl",
                   "1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73"),
    "hdf5": (LEGACY / "models/audio_weights_emotion.hdf5",
             "2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da"),
    "cmerc": (REPO / "data/MELD_features_raw1.pkl",
              "d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0"),
}
FIELDS_SHA = "a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb"
CLASSES = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")


def verify(path, expected):
    actual = pipeline.sha256(path)
    if actual != expected:
        raise ValueError(f"Hash mismatch for {path}: {actual}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as payload:
        return dict(payload)


def load_inputs():
    verify(pipeline.CANONICAL, pipeline.CANONICAL_HASH)
    roles = json.loads(pipeline.CANONICAL.read_text())["datasets"]["MELD"]["splits"]
    data = {}
    for role in ROLES:
        path = RAW / f"{role}_6373_aligned.npz"
        verify(path, RAW_SHA[role])
        cache, meta = pipeline.load_cache(path, role)
        keys = list(zip(cache["dialogue_id"], cache["utterance_id"], strict=True))
        if (list(dict.fromkeys(cache["dialogue_id"])) != roles[role]["dialogue_ids"]
                or len(set(keys)) != len(keys) or meta["feature_fields_sha256"] != FIELDS_SHA
                or cache["features"].shape != (roles[role]["utterance_count"], 6373)
                or not np.isfinite(cache["features"]).all()
                or not np.isin(cache["label"], np.arange(len(CLASSES))).all()):
            raise ValueError(f"Invalid Canonical ComParE cache: {role}")
        data[role] = cache
    return data, roles


def trusted_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def legacy_coordinates(data, roles):
    for path, expected in HISTORICAL_FILES.values():
        verify(path, expected)
    coordinates = trusted_pickle(HISTORICAL_FILES["selected"][0])
    embeddings = trusted_pickle(HISTORICAL_FILES["embeddings"][0])
    cmerc_payload = trusted_pickle(HISTORICAL_FILES["cmerc"][0])
    ids, cmerc = cmerc_payload[0], cmerc_payload[4]
    out = {}
    for i, role in enumerate(ROLES):
        rows = data[role]
        offset = roles[role]["feature_id_offset"]
        subject_keys = zip(rows["dialogue_id"], rows["utterance_id"], strict=True)
        src, ref, direct = [], [], []
        for did, uid in subject_keys:
            raw_id = int(did) - offset
            source_order = ids[int(did)]
            # The original utterance IDs can have gaps (for example 0–5, 8).
            position = source_order.index(int(uid))
            if source_order != sorted(source_order):
                raise ValueError(f"CMERC did not preserve MELD release order for {did}")
            src.append(coordinates[i][f"{raw_id}_{uid}"])
            ref.append(embeddings[i][str(raw_id)][position])
            direct.append(cmerc[int(did)][position])
        src = np.asarray(src, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float32)
        if src.shape != (len(ref), 1611) or not np.array_equal(ref, np.asarray(direct, dtype=np.float32)):
            raise ValueError(f"Legacy rows disagree with CMERC: {role}")
        if not (np.isfinite(src).all() and np.isfinite(ref).all()):
            raise ValueError(f"Invalid legacy values: {role}")
        out[role] = (src, ref)
    return out


def coordinate_probe(train_x, validation_x, train_y, validation_y):
    """Recover only per-column affine maps fitted on Train and test those unchanged on Validation."""
    x_mu = train_x.mean(axis=0, dtype=np.float64)
    y_mu = train_y.mean(axis=0, dtype=np.float64)
    x = (train_x - x_mu).astype(np.float32)
    y = (train_y - y_mu).astype(np.float32)
    x_scale = np.linalg.norm(x, axis=0)
    y_scale = np.linalg.norm(y, axis=0)
    x /= np.where(x_scale > 0, x_scale, 1)
    y /= np.where(y_scale > 0, y_scale, 1)
    corr = x.T @ y
    abs_corr = np.abs(corr)
    indices = abs_corr.argmax(axis=0)
    chosen = corr[indices, np.arange(corr.shape[1])]
    slopes = chosen * y_scale / np.where(x_scale[indices] > 0, x_scale[indices], 1)
    recon = (validation_x[:, indices] - x_mu[indices]) * slopes + y_mu
    known = y_scale > 0
    return {
        "nonconstant_release_columns": int(known.sum()),
        "unique_source_columns": int(np.unique(indices[known]).size),
        "best_train_abs_pearson_quantiles": np.quantile(np.abs(chosen[known]), [0, .25, .5, .75, .95, .99, 1]).tolist(),
        "train_columns_abs_pearson_ge_0.999": int(np.sum(np.abs(chosen[known]) >= .999)),
        "validation_columns_allclose_1e-5": int(np.all(np.isclose(recon, validation_y, atol=1e-5, rtol=1e-5), axis=0).sum()),
        "validation_active_coordinate_comparison": compare(recon[:, known], validation_y[:, known]),
    }


def compare(ours, official):
    ours = np.asarray(ours, dtype=np.float64)
    official = np.asarray(official, dtype=np.float64)
    delta = ours - official
    norm = np.linalg.norm(ours, axis=1) * np.linalg.norm(official, axis=1)
    valid_cos = norm > 0
    centered_a, centered_b = ours - ours.mean(axis=0), official - official.mean(axis=0)
    col_norm = np.linalg.norm(centered_a, axis=0) * np.linalg.norm(centered_b, axis=0)
    active_columns = col_norm > 0
    pearson = np.sum(centered_a[:, active_columns] * centered_b[:, active_columns], axis=0) / col_norm[active_columns]
    return {
        "rows": len(ours), "mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt(np.square(delta).mean())),
        "max_abs": float(np.abs(delta).max()),
        "max_abs_our_nonzero_pair": float(np.abs(delta[valid_cos]).max()) if valid_cos.any() else None,
        "mean_cosine": float(np.mean(np.sum(ours[valid_cos] * official[valid_cos], axis=1) / norm[valid_cos])) if valid_cos.any() else None,
        "cosine_rows": int(valid_cos.sum()),
        "median_same_position_pearson": float(np.median(pearson)) if pearson.size else None,
        "pearson_columns": int(pearson.size),
        "rows_allclose_1e-5": int(np.all(np.isclose(ours, official, atol=1e-5, rtol=1e-5), axis=1).sum()),
    }


def classification(y, logits):
    if logits.ndim > 1:
        logits = logits.argmax(axis=-1)
    return {"rows": len(y), "accuracy": float(accuracy_score(y, logits)),
            "weighted_f1": float(f1_score(y, logits, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(y, logits, average="macro", zero_division=0)),
            "per_emotion_f1": dict(zip(CLASSES, f1_score(y, logits, labels=np.arange(7), average=None, zero_division=0).tolist(), strict=True))}


def stats(x):
    return {"shape": list(x.shape), "std": float(x.std()), "mean": float(x.mean()),
            "min": float(x.min()), "max": float(x.max()), "zero_rows": int(np.count_nonzero(~np.any(x, axis=1))),
            "constant_columns": int(np.count_nonzero(np.ptp(x, axis=0) == 0)),
            "mean_l2_norm": float(np.mean(np.linalg.norm(x, axis=1)))}


def fresh_pca(data, output):
    raw_train = data["train"]["features"][data["train"]["valid"]]
    scaler = StandardScaler().fit(raw_train)
    scaled = scaler.transform(raw_train)
    pca = PCA(n_components=1611, svd_solver="randomized", n_oversamples=24,
              iterated_power=3, random_state=pipeline.SEED).fit(scaled)
    selector = {"train_mean": scaler.mean_.astype(np.float32), "train_scale": scaler.scale_.astype(np.float32),
                "pca_mean": pca.mean_.astype(np.float32), "components": pca.components_.astype(np.float32)}
    path = output / "pca_selector.npz"
    pipeline.write_npz(path, **selector)
    diagnostic = {"fit_role": "train", "fit_rows": len(raw_train), "whiten": False,
                  "explained_variance_fraction": float(pca.explained_variance_ratio_.sum()),
                  "pca_svd_solver": "randomized", "random_state": pipeline.SEED,
                  "iterated_power": 3, "n_oversamples": 24, "sha256": pipeline.sha256(path)}
    return selector, diagnostic


def personal_coordinates(cache, selector, kind):
    keep = cache["valid"]
    if kind == "pca":
        x = (cache["features"][keep] - selector["train_mean"]) / selector["train_scale"]
        valid = (x - selector["pca_mean"]) @ selector["components"].T
    elif kind == "standard":
        valid = (cache["features"][keep][:, selector["coordinates"]] - selector["train_mean"]) / selector["train_scale"]
    elif kind == "minmax":
        valid = cache["features"][keep][:, selector["coordinates"]].astype(np.float64)
        valid = valid * selector["select_multiplier"] + selector["select_offset"]
    else:
        raise ValueError(f"Unknown selector: {kind}")
    out = np.zeros((len(cache["valid"]), 1611), dtype=np.float32)
    out[keep] = valid
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite {kind} output")
    return out


def as_sequences(cache, coordinates, *, valid=None, pad=None, official_order=False):
    valid = cache["valid"] if valid is None else valid
    groups = np.split(np.arange(len(coordinates)), np.flatnonzero(cache["dialogue_id"][1:] != cache["dialogue_id"][:-1]) + 1)
    # The historical GRU uses sorted raw utterance IDs. LYX follows the Canonical timeline.
    if official_order:
        groups = [index[np.argsort(cache["utterance_id"][index])] for index in groups]
    steps = max(map(len, groups)) if pad is None else pad
    x = np.zeros((len(groups), steps, 1611), dtype=np.float32)
    masks = np.zeros((len(groups), steps), dtype=bool)
    y = np.zeros((len(groups), steps), dtype=np.int64)
    for i, index in enumerate(groups):
        if len(index) > steps:
            raise ValueError("Unexpected MELD sequence length")
        x[i, :len(index)] = coordinates[index]
        masks[i, :len(index)] = valid[index]
        if "label" in cache:
            y[i, :len(index)] = cache["label"][index]
    return x, masks, y, groups


def flatten(predictions, groups):
    values = np.empty((sum(map(len, groups)), *predictions.shape[2:]), dtype=predictions.dtype)
    for i, index in enumerate(groups):
        values[index] = predictions[i, :len(index)]
    return values


def replay_historical(tf, data, historical):
    model = tf.keras.models.load_model(HISTORICAL_FILES["hdf5"][0], compile=False)
    encoder = model.get_layer("utter")
    directions = encoder.forward_layer, encoder.backward_layer
    if (tuple(model.input.shape)[1:] != (33, 1611)
            or any(layer.units != 150 or layer.reset_after for layer in directions)):
        raise ValueError("Unexpected published GRU architecture")
    for layer in directions:
        layer.zero_output_for_mask = False
    outputs, results = {}, {}
    for role in ROLES:
        original, reference = historical[role]
        original_mask = np.any(original != 0, axis=1)
        x, mask, _, groups = as_sequences(data[role], original, valid=original_mask, pad=33, official_order=True)
        batches = []
        for start in range(0, len(x), 16):
            bx, bm = x[start:start + 16], tf.constant(mask[start:start + 16])
            forward, backward = [layer(bx, mask=bm, training=False) for layer in directions]
            batches.append(tf.concat([forward, tf.reverse(backward, axis=[1])], axis=-1).numpy())
        outputs[role] = flatten(np.concatenate(batches), groups)
        results[role] = {"official_coordinate_stats": stats(original), "GRU_vs_official_300": compare(outputs[role], reference)}
        if results[role]["GRU_vs_official_300"]["rows_allclose_1e-5"] != len(reference):
            raise ValueError(f"Legacy coordinate-to-HDF5 parity broke: {role}")
    return outputs, results


def attach_weights(model, encoder, weights):
    encoder.set_weights([weights[f"w_{i}"] for i in range(len(encoder.get_weights()))])
    model.get_layer("emotion").set_weights([weights["emotion_head_kernel"], weights["emotion_head_bias"]])


def train_pca(tf, data, coordinates, output, epochs):
    initial = time.monotonic()
    tf.keras.utils.set_random_seed(pipeline.SEED)
    tf.config.experimental.enable_op_determinism()
    x, mask, labels, _ = as_sequences(data["train"], coordinates["train"])
    dev, dev_mask, dev_labels, _ = as_sequences(data["validation"], coordinates["validation"])
    model, encoder = pipeline.make_gru(tf)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    rng = np.random.default_rng(pipeline.SEED)
    best, weights, history = -np.inf, None, []
    for epoch in range(1, epochs + 1):
        loss = []
        order = rng.permutation(len(x))
        for index in np.array_split(order, int(np.ceil(len(order) / 16))):
            loss.append(model.train_on_batch([x[index], mask[index]], labels[index], sample_weight=mask[index].astype(np.float32)))
        logits = np.concatenate([model([dev[start:start + 16], dev_mask[start:start + 16]], training=False).numpy()
                                 for start in range(0, len(dev), 16)])
        metrics = classification(dev_labels[dev_mask], logits[dev_mask])
        row = {"epoch": epoch, "train_batch_loss": float(np.mean(loss)), "seconds": time.monotonic() - initial, **metrics}
        if not np.isfinite(row["train_batch_loss"]):
            raise ValueError("Non-finite PCA BiGRU training loss")
        print(json.dumps(row), flush=True)
        history.append(row)
        if metrics["weighted_f1"] > best:
            best = metrics["weighted_f1"]
            weights = {f"w_{i}": weight for i, weight in enumerate(encoder.get_weights())}
            weights["emotion_head_kernel"], weights["emotion_head_bias"] = model.get_layer("emotion").get_weights()
    path = output / "pca_encoder.npz"
    pipeline.write_npz(path, **weights)
    training = {"epochs": epochs, "seed": pipeline.SEED, "criterion": "maximum Validation W-F1, earliest round on tie",
                "optimizer": "Adam learning rate 0.001", "batch_dialogues": 16,
                "tensorflow": tf.__version__, "train_valid_rows": int(mask.sum()),
                "validation_valid_rows": int(dev_mask.sum()), "selected_epoch": max(history, key=lambda row: row["weighted_f1"])["epoch"],
                "history": history, "best_weight_sha256": pipeline.sha256(path), "legacy_hdf5_used": False}
    return weights, training


def evaluate_candidate(tf, data, coordinates, weights):
    model, encoder = pipeline.make_gru(tf)
    attach_weights(model, encoder, weights)
    outputs, metrics = {}, {}
    for role in ROLES:
        cache = data[role]
        x, mask, _, groups = as_sequences(cache, coordinates[role])
        hiddens, logits = [], []
        for start in range(0, len(x), 16):
            batch = [x[start:start + 16], mask[start:start + 16]]
            hiddens.append(encoder(batch, training=False).numpy())
            logits.append(model(batch, training=False).numpy())
        out = flatten(np.concatenate(hiddens), groups).astype(np.float32)
        keep = cache["valid"]
        metrics[role] = {"head": classification(cache["label"][keep], flatten(np.concatenate(logits), groups)[keep]),
                         "invalid_context_before_zeroing": stats(out[~keep]), "coordinates": stats(coordinates[role][keep])}
        out[~keep] = 0.0
        outputs[role] = out
    return outputs, metrics


def save_roles(output, name, data, values):
    artifacts = {}
    for role in ROLES:
        cache = data[role]
        path = output / f"{name}_{role}.npz"
        pipeline.write_npz(path, features=values[role], **{key: cache[key] for key in (
            "dialogue_id", "utterance_id", "utterance_index", "source_sha256", "valid", "missing_reason")})
        artifacts[role] = {"path": str(path), "sha256": pipeline.sha256(path), "width": 300}
    return artifacts


def run(output, epochs):
    output.mkdir(parents=True, exist_ok=False)
    data, roles = load_inputs()
    historical = legacy_coordinates(data, roles)
    masks = {role: data[role]["valid"] & np.any(historical[role][0] != 0, axis=1) for role in ROLES}
    raw = {role: data[role]["features"][masks[role]] for role in ROLES}
    target = {role: historical[role][0][masks[role]] for role in ROLES}
    receipt = {"selection_roles": list(ROLES), "test_read_for_selection": False, "canonical_sha256": pipeline.CANONICAL_HASH,
               "code_sha256": pipeline.sha256(__file__), "raw_cache_sha256": RAW_SHA, "fields_sha256": FIELDS_SHA,
               "historical_files_sha256": {name: sha for name, (_, sha) in HISTORICAL_FILES.items()},
               "counts": {role: {"common": int(masks[role].sum()),
                                 "raw_missing_reasons": Counter(data[role]["missing_reason"][~data[role]["valid"]].tolist()),
                                 "official_missing_selected_coordinate_rows": int(np.count_nonzero(~np.any(historical[role][0], axis=1)))} for role in ROLES},
               "coordinate_recovery": {"permutation_and_affine_scaling": coordinate_probe(raw["train"], raw["validation"], target["train"], target["validation"])}}
    print(json.dumps(receipt["coordinate_recovery"]), flush=True)
    pca, receipt["pca_selector"] = fresh_pca(data, output)
    pca_coords = {role: personal_coordinates(data[role], pca, "pca") for role in ROLES}
    receipt["coordinate_recovery"]["standardized_pca_affine_alignment"] = coordinate_probe(
        pca_coords["train"][masks["train"]], pca_coords["validation"][masks["validation"]], target["train"], target["validation"])
    print(json.dumps(receipt["coordinate_recovery"]["standardized_pca_affine_alignment"]), flush=True)
    pipeline.write_json(output / "coordinate_probe.json", receipt)
    del raw, target, pca

    import tensorflow as tf

    reference, receipt["original_hdf5_replay"] = replay_historical(tf, data, historical)
    values = {"official_300": reference}
    receipt["encoders"] = {}
    for name, (kind, selector_sha, weight_sha) in CASES.items():
        selector_path = FROZEN / f"{kind}_selector/selector_1611.npz"
        weight_path = FROZEN / f"{kind}/encoder.npz"
        verify(selector_path, selector_sha)
        verify(weight_path, weight_sha)
        selector = load_npz(selector_path)
        coordinates = {role: personal_coordinates(data[role], selector, kind) for role in ROLES}
        values[name], receipt["encoders"][name] = evaluate_candidate(tf, data, coordinates, load_npz(weight_path))
        receipt["encoders"][name]["selector_sha256"] = selector_sha
        receipt["encoders"][name]["weight_sha256"] = weight_sha

    weights, receipt["pca_training"] = train_pca(tf, data, pca_coords, output, epochs)
    values["pca"], receipt["encoders"]["pca"] = evaluate_candidate(tf, data, pca_coords, weights)
    receipt["encoders"]["pca"]["train_val_shards"] = save_roles(output, "pca", data, values["pca"])
    receipt["fixed_audio_probe"] = {}
    for name, by_role in values.items():
        scaled = StandardScaler().fit(by_role["train"][masks["train"]])
        model = RidgeClassifier(alpha=1.0).fit(scaled.transform(by_role["train"][masks["train"]]), data["train"]["label"][masks["train"]])
        scored = classification(data["validation"]["label"][masks["validation"]], model.predict(scaled.transform(by_role["validation"][masks["validation"]])))
        receipt["fixed_audio_probe"][name] = {"validation_metrics": scored,
                                             "features": {role: stats(by_role[role]) for role in ROLES},
                                             "embedding_vs_official": compare(by_role["validation"][masks["validation"]],
                                                                              historical["validation"][1][masks["validation"]])}
    pipeline.write_json(output / "RESULTS.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNTIME)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    run(args.output, args.epochs)
