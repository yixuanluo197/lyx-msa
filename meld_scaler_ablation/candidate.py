"""Fit and run the one-factor MELD MinMax candidate without accessing Test."""

import argparse
import os
import socket
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from meld_audio_official_recovery import minimal as base


BASE_REVISION = "0652b761c6bbd8af2f5ba78284c8f126e0668f11"
CLASSES = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")


def role_specs(parser):
    parser.add_argument("--selector", type=Path, default=base.SELECTOR)
    parser.add_argument("--canonical", type=Path, default=base.CANONICAL)


def npz_new(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.with_suffix(".json").exists():
        raise FileExistsError(path.with_suffix(".json"))
    with path.open("xb") as handle:
        np.savez(handle, **values)


def selected_values(raw, valid, scaler):
    coordinates, low, scale = scaler
    if len(raw) != len(valid) or valid.dtype != np.bool_:
        raise ValueError("Audio validity must be a canonical Boolean row mask")
    vectors = (raw[valid][:, coordinates] - low) / scale
    if not np.isfinite(vectors).all():
        raise ValueError("MinMax produced nonfinite valid coordinates")
    if np.count_nonzero(~np.any(vectors, axis=-1)):
        raise ValueError("MinMax produced all-zero observed utterances. Masking(0) would alter their meaning.")
    return vectors


def sequences(rows, scaler, with_labels=False):
    selected_values(rows["features"], rows["valid"], scaler)
    result = base.sequences(rows["features"], rows["valid"], rows["dialogue_id"], rows["utterance_id"],
                            scaler, rows["label"] if with_labels else None)
    if int(result[1].sum()) != int(rows["valid"].sum()):
        raise ValueError("The frozen zero mask changes a source audio validity bit")
    return result


def certify(cache, scaler):
    x, mask, _, groups = sequences(cache, scaler)
    vectors = selected_values(cache["features"], cache["valid"], scaler)
    excursions = np.maximum(np.maximum(-vectors, vectors - 1), 0.)
    return {"rows": len(cache["valid"]), "valid": len(vectors), "distinct_dialogues": len(groups),
            "steps": x.shape[1], "masked_steps": int(mask.size - mask.sum()),
            "all_zero_valid_rows": 0, "nonzero_masked_input_values": int(np.count_nonzero(x[~mask])),
            "values_below_0": int(np.count_nonzero(vectors < 0)),
            "values_above_1": int(np.count_nonzero(vectors > 1)),
            "out_of_range_value_fraction": float(np.mean(excursions > 0)),
            "out_of_range_row_fraction": float(np.mean(np.any(excursions > 0, axis=-1))),
            "maximum_below_0": float(max(0., -vectors.min())),
            "maximum_above_1": float(max(0., vectors.max() - 1.)),
            "min_scaled": float(vectors.min()), "max_scaled": float(vectors.max())}


def fit_scaler(args):
    coordinates, _, _ = base.load_selector(args.selector)
    train = base.load_raw(args.train, "train", args.canonical)
    observed = train["features"][train["valid"]][:, coordinates]
    train_min = observed.min(axis=0)
    train_max = observed.max(axis=0)
    span = train_max - train_min
    constant = span == 0
    scale = np.where(constant, np.float32(1), span)
    npz_new(args.output, {"coordinates": coordinates, "train_min": train_min, "train_max": train_max, "scale": scale})
    scaler = (coordinates, train_min, scale)
    valid = base.load_raw(args.validation, "validation", args.canonical)
    write_json(args.output.with_suffix(".json"), {
        "kind": "train_only_minmax_same_signed_l2_columns", "base_git_revision": BASE_REVISION,
        "canonical_sha256": base.CANONICAL_SHA, "feature_fields_sha256": base.FIELDS_SHA,
        "source_selector_sha256": base.SELECTOR_SHA, "source_selector_receipt_sha256": base.SELECTOR_RECEIPT_SHA,
        "scaler_sha256": sha256(args.output), "fit_role": "train", "fit_rows": len(observed),
        "fit_source_sha256": base.RAW_SHA["train"], "diagnostics_source_sha256": {"validation": base.RAW_SHA["validation"]},
        "coordinate_count": len(coordinates), "compute_dtype": "float32", "preserved_coordinate_order": True,
        "clip": False, "constant_denominator": 1.0, "constant_positions": np.flatnonzero(constant).tolist(),
        "constant_original_columns": coordinates[constant].tolist(), "test_accessed": False,
        "diagnostics": {"train": certify(train, scaler), "validation": certify(valid, scaler)},
    })


def load_scaler(path, selector):
    original, _, _ = base.load_selector(selector)
    receipt = read_json(path.with_suffix(".json"))
    expected = {"scaler_sha256": sha256(path), "source_selector_sha256": base.SELECTOR_SHA,
                "canonical_sha256": base.CANONICAL_SHA, "fit_role": "train", "fit_rows": 9988,
                "fit_source_sha256": base.RAW_SHA["train"], "feature_fields_sha256": base.FIELDS_SHA,
                "clip": False, "test_accessed": False}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("MinMax provenance does not bind the signed Canonical Train fit")
    with np.load(path, allow_pickle=False) as values:
        coord, low, high, scale = (values[k] for k in ("coordinates", "train_min", "train_max", "scale"))
    if (not np.array_equal(coord, original) or coord.dtype != original.dtype
            or any(v.shape != (1611,) or v.dtype != np.float32 or not np.isfinite(v).all() for v in (low, high, scale))
            or np.any(high < low) or not np.array_equal(scale, np.where(high == low, np.float32(1), high - low))):
        raise ValueError("MinMax array layout or selected coordinate order is invalid")
    return coord, low, scale


def scores(labels, predictions):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(7), zero_division=0)
    return {"scored": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
            "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(labels, predictions, average="macro", labels=np.arange(7), zero_division=0)),
            "per_emotion": {name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                            for name, p, r, f, n in zip(CLASSES, precision, recall, f1, support, strict=True)}}


def fit_encoder(args):
    import tensorflow as tf

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) != 1:
        raise ValueError("The frozen training environment requires one visible GPU")
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.keras.utils.set_random_seed(base.SEED)
    tf.config.experimental.enable_op_determinism()
    scaler = load_scaler(args.scaler, args.selector)
    prepared = {role: sequences(base.load_raw(getattr(args, role), role, args.canonical), scaler, with_labels=True)[:3]
                for role in base.RAW_SHA}
    x, valid, y = prepared["train"]
    dev_x, dev_valid, dev_y = prepared["validation"]
    model, _ = base.model_factory(tf)
    optimizer = tf.keras.optimizers.Adam(learning_rate=.001, beta_1=.9, beta_2=.999, epsilon=1e-7,
                                         amsgrad=False)

    @tf.function(input_signature=[tf.TensorSpec([None, base.STEPS, 1611], tf.float32),
                                  tf.TensorSpec([None, base.STEPS], tf.int64),
                                  tf.TensorSpec([None, base.STEPS], tf.bool)])
    def fit_batch(features, labels, weights):
        with tf.GradientTape() as tape:
            probability = model(features, training=True)
            losses = tf.keras.losses.categorical_crossentropy(tf.one_hot(labels, 7), probability)
            keep = tf.cast(weights, losses.dtype)
            loss = tf.math.divide_no_nan(tf.reduce_sum(losses * keep), tf.reduce_sum(keep))
        gradients = tape.gradient(loss, model.trainable_variables)
        tf.debugging.assert_all_finite(loss, "NaN or infinity in the temporal crossentropy")
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    @tf.function(input_signature=[tf.TensorSpec([None, base.STEPS, 1611], tf.float32)])
    def validation_predictions(features):
        return tf.argmax(model(features, training=False), axis=-1)

    @tf.function(input_signature=[tf.TensorSpec([None, base.STEPS, 1611], tf.float32),
                                  tf.TensorSpec([None, base.STEPS], tf.int64),
                                  tf.TensorSpec([None, base.STEPS], tf.bool)])
    def validation_loss(features, labels, weights):
        probability = model(features, training=False)
        losses = tf.keras.losses.categorical_crossentropy(tf.one_hot(labels, 7), probability)
        return tf.reduce_sum(losses * tf.cast(weights, losses.dtype))

    history = []
    best, chosen = -1., None
    rng = np.random.default_rng(base.SEED)
    started = monotonic()
    for epoch in range(1, base.EPOCHS + 1):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(order), base.BATCH):
            idx = order[start:start + base.BATCH]
            losses.append(float(fit_batch(x[idx], y[idx], valid[idx]).numpy()))
        predicted = np.concatenate([validation_predictions(dev_x[i:i + base.BATCH]).numpy()
                                    for i in range(0, len(dev_x), base.BATCH)])[dev_valid]
        metrics = scores(dev_y[dev_valid], predicted)
        dev_loss = sum(float(validation_loss(dev_x[i:i + base.BATCH], dev_y[i:i + base.BATCH],
                                             dev_valid[i:i + base.BATCH]).numpy())
                       for i in range(0, len(dev_x), base.BATCH)) / int(dev_valid.sum())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": dev_loss,
               "validation_weighted_f1": metrics["weighted_f1"], "validation_accuracy": metrics["accuracy"],
               "validation_macro_f1": metrics["macro_f1"], "elapsed_seconds": monotonic() - started}
        if not np.isfinite(list(row.values())).all():
            raise ValueError("A train or validation metric is nonfinite")
        history.append(row)
        print(row, flush=True)
        if metrics["weighted_f1"] > best:
            best, chosen = metrics["weighted_f1"], row
            checkpoint = base.parameter_arrays(model)
            best_metrics = metrics
    npz_new(output, checkpoint)
    write_json(output.with_suffix(".json"), {
        "kind": "minmax_b_same_l2_fresh_bi_gru", "base_git_revision": BASE_REVISION,
        "canonical_sha256": base.CANONICAL_SHA, "raw_cache_sha256": base.RAW_SHA,
        "fields_sha256": base.FIELDS_SHA, "selector_sha256": base.SELECTOR_SHA,
        "scaler_sha256": sha256(args.scaler), "scaler_receipt_sha256": sha256(args.scaler.with_suffix(".json")),
        "checkpoint_sha256": sha256(output), "candidate_code_sha256": sha256(__file__),
        "baseline_model_source_sha256": sha256(base.__file__), "test_accessed": False,
        "loaded_old_weights": False, "selection": "validation_weighted_f1_earliest_on_tie",
        "selected": chosen, "validation_head": best_metrics, "history": history, "steps": base.STEPS,
        "batch_size": base.BATCH, "epochs": base.EPOCHS, "seed": base.SEED, "precision": "float32",
        "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", None),
        "gpu": tf.config.experimental.get_device_details(devices[0]),
        "optimizer": "Adam .001 beta1=.9 beta2=.999 epsilon=1e-7 amsgrad=false",
        "objective": "temporal categorical crossentropy averaged over unmasked real source audio",
        "fit_inputs": {role: {"dialogues": len(p[0]), "valid_steps": int(p[1].sum())} for role, p in prepared.items()},
    })


def load_models(fit, fit_sha, scaler_path, tf):
    receipt = read_json(fit.with_suffix(".json"))
    expected = {"kind": "minmax_b_same_l2_fresh_bi_gru", "canonical_sha256": base.CANONICAL_SHA,
                "checkpoint_sha256": fit_sha, "scaler_sha256": sha256(scaler_path),
                "selector_sha256": base.SELECTOR_SHA, "test_accessed": False, "loaded_old_weights": False,
                "candidate_code_sha256": sha256(__file__), "baseline_model_source_sha256": sha256(base.__file__)}
    if sha256(fit) != fit_sha or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the frozen candidate-B weights and exact scaler and model provenance")
    model, encoder = base.model_factory(tf)
    weights = base.parameter_arrays(model)
    with np.load(fit, allow_pickle=False) as values:
        if set(values.files) != set(weights) or any(values[k].shape != wanted.shape or values[k].dtype != wanted.dtype
                                                    or not np.isfinite(values[k]).all() for k, wanted in weights.items()):
            raise ValueError("Invalid or incompatible candidate checkpoint")
        for name in base.LAYERS:
            layer = model.get_layer(name)
            layer.set_weights([values[f"{name}_{idx}"] for idx in range(len(layer.get_weights()))])
    model.trainable = encoder.trainable = False
    return (model, encoder), receipt


def checked_infer(raw, valid, why, rows, scaler, models, with_head=False):
    from meld_audio_official_recovery import minimal_apply as apply

    selected_values(raw, valid, scaler)
    output = apply.infer(raw, valid, why, rows, scaler, models, with_head=with_head)
    np.testing.assert_array_equal(output[1], valid, err_msg="MinMax changed the source validity mask")
    return output


def export(args, scaler, models, fit, tf):
    from meld_audio_official_recovery import minimal_apply as apply

    args.output.mkdir(parents=True, exist_ok=True)
    roles = {}
    for role in base.RAW_SHA:
        rows, cache = apply.read_cache_rows(role, args.raw / f"{role}_6373_aligned.npz", args.runtime, args.canonical)
        with_head = role == "validation"
        encoded = checked_infer(cache["features"], cache["valid"], cache["missing_reason"], rows, scaler, models, with_head)
        replayed = checked_infer(cache["features"], cache["valid"], cache["missing_reason"], rows, scaler, models, with_head)
        if any(not np.array_equal(a, b) for a, b in zip(encoded, replayed, strict=True)):
            raise ValueError(f"{role} deployment replays differ")
        path = args.output / f"{role}.npz"
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(path)
        roles[role] = {**apply.pack(path, rows, encoded), "repeated_inference_bitwise_equal": True}
        if with_head:
            mask = encoded[1]
            head = scores(cache["label"][mask], encoded[3][mask].argmax(axis=-1))
            if head != fit["validation_head"]:
                raise ValueError("CPU checkpoint replay differs from fit-time Validation classifications")
    write_json(args.output / "MINMAX_AUDIO_RECEIPT.json", {
        "canonical_sha256": base.CANONICAL_SHA, "fit_sha256": args.fit_sha,
        "fit_receipt_sha256": sha256(args.fit.with_suffix(".json")), "selector_sha256": base.SELECTOR_SHA,
        "scaler_sha256": sha256(args.scaler), "fields_sha256": base.FIELDS_SHA, "raw_cache_sha256": base.RAW_SHA,
        "export_source_sha256": sha256(__file__), "tensorflow_cpu": tf.__version__,
        "test_accessed": False, "selected": fit["selected"], "steps": fit["steps"], "roles": roles,
        "validation_audio_head": head,
    })


def waveform(args, scaler, models):
    from meld_audio_official_recovery import minimal_apply as apply

    path = args.output
    receipt = path.with_suffix(".json")
    if path.suffix != ".npz" or path.exists() or receipt.exists():
        raise ValueError("Expected unused WAV output NPZ and receipt paths")
    release, ffmpeg, _ = apply.frontend()
    rows = apply.media_rows(args)
    arrays = apply.collect(rows, release, ffmpeg, "compare", base.FIELDS_SHA, args.workers)
    encoded = checked_infer(*arrays, rows, scaler, models)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, {"role": args.role, "test_accessed": False, "scaler_sha256": sha256(args.scaler),
                         "fit_sha256": args.fit_sha, **apply.pack(path, rows, encoded)})


def wav_equivalence(args, scaler, models):
    from extractor_reconstruction.audio import pipeline
    from meld_audio_official_recovery import minimal_apply as apply

    release, ffmpeg, _ = apply.frontend()
    result = {}
    for role, dialogue in (("train", 125), ("validation", 1149)):
        all_rows, cache = apply.read_cache_rows(role, args.raw / f"{role}_6373_aligned.npz", args.runtime, args.canonical)
        indices = [i for i, row in enumerate(all_rows) if row["dialogue_id"] == dialogue]
        rows = [all_rows[i] for i in indices]
        direct = apply.collect(rows, release, ffmpeg, "compare", base.FIELDS_SHA, 4)
        index = next(i for i, row in enumerate(rows) if row["audio_path"])
        source = rows[index]
        with tempfile.TemporaryDirectory(prefix="meld-minmax-wav-") as tmp:
            wav = Path(tmp) / "equivalent.wav"
            pipeline.preprocess(Path(source["audio_path"]), wav, ffmpeg)
            wav_sha = sha256(wav)
            equivalent_rows = [dict(r) for r in rows]
            equivalent_rows[index].update(audio_path=str(wav), audio_sha256=wav_sha)
            equivalent = apply.collect(equivalent_rows, release, ffmpeg, "compare", base.FIELDS_SHA, 4)
        if not np.array_equal(direct[0], cache["features"][indices]):
            raise ValueError(f"{role} raw ComParE content differs from the signed cache")
        for before, after in zip(direct, equivalent, strict=True):
            np.testing.assert_array_equal(before, after)
        for before, after in zip(checked_infer(*direct, rows, scaler, models),
                                 checked_infer(*equivalent, equivalent_rows, scaler, models), strict=True):
            np.testing.assert_array_equal(before, after)
        result[role] = {"dialogue_id": dialogue, "rows": len(rows), "utterance_id": source["utterance_id"],
                        "original_sha256": source["audio_sha256"], "equivalent_pcm_wav_sha256": wav_sha,
                        "descriptors_and_300d_context_bitwise_equal": True}
    write_json(args.output, {"test_accessed": False, "fit_sha256": args.fit_sha, "scaler_sha256": sha256(args.scaler),
                            "candidate_code_sha256": sha256(__file__), "checks": result})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for action in ("fit-scaler", "fit-encoder", "export", "waveform", "wav-equivalence"):
        parser = commands.add_parser(action)
        role_specs(parser)
        parser.add_argument("--output", type=Path, required=True)
        if action in ("fit-scaler", "fit-encoder"):
            for role in base.RAW_SHA:
                parser.add_argument(f"--{role}", type=Path, default=base.RAW / f"{role}_6373_aligned.npz")
        if action != "fit-scaler":
            parser.add_argument("--scaler", type=Path, required=True)
        if action in ("export", "waveform", "wav-equivalence"):
            parser.add_argument("--fit", type=Path, required=True)
            parser.add_argument("--fit-sha", required=True)
            parser.add_argument("--raw", type=Path, default=base.RAW)
            parser.add_argument("--runtime", type=Path, default=base.RUNTIME)
        if action == "waveform":
            parser.add_argument("--role", choices=tuple(base.RAW_SHA), required=True)
            parser.add_argument("--dialogue", type=int)
            parser.add_argument("--media-overrides", type=Path)
            parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = cli.parse_args()
    if args.command == "fit-scaler":
        fit_scaler(args)
    elif args.command == "fit-encoder":
        fit_encoder(args)
    else:
        from meld_audio_official_recovery import minimal_apply as apply

        tf = apply.tensorflow()
        scaler = load_scaler(args.scaler, args.selector)
        models, fit = load_models(args.fit, args.fit_sha, args.scaler, tf)
        if args.command == "export":
            export(args, scaler, models, fit, tf)
        elif args.command == "waveform":
            waveform(args, scaler, models)
        else:
            wav_equivalence(args, scaler, models)


if __name__ == "__main__":
    main()
