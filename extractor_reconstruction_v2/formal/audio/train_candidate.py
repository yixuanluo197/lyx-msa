"""Train a new contextual MELD BiGRU for one verified Train-only selector."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np

from audio import pipeline
from audio.pipeline import CANONICAL_HASH, SEED, make_gru, sequence, sha256, write_json, write_npz
from fit_selector import BASE_COMMIT, FIELDS_SHA256, ROLE_HASHES, verified_cache


STANDARD_SELECTOR_SHA256 = "23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9"


def selector_arrays(path, scaler):
    receipt = json.loads(path.with_suffix(".json").read_bytes())
    actual = sha256(path)
    expected_kind = {
        "standard": "vectorized_same_objective_train_only_selector_standby",
        "minmax": "v2_train_only_minmax_l2_selector",
    }[scaler]
    if (
        receipt["kind"] != expected_kind or receipt["selector_sha256"] != actual
        or receipt["role"] != "train" or receipt["canonical_sha256"] != CANONICAL_HASH
        or receipt["train_cache_sha256"] != ROLE_HASHES["train"]
        or receipt["feature_fields_sha256"] != FIELDS_SHA256
        or not receipt["success"] or not 0 <= receipt["max_abs_gradient"] <= 1e-3
        or receipt.get("fit_rows", receipt.get("n_train_fit")) != 9988
        or (scaler == "standard" and actual != STANDARD_SELECTOR_SHA256)
    ):
        raise ValueError(f"{scaler}: selector does not match Train-only input or fitting method")
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    coords = arrays["coordinates"]
    if (coords.shape != (1611,) or coords.dtype.kind not in "iu"
            or not 0 <= coords[0] < coords[-1] < 6373 or np.any(np.diff(coords) <= 0)):
        raise ValueError("invalid selected coordinates")
    needed = {"train_mean", "train_scale"} if scaler == "standard" else {"select_multiplier", "select_offset"}
    if any(name not in arrays or arrays[name].shape != coords.shape or not np.isfinite(arrays[name]).all()
           for name in needed):
        raise ValueError("nonfinite or wrong-shape scaler values")
    positive = arrays["train_scale"] if scaler == "standard" else arrays["select_multiplier"]
    if np.any(positive <= 0):
        raise ValueError("invalid scaler multiplier")
    return arrays


def prepare_sequences(cache, arrays, scaler):
    cols = arrays["coordinates"]
    if scaler == "standard":
        return sequence(cache, cols, arrays["train_mean"], arrays["train_scale"])
    # Evaluate the sklearn MinMax affine transformation in float64 before
    # quantizing each selected coordinate to the encoder's float32 interface.
    features = cache["features"][:, cols].astype(np.float64)
    features *= arrays["select_multiplier"]
    features += arrays["select_offset"]
    transformed = {**cache, "features": features.astype(np.float32)}
    empty_mean = np.zeros(len(cols), np.float32)
    unit_scale = np.ones(len(cols), np.float32)
    return sequence(transformed, np.arange(len(cols)), empty_mean, unit_scale)


def train(args):
    import keras
    import sklearn
    from sklearn.metrics import f1_score
    import tensorflow as tf

    started = time.monotonic()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        raise ValueError("formal audio fit expects the assigned biggpu GPU")
    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) != 1:
        raise ValueError("formal fit needs exactly one visible GPU")
    tf.config.experimental.set_memory_growth(gpus[0], True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    arrays = selector_arrays(args.selector, args.scaler)
    train_cache, _ = verified_cache(args.train, "train")
    dev_cache, _ = verified_cache(args.validation, "validation")
    if not np.array_equal(train_cache["column_names"], dev_cache["column_names"]):
        raise ValueError("Train and Validation use different ComParE headers")
    if set(train_cache["dialogue_id"]) & set(dev_cache["dialogue_id"]):
        raise ValueError("Train and Validation overlap")
    x, m, y, _ = prepare_sequences(train_cache, arrays, args.scaler)
    xv, mv, yv, _ = prepare_sequences(dev_cache, arrays, args.scaler)
    train_weights = m & (y >= 0)
    validation_weights = mv & (yv >= 0)
    if np.count_nonzero(train_weights) != 9988 or np.count_nonzero(validation_weights) != 1108:
        raise ValueError("MELD scope is not the expected supervised Canonical subset")

    model, encoder = make_gru(tf)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    rng = np.random.default_rng(SEED)
    best_score = -1
    history = []
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x))
        losses = []
        for indices in np.array_split(order, np.ceil(len(order) / args.batch_size).astype(int)):
            loss = model.train_on_batch([x[indices], m[indices]], np.maximum(y[indices], 0),
                                        sample_weight=train_weights[indices].astype(np.float32))
            losses.append(float(loss))
        preds = np.concatenate([
            model([xv[start:start+args.batch_size], mv[start:start+args.batch_size]],
                  training=False).numpy().argmax(axis=-1) for start in range(0, len(xv), args.batch_size)
        ])
        score = float(f1_score(yv[validation_weights], preds[validation_weights], average="weighted",
                               zero_division=0))
        accuracy = float(np.mean(yv[validation_weights] == preds[validation_weights]))
        result = {"epoch": epoch, "training_loss": float(np.mean(losses)), "validation_weighted_f1": score,
                  "validation_accuracy": accuracy, "wall_seconds": time.monotonic() - started}
        if not np.isfinite(result["training_loss"]):
            raise ValueError("nonfinite training loss")
        history.append(result)
        print(json.dumps(result), flush=True)
        if score > best_score:
            best_score, best = score, result
            encoder_weights = encoder.get_weights()
            head_weights = model.get_layer("emotion").get_weights()

    write_npz(args.output, **arrays, **{f"w_{i}": weight for i, weight in enumerate(encoder_weights)},
              emotion_head_kernel=head_weights[0], emotion_head_bias=head_weights[1])
    receipt = {
        "kind": "v2_meld_bigru_new_for_train_only_coordinates", "scaler": args.scaler,
        "base_commit": BASE_COMMIT, "code_sha256": sha256(__file__),
        "selector_code_sha256": sha256(Path(__file__).with_name("fit_selector.py")),
        "inherited_gru_source_sha256": sha256(pipeline.__file__),
        "canonical_sha256": CANONICAL_HASH, "train_cache_sha256": ROLE_HASHES["train"],
        "validation_cache_sha256": ROLE_HASHES["validation"], "feature_fields_sha256": FIELDS_SHA256,
        "selector_sha256": sha256(args.selector), "selector_receipt_sha256": sha256(args.selector.with_suffix(".json")),
        "weight_sha256": sha256(args.output), "n_train_fit": 9988, "n_validation_selection": 1108,
        "legacy_hdf5_used": False, "width": 300, "coordinates": 1611, "seed": SEED, "batch_size": args.batch_size,
        "optimizer": "Adam lr=0.001", "epoch_limit": args.epochs, "history": history, "selected": best,
        "criterion": "maximize Canonical Validation weighted F1, earliest tie",
        "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "hostname": socket.gethostname(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": tf.config.experimental.get_device_details(gpus[0]),
    }
    write_json(args.output.with_suffix(".json"), receipt)
    print(json.dumps({"weight_sha256": receipt["weight_sha256"], "selected": best}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train", "validation", "selector", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--scaler", choices=("standard", "minmax"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    train(parser.parse_args())
