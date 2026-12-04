"""Fit and apply the MELD L2-selected audio encoder under the published GRU layout."""

import argparse
from hashlib import sha256 as hash_bytes
import inspect
import os
from pathlib import Path
import socket
from time import monotonic

import numpy as np

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json


REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
RAW = REPO / "features_reconstructed/assets/audio/meld_fit"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
SELECTOR = REPO / "features_reconstructed_v2/formal/audio/runs_20261201/standard_selector/selector_1611.npz"
SELECTOR_SHA = "23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9"
SELECTOR_RECEIPT_SHA = "c4541532666711e8569100ff3ab2bbd203ea857ab6807d1c4b62f148560d0478"
RAW_SHA = {"train": "198c3c3deef3350d0daa23ec0b536de087b2d498849a6d3528e379a84ee1ae0d",
           "validation": "cea0761357d0cad5c34bfe2d2930b4befcff4df29738bfcb5505675cd9b66163"}
FIELDS_SHA = "a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb"
LAYERS = ("forward_utter", "backward_utter", "historical_hidden", "emotion")
SEED, BATCH, EPOCHS, STEPS = 67137, 16, 10, 33


def load_selector(path):
    receipt_path = path.with_suffix(".json")
    if sha256(path) != SELECTOR_SHA or sha256(receipt_path) != SELECTOR_RECEIPT_SHA:
        raise ValueError("Expected the frozen Canonical Train-only L2 selector and scaler")
    receipt = read_json(receipt_path)
    if (receipt["canonical_sha256"] != CANONICAL_SHA or receipt["train_cache_sha256"] != RAW_SHA["train"]
            or receipt["feature_fields_sha256"] != FIELDS_SHA or receipt["role"] != "train"
            or receipt["n_train_fit"] != 9988 or not receipt["success"] or receipt["max_abs_gradient"] > 1e-3):
        raise ValueError("Selector role, features or convergence differ")
    with np.load(path, allow_pickle=False) as source:
        coordinates, mean, scale = (source[name] for name in ("coordinates", "train_mean", "train_scale"))
    if (coordinates.shape != (1611,) or coordinates.dtype.kind not in "iu"
            or not 0 <= coordinates[0] < coordinates[-1] < 6373 or np.any(np.diff(coordinates) <= 0)
            or any(vector.shape != (1611,) or vector.dtype != np.float32 or not np.isfinite(vector).all()
                   for vector in (mean, scale)) or np.any(scale <= 0)):
        raise ValueError("Selector columns, offsets or scales are invalid")
    return coordinates, mean, scale


def load_raw(path, role, canonical):
    if sha256(canonical) != CANONICAL_SHA or sha256(path) != RAW_SHA[role]:
        raise ValueError(f"{role}: Canonical manifest or ComParE cache differs")
    expected = read_json(canonical)["datasets"]["MELD"]["splits"][role]
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    if (arrays["features"].shape != (expected["utterance_count"], 6373)
            or arrays["features"].dtype != np.float32 or not np.isfinite(arrays["features"]).all()
            or list(dict.fromkeys(arrays["dialogue_id"])) != expected["dialogue_ids"]
            or hash_bytes("\n".join(arrays["column_names"]).encode()).hexdigest() != FIELDS_SHA
            or arrays["valid"].dtype != np.bool_ or np.count_nonzero(~arrays["valid"]) != 1
            or not np.isin(arrays["label"], np.arange(7)).all()):
        raise ValueError(f"{role}: ComParE cache does not satisfy the frozen inputs")
    return arrays


def sequences(raw, valid, dialogue, utterance, selector, labels=None):
    if len(raw) == 0 or not (len(raw) == len(valid) == len(dialogue) == len(utterance)):
        raise ValueError("Every audio row needs one source key and validity bit")
    if len(set(zip(dialogue, utterance, strict=True))) != len(raw):
        raise ValueError("Duplicate dialogue/utterance keys")
    coordinates, mean, scale = selector
    source_groups = {}
    for row, value in enumerate(dialogue):
        source_groups.setdefault(value, []).append(row)
    groups = [np.asarray(sorted(rows, key=lambda i: int(utterance[i])), dtype=np.int64)
              for rows in source_groups.values()]
    if max(map(len, groups)) > STEPS:
        raise ValueError("MELD dialogue exceeds the published 33-step model input")
    x = np.zeros((len(groups), STEPS, len(coordinates)), dtype=np.float32)
    y = np.zeros((len(groups), STEPS), dtype=np.int64)
    for i, indices in enumerate(groups):
        present = valid[indices]
        x[i, :len(indices)][present] = (raw[indices[present]][:, coordinates] - mean) / scale
        if labels is not None:
            y[i, :len(indices)] = labels[indices]
    return x, np.any(x != 0, axis=-1), y, groups


def model_factory(tf):
    keras = tf.keras
    inputs = keras.Input(shape=(STEPS, 1611), dtype="float32", name="selected_comparable")
    x = keras.layers.Masking(mask_value=0., name="zero_audio_masking")(inputs)

    def legacy_hard_sigmoid(values):
        return tf.clip_by_value(0.2 * values + 0.5, 0., 1.)

    options = {"units": 150, "activation": "tanh", "recurrent_activation": legacy_hard_sigmoid,
               "reset_after": False, "return_sequences": True, "dropout": 0.5,
               "recurrent_dropout": 0., "implementation": 1, "zero_output_for_mask": False}
    # Keras 3 can enter the fused preamble before detecting unsupported legacy
    # gate activations. The generic path keeps the three Keras 2 input masks.
    if "use_cudnn" in inspect.signature(keras.layers.GRU).parameters:
        options["use_cudnn"] = False
    forward = keras.layers.GRU(name=LAYERS[0], **options)(x)
    backward = keras.layers.GRU(name=LAYERS[1], go_backwards=True, **options)(x)
    backward = keras.layers.Lambda(lambda values: tf.reverse(values, axis=[1]), name="restore_time")(backward)
    embedding = keras.layers.Concatenate(name="utter")([forward, backward])
    hidden = keras.layers.Dense(150, activation="relu", name=LAYERS[2])(embedding)
    hidden = keras.layers.Dropout(0.1, name="historical_head_dropout")(hidden)
    outputs = keras.layers.Dense(7, activation="softmax", name=LAYERS[3])(hidden)
    return keras.Model(inputs, outputs), keras.Model(inputs, embedding)


def parameter_arrays(model):
    return {f"{name}_{i}": value for name in LAYERS for i, value in enumerate(model.get_layer(name).get_weights())}


def load_fitted(fit, fit_sha, selector, tf):
    receipt_path = fit.with_suffix(".json")
    receipt = read_json(receipt_path)
    if (sha256(fit) != fit_sha or receipt["checkpoint_sha256"] != fit_sha or receipt["selector_sha256"] != sha256(selector)
            or receipt["canonical_sha256"] != CANONICAL_SHA or receipt["test_accessed"] is not False
            or receipt["fit_code_sha256"] != sha256(__file__)):
        raise ValueError("Expected the frozen matched minimal checkpoint and exact source")
    model, encoder = model_factory(tf)
    with np.load(fit, allow_pickle=False) as values:
        reference = parameter_arrays(model)
        if set(reference) != set(values.files):
            raise ValueError("Unexpected checkpoint parameter keys")
        for field, want in reference.items():
            actual = values[field]
            if actual.shape != want.shape or actual.dtype != want.dtype or not np.isfinite(actual).all():
                raise ValueError(f"Invalid weight tensor {field}")
        for name in LAYERS:
            layer = model.get_layer(name)
            layer.set_weights([values[f"{name}_{i}"] for i in range(len(layer.get_weights()))])
    model.trainable = False
    encoder.trainable = False
    return model, encoder, receipt


def train(args):
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, f1_score

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) != 1:
        raise ValueError("MELD fit requires exactly one allocated healthy GPU")
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    selector = load_selector(args.selector)
    prepared = {}
    for role in RAW_SHA:
        data = load_raw(getattr(args, role), role, args.canonical)
        x, valid, y, groups = sequences(data["features"], data["valid"], data["dialogue_id"],
                                        data["utterance_id"], selector, data["label"])
        if int(valid.sum()) != np.count_nonzero(data["valid"]):
            raise ValueError(f"{role}: a known valid training input was changed by Masking(0)")
        prepared[role] = (x, valid, y)
    x, valid, y = prepared["train"]
    dev_x, dev_valid, dev_y = prepared["validation"]
    model, _ = model_factory(tf)
    optimizer = tf.keras.optimizers.Adam(learning_rate=.001, beta_1=.9, beta_2=.999, epsilon=1e-7,
                                         amsgrad=False)

    @tf.function(input_signature=[tf.TensorSpec([None, STEPS, 1611], tf.float32),
                                  tf.TensorSpec([None, STEPS], tf.int64),
                                  tf.TensorSpec([None, STEPS], tf.bool)])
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

    @tf.function(input_signature=[tf.TensorSpec([None, STEPS, 1611], tf.float32)])
    def validation_predictions(features):
        return tf.argmax(model(features, training=False), axis=-1)

    rng = np.random.default_rng(SEED)
    history = []
    started = monotonic()
    best, chosen = -1., None
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            losses.append(float(fit_batch(x[idx], y[idx], valid[idx]).numpy()))
        predicted = np.concatenate([validation_predictions(dev_x[i:i + BATCH]).numpy()
                                    for i in range(0, len(dev_x), BATCH)])[dev_valid]
        known = dev_y[dev_valid]
        score = float(f1_score(known, predicted, average="weighted", zero_division=0))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_weighted_f1": score,
               "validation_accuracy": float(accuracy_score(known, predicted)),
               "validation_macro_f1": float(f1_score(known, predicted, average="macro", zero_division=0)),
               "elapsed_seconds": monotonic() - started}
        history.append(row)
        print(row, flush=True)
        if score > best:
            best, chosen = score, row
            checkpoint = parameter_arrays(model)
    with output.open("xb") as handle:
        np.savez(handle, **checkpoint)
    write_json(output.with_suffix(".json"), {
        "kind": "paired_minimal_train_only_l2_published_gru", "base_git_revision": "82cc74a",
        "canonical_sha256": CANONICAL_SHA, "raw_cache_sha256": RAW_SHA, "fields_sha256": FIELDS_SHA,
        "selector_sha256": SELECTOR_SHA, "selector_receipt_sha256": SELECTOR_RECEIPT_SHA,
        "inputs": {role: {"dialogues": len(values[0]), "weight_count": int(values[1].sum())}
                   for role, values in prepared.items()}, "test_accessed": False,
        "checkpoint_sha256": sha256(output), "fit_code_sha256": sha256(__file__),
        "selection": "validation_weighted_f1_earliest_on_tie", "selected": chosen, "history": history,
        "steps": STEPS, "batch_size": BATCH, "epochs": EPOCHS, "seed": SEED, "precision": "float32",
        "host": socket.gethostname(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", None),
        "gpu": tf.config.experimental.get_device_details(devices[0]),
        "head": "Dense150 relu, dropout .1, Dense7 softmax",
        "optimizer": "Adam .001 beta1=.9 beta2=.999 epsilon=1e-7 amsgrad=false",
        "objective": "temporal categorical crossentropy averaged over unmasked real source audio",
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    for key, default in (("train", RAW / "train_6373_aligned.npz"),
                         ("validation", RAW / "validation_6373_aligned.npz"),
                         ("selector", SELECTOR), ("canonical", CANONICAL)):
        fit.add_argument(f"--{key}", type=Path, default=default)
    fit.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    train(args)


if __name__ == "__main__":
    main()
