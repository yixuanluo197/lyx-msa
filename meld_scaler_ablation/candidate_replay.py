"""Certify immutable MinMax fit numerically using per-utterance class IDs."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import KEYS
from . import candidate as run


def prediction_receipt(cache, predictions):
    observed = cache["valid"]
    identities = np.stack([cache[key][observed] for key in KEYS] + [predictions[observed]], axis=1)
    return {"count": len(identities), "identity_fields": [*KEYS, "predicted_class_id"],
            "class_ids_sha256": hashlib.sha256(identities.astype("<i8").tobytes()).hexdigest()}


def gpu_validation(args, scaler, models, fit, tf):
    from sklearn import __version__ as sklearn_version

    if os.environ.get("CUDA_VISIBLE_DEVICES") != fit["cuda_visible_devices"]:
        raise ValueError("GPU replay expects one original training device")
    cache = run.base.load_raw(args.raw / "validation_6373_aligned.npz", "validation", args.canonical)
    x, mask, labels, groups = run.sequences(cache, scaler, with_labels=True)
    model, _ = models

    @tf.function(input_signature=[tf.TensorSpec([None, run.base.STEPS, 1611], tf.float32)])
    def classify(features):
        return tf.argmax(model(features, training=False), axis=-1)

    batches = [classify(x[i:i+run.base.BATCH]).numpy() for i in range(0, len(x), run.base.BATCH)]
    predicted = np.concatenate(batches)
    if run.scores(labels[mask], predicted[mask]) != fit["validation_head"]:
        raise ValueError("Frozen GPU checkpoint does not reproduce the fit-time Validation head")
    flat = np.empty(len(cache["valid"]), dtype=np.int64)
    for i, indices in enumerate(groups):
        flat[indices] = predicted[i, :len(indices)]
    run.write_json(args.output, {**prediction_receipt(cache, flat), "checkpoint_sha256": args.fit_sha,
                                 "test_accessed": False, "tensorflow": tf.__version__, "sklearn": sklearn_version,
                                 "source_sha256": run.sha256(__file__), "model_source_sha256": run.sha256(run.__file__)})


def export(args, scaler, models, fit, tf):
    from meld_audio_official_recovery import minimal_apply as apply
    from sklearn import __version__ as sklearn_version

    expected = run.read_json(args.gpu_receipt)
    if (expected["checkpoint_sha256"] != args.fit_sha or expected["test_accessed"] is not False
            or expected["source_sha256"] != run.sha256(__file__)
            or expected["model_source_sha256"] != run.sha256(run.__file__)):
        raise ValueError("GPU prediction receipt does not bind the expected weights and replay source")
    roles = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for role in run.base.RAW_SHA:
        rows, cache = apply.read_cache_rows(role, args.raw / f"{role}_6373_aligned.npz", args.runtime, args.canonical)
        with_head = role == "validation"
        encoded = run.checked_infer(cache["features"], cache["valid"], cache["missing_reason"], rows, scaler, models, with_head)
        repeated = run.checked_infer(cache["features"], cache["valid"], cache["missing_reason"], rows, scaler, models, with_head)
        if any(not np.array_equal(a, b) for a, b in zip(encoded, repeated, strict=True)):
            raise ValueError(f"{role} deployment replays differ")
        if with_head:
            predicted = encoded[3].argmax(axis=-1)
            comparable = prediction_receipt(cache, predicted)
            if any(expected[k] != v for k, v in comparable.items()):
                raise ValueError("Per-utterance argmax classes differ between CPU export and original GPU checkpoint")
            mask = encoded[1]
            head = run.scores(cache["label"][mask], predicted[mask])
            prior = fit["validation_head"]
            metric_deltas = {k: abs(head[k] - prior[k]) for k in ("accuracy", "weighted_f1", "macro_f1")}
            metric_deltas.update({f"{name}.{key}": abs(value - prior["per_emotion"][name][key])
                                  for name, scores in head["per_emotion"].items() for key, value in scores.items()})
            comparison = {**comparable, "identical_per_utterance_class_ids": True,
                          "fit_gpu_receipt_sha256": run.sha256(args.gpu_receipt), "cpu_sklearn": sklearn_version,
                          "gpu_sklearn": expected["sklearn"], "metric_deltas": {k: v for k, v in metric_deltas.items() if v},
                          "max_reported_metric_delta": max(metric_deltas.values())}
        path = args.output / f"{role}.npz"
        roles[role] = {**apply.pack(path, rows, encoded), "repeated_inference_bitwise_equal": True}
    run.write_json(args.output / "MINMAX_AUDIO_RECEIPT.json", {
        "canonical_sha256": run.base.CANONICAL_SHA, "fit_sha256": args.fit_sha,
        "fit_receipt_sha256": run.sha256(args.fit.with_suffix(".json")), "selector_sha256": run.base.SELECTOR_SHA,
        "scaler_sha256": run.sha256(args.scaler), "fields_sha256": run.base.FIELDS_SHA,
        "raw_cache_sha256": run.base.RAW_SHA, "export_source_sha256": run.sha256(__file__),
        "model_source_sha256": run.sha256(run.__file__), "tensorflow_cpu": tf.__version__,
        "test_accessed": False, "selected": fit["selected"], "steps": fit["steps"], "roles": roles,
        "validation_audio_head": head, "validation_prediction_replay": comparison,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scaler", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--fit-sha", required=True)
    parser.add_argument("--raw", type=Path, default=run.base.RAW)
    parser.add_argument("--runtime", type=Path, default=run.base.RUNTIME)
    parser.add_argument("--gpu-receipt", type=Path, help="Without this, run Validation replay on the original GPU")
    run.role_specs(parser)
    args = parser.parse_args()
    scaler = run.load_scaler(args.scaler, args.selector)
    if args.gpu_receipt:
        from meld_audio_official_recovery import minimal_apply as apply

        tf = apply.tensorflow()
        models, fit = run.load_models(args.fit, args.fit_sha, args.scaler, tf)
        export(args, scaler, models, fit, tf)
    else:
        import tensorflow as tf

        devices = tf.config.list_physical_devices("GPU")
        if len(devices) != 1:
            raise ValueError("Expected only the original GPU to be visible")
        tf.config.experimental.set_memory_growth(devices[0], True)
        tf.keras.utils.set_random_seed(run.base.SEED)
        tf.config.experimental.enable_op_determinism()
        models, fit = run.load_models(args.fit, args.fit_sha, args.scaler, tf)
        gpu_validation(args, scaler, models, fit, tf)


if __name__ == "__main__":
    main()
