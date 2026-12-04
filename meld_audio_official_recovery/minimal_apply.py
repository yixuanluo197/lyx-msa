"""Frozen MELD audio export and raw/WAV replay for the paired L2 BiGRU."""

import argparse
from collections import Counter
import os
from pathlib import Path
import tempfile

import numpy as np

from audio_visual_reconstruction.meld_audio_apply import media_rows
from extractor_reconstruction.audio import pipeline
from extractor_reconstruction_v2.full_generation.audio.generate import collect, FREEZE, FREEZE_SHA256
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, KEYS, input_hash, open_job, read_json, sha256, verify_arrays, write_json,
)

from .minimal import CANONICAL, FIELDS_SHA, RAW, RAW_SHA, REPO, RUNTIME, SELECTOR, SEED, load_fitted, load_raw, load_selector, sequences


BATCH = 16
SHAPE = ("canonical_dialogues", 33, 300)


def tensorflow():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Frozen inference uses CUDA_VISIBLE_DEVICES=-1 and TF_ENABLE_ONEDNN_OPTS=0")
    import tensorflow as tf

    if tf.__version__ != "2.14.0" or tf.config.list_physical_devices("GPU"):
        raise ValueError("Expected the project TensorFlow 2.14 CPU environment")
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    return tf


def frontend():
    if sha256(FREEZE) != FREEZE_SHA256:
        raise ValueError("Original frozen audio frontend manifest differs")
    assets = read_json(FREEZE)["assets"]
    engine = assets["opensmile_engine"]
    provenance = assets["opensmile_asset_provenance"]
    frozen_path = REPO / provenance["path"]
    engine_path = REPO / engine["path"]
    if sha256(frozen_path) != provenance["sha256"] or sha256(engine_path) != engine["sha256"]:
        raise ValueError("Frozen frontend executable or integrity record differs")
    frozen = read_json(frozen_path)
    ffmpeg = next(Path(path) for path, digest in frozen["files"].items()
                  if digest == "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99")
    release = engine_path.parent.parent
    actual = pipeline.commands_assets(release.resolve(), ffmpeg.resolve())
    if actual["files"] != frozen["files"]:
        raise ValueError("The openSMILE configuration, includes or FFmpeg differ")
    return release, ffmpeg, actual


def infer(raw, valid, why, rows, selector, models, *, with_head=False):
    model, encoder = models
    x, mask, _, groups = sequences(raw, valid, np.asarray([r["dialogue_id"] for r in rows]),
                                    np.asarray([r["utterance_id"] for r in rows]), selector)
    embeddings = np.concatenate([encoder(x[i:i+BATCH], training=False).numpy()
                                 for i in range(0, len(x), BATCH)])
    if embeddings.shape != (len(groups), 33, 300) or not np.isfinite(embeddings).all():
        raise ValueError(f"Expected finite fixed-width output {SHAPE}")
    probabilities = (np.concatenate([model(x[i:i+BATCH], training=False).numpy()
                                     for i in range(0, len(x), BATCH)]) if with_head else None)
    vectors = np.zeros((len(rows), 300), dtype=np.float32)
    probability = np.zeros((len(rows), 7), dtype=np.float32) if with_head else None
    observed = np.zeros(len(rows), dtype=bool)
    for i, indices in enumerate(groups):
        vectors[indices] = embeddings[i, :len(indices)]
        observed[indices] = mask[i, :len(indices)]
        if with_head:
            probability[indices] = probabilities[i, :len(indices)]
    context_only = int(np.count_nonzero(np.any(vectors[~observed] != 0, axis=-1)))
    reasons = np.asarray(why, dtype="U64").copy()
    reasons[valid & ~observed] = "legacy_zero_selected_features"
    vectors[~observed] = 0
    return vectors, observed, reasons, probability, context_only


def read_cache_rows(role, cache_path, runtime, canonical):
    cache = load_raw(cache_path, role, canonical)
    rows = open_job(runtime, "MELD", "audio", role)
    for key in KEYS:
        if cache[key].tolist() != [row[key] for row in rows]:
            raise ValueError(f"{role}: ComParE cache/order differs from signed Canonical keys: {key}")
    if cache["source_sha256"].tolist() != [input_hash(row, "audio") for row in rows]:
        raise ValueError(f"{role}: ComParE cache disagrees with signed media identity")
    return rows, cache


def pack(output, rows, encoded):
    vectors, valid, why, _, context_only = encoded
    arrays = {**{key: np.asarray([row[key] for row in rows]) for key in KEYS},
              "features": vectors, "valid": valid, "missing_reason": why,
              "input_sha256": np.asarray([input_hash(row, "audio") for row in rows], dtype="U64"),
              "label_mask": np.asarray([row["label_mask"] for row in rows], dtype=bool)}
    verify_arrays(arrays, "MELD", "audio", rows)
    arrays["source_utterance_index"] = np.asarray([row["source_utterance_index"] for row in rows])
    with output.open("xb") as handle:
        np.savez(handle, **arrays)
    return {"path": str(output.resolve()), "sha256": sha256(output), "shape": list(vectors.shape),
            "valid": int(valid.sum()), "missing_reasons": dict(Counter(why[~valid].tolist())),
            "masked_real_steps_with_context_before_export": context_only}


def export(args, tf, selector, models, fit):
    from sklearn.metrics import accuracy_score, f1_score

    args.output.mkdir(parents=True, exist_ok=True)
    evidence = {"canonical_sha256": CANONICAL_SHA, "fit_sha256": args.fit_sha, "fit_receipt_sha256": sha256(args.fit.with_suffix(".json")),
                "selector_sha256": sha256(args.selector), "model_source_sha256": fit["fit_code_sha256"],
                "export_source_sha256": sha256(__file__), "frontend_fields_sha256": FIELDS_SHA,
                "raw_cache_sha256": RAW_SHA, "tensorflow_cpu": tf.__version__, "test_accessed": False,
                "seed": fit["seed"], "steps": fit["steps"], "selected": fit["selected"], "roles": {}}
    for role in RAW_SHA:
        need_head = role == "validation"
        rows, cache = read_cache_rows(role, args.raw / f"{role}_6373_aligned.npz", args.runtime, args.canonical)
        encoded = infer(cache["features"], cache["valid"], cache["missing_reason"], rows, selector, models, with_head=need_head)
        repeated = infer(cache["features"], cache["valid"], cache["missing_reason"], rows, selector, models, with_head=need_head)
        if any(not np.array_equal(first, second) for first, second in zip(encoded, repeated, strict=True)):
            raise ValueError(f"{role}: repeated fixed-33 extraction is not bitwise equal")
        path = args.output / f"{role}.npz"
        info = {**pack(path, rows, encoded), "repeated_inference_bitwise_equal": True}
        evidence["roles"][role] = info
        write_json(path.with_suffix(".json"), {"role": role, "test_accessed": False,
                   "fit_sha256": args.fit_sha, "selector_sha256": evidence["selector_sha256"], **info})
        if need_head:
            y, predicted = cache["label"][encoded[1]], encoded[3][encoded[1]].argmax(axis=-1)
            evidence["validation_audio_head"] = {"scored": len(y), "accuracy": float(accuracy_score(y, predicted)),
                "weighted_f1": float(f1_score(y, predicted, average="weighted", zero_division=0)),
                "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
                "per_class_f1_canonical_order": f1_score(y, predicted, average=None, labels=np.arange(7), zero_division=0).tolist()}
            if abs(evidence["validation_audio_head"]["weighted_f1"] - fit["selected"]["validation_weighted_f1"]) > 1e-9:
                raise ValueError("Independent CPU head Validation selection replay disagrees with fit")
    write_json(args.output / "MINIMAL_AUDIO_RECEIPT.json", evidence)


def waveform(args, selector, models):
    if args.output.suffix != ".npz":
        raise ValueError("Expected an NPZ output")
    receipt = args.output.with_suffix(".json")
    if args.output.exists() or receipt.exists():
        raise FileExistsError("Expected new waveform output and receipt paths")
    release, ffmpeg, _ = frontend()
    rows = media_rows(args)
    raw, valid, why = collect(rows, release, ffmpeg, "compare", FIELDS_SHA, args.workers)
    encoded = infer(raw, valid, why, rows, selector, models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, {"role": args.role, "test_accessed": False,
               "fit_sha256": args.fit_sha, "export_source_sha256": sha256(__file__),
               "selector_sha256": sha256(args.selector), **pack(args.output, rows, encoded)})


def wav_equivalence(args, selector, models):
    release, ffmpeg, _ = frontend()
    checks = {}
    for role, dialogue in (("train", 125), ("validation", 1149)):
        all_rows, cache = read_cache_rows(role, args.raw / f"{role}_6373_aligned.npz", args.runtime, args.canonical)
        indexes = [i for i, row in enumerate(all_rows) if row["dialogue_id"] == dialogue]
        rows = [all_rows[i] for i in indexes]
        raw, valid, why = collect(rows, release, ffmpeg, "compare", FIELDS_SHA, 4)
        direct = infer(raw, valid, why, rows, selector, models)
        index = next(i for i, row in enumerate(rows) if row["audio_path"])
        source = Path(rows[index]["audio_path"])
        with tempfile.TemporaryDirectory(prefix="meld-fixed33-wav-") as temporary:
            target = Path(temporary) / "equivalent.wav"
            pipeline.preprocess(source, target, ffmpeg)
            new_digest = sha256(target)
            copy_rows = [dict(row) for row in rows]
            copy_rows[index].update(audio_path=str(target), audio_sha256=new_digest)
            wav_raw, wav_valid, wav_why = collect(copy_rows, release, ffmpeg, "compare", FIELDS_SHA, 4)
            equivalent = infer(wav_raw, wav_valid, wav_why, copy_rows, selector, models)
        if not (np.array_equal(raw, wav_raw) and np.array_equal(raw, cache["features"][indexes])
                and all(np.array_equal(a, b) for a, b in zip(direct, equivalent, strict=True))):
            raise ValueError(f"{role}: equivalent WAV had a different frozen audio result")
        checks[role] = {"dialogue_id": dialogue, "rows": len(rows), "selected_utterance_id": rows[index]["utterance_id"],
                        "source_sha256": rows[index]["audio_sha256"], "pcm_wav_sha256": new_digest,
                        "selected_comparable_bitwise_equal": True, "contextual_300d_bitwise_equal": True,
                        "valid_equal": True, "missing_reason_equal": True, "frozen_fit_sha256": args.fit_sha}
    write_json(args.output, {"checks": checks, "test_accessed": False,
               "export_source_sha256": sha256(__file__), "fields_sha256": FIELDS_SHA})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("export", "waveform", "wav-equivalence"):
        app = commands.add_parser(command)
        for key, default in (("selector", SELECTOR), ("canonical", CANONICAL), ("runtime", RUNTIME), ("raw", RAW)):
            app.add_argument(f"--{key}", type=Path, default=default)
        app.add_argument("--output", type=Path, required=True)
        app.add_argument("--fit", type=Path, required=True)
        app.add_argument("--fit-sha", required=True)
        if command == "waveform":
            app.add_argument("--role", choices=tuple(RAW_SHA), required=True)
            app.add_argument("--dialogue", type=int)
            app.add_argument("--workers", type=int, default=4, choices=range(1, 17))
            app.add_argument("--media-overrides", type=Path)
    args = cli.parse_args()
    selector = load_selector(args.selector)
    tf = tensorflow()
    model, encoder, fit = load_fitted(args.fit, args.fit_sha, args.selector, tf)
    if args.command == "export":
        export(args, tf, selector, (model, encoder), fit)
    elif args.command == "waveform":
        waveform(args, selector, (model, encoder))
    else:
        wav_equivalence(args, selector, (model, encoder))


if __name__ == "__main__":
    main()
