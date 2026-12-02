"""Generate six label-free audio shards with the frozen 2fc72ca recipe."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extractor_reconstruction"))
sys.path.insert(0, str(ROOT / "extractor_reconstruction_v2/formal/audio"))

from audio.pipeline import commands_assets, make_gru, measure_row, PROFILES, sha256
from fit_selector import FIELDS_SHA256
from verify_frozen import IEMOCAP_FIELDS_SHA256, infer_meld, inspect_fit

FREEZE = ROOT / "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
FREEZE_SHA256 = "6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e"
DATASETS = {"IEMOCAP": ("is10", IEMOCAP_FIELDS_SHA256), "MELD": ("compare", FIELDS_SHA256)}
SPLITS = ("train", "validation", "test")
FORBIDDEN_INPUTS = {"label", "label_source", "label_source_sha256", "source_emotion", "emotion"}


def load(path):
    return json.loads(path.read_bytes())


def verified_recipe():
    if sha256(FREEZE) != FREEZE_SHA256:
        raise ValueError("Audio authorization requires the unchanged 2fc72ca freeze manifest")
    manifest = load(FREEZE)
    keys = {key for dataset in DATASETS for key in manifest["lanes"][dataset + "/audio"]["verified_assets"]}
    evidence = {}
    for key in sorted(keys):
        record = manifest["assets"][key]
        asset = ROOT / record["path"]
        if asset.stat().st_size != record["bytes"] or sha256(asset) != record["sha256"]:
            raise ValueError(f"Frozen audio asset drift: {key}")
        evidence[key] = record
    audio = load(ROOT / evidence["audio_frozen_repeat"]["path"])
    if audio["selected_iemocap_recipe"] != "is10" or audio["selected_meld_scaler"] != "standard":
        raise ValueError("Audio recipe does not match the two frozen selections")
    engine = load(ROOT / evidence["opensmile_asset_provenance"]["path"])
    release = (ROOT / evidence["opensmile_engine"]["path"]).parent.parent
    # The freeze records the exact installed FFmpeg package path via commands_assets.
    # V1 and V2 also have byte-identical copies, but this one matches the full receipt.
    ffmpeg = next(Path(path) for path, value in engine["files"].items()
                  if value == audio["tools"]["ffmpeg_sha256"])
    observed_engine = commands_assets(release.resolve(), ffmpeg.resolve())
    if observed_engine["files"] != engine["files"]:
        raise ValueError("openSMILE archive, includes, executable or FFmpeg differs from the frozen tools")
    checkpoint_path = ROOT / evidence["meld_audio_encoder"]["path"]
    selector_path = ROOT / evidence["meld_audio_scaler_and_selector"]["path"]
    if (evidence["meld_audio_encoder"]["sha256"] != audio["selected_meld_weight_sha256"]
            or evidence["meld_audio_scaler_and_selector"]["sha256"] != audio["selected_meld_selector_sha256"]
            or evidence["meld_audio_standard_encoder_config"]["sha256"] != audio["selected_meld_fit_receipt_sha256"]):
        raise ValueError("MELD checkpoint and its Train-only scaler do not match the freeze receipt")
    _, checkpoint = inspect_fit(checkpoint_path.parent.parent, "standard", selector_path)
    return audio, evidence, release, ffmpeg, checkpoint


def frozen_encoder(receipt, checkpoint):
    import tensorflow as tf

    if tf.__version__ != receipt["tensorflow_cpu"] or tf.config.list_physical_devices("GPU"):
        raise ValueError("Frozen MELD replay requires the recorded TensorFlow version with CPU only")
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(67137)
    _, encoder = make_gru(tf)
    encoder.set_weights([checkpoint[f"w_{index}"] for index in range(len(encoder.get_weights()))])
    encoder.trainable = False
    if encoder.trainable_weights:
        raise ValueError("MELD encoder still has trainable weights")
    return encoder, tf.__version__


@lru_cache(maxsize=4)
def field_digest(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def collect(rows, release, ffmpeg, profile, fields, workers):
    features = np.zeros((len(rows), PROFILES[profile][1]), dtype=np.float32)
    reasons = []
    with tempfile.TemporaryDirectory(prefix="lyx-v2-audio-") as scratch:
        def extract(row):
            return measure_row(row, release, ffmpeg, profile, scratch)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, (name, vector, observed_sha, reason) in enumerate(pool.map(extract, rows)):
                expected_sha = rows[index].get("audio_sha256") or ""
                if observed_sha != expected_sha:
                    raise ValueError(f"Required source SHA-256 differs at audio row {index}")
                if not reason:
                    if field_digest(name) != fields:
                        raise ValueError("openSMILE field order differs from the frozen recipe")
                    features[index] = vector
                reasons.append(reason)
                if len(rows) > 500 and ((index + 1) % 500 == 0 or index + 1 == len(rows)):
                    print(f"audio raw {index + 1}/{len(rows)}", flush=True)
    return features, np.asarray(reasons) == "", np.asarray(reasons, dtype=str)


def generate(runtime, dataset, split, workers, tools, encoder, version):
    from extractor_reconstruction_v2.full_generation.store import open_job, write_shard

    receipt, evidence, release, ffmpeg, checkpoint = tools
    rows = open_job(runtime, dataset, "audio", split)
    if not rows or any(FORBIDDEN_INPUTS.intersection(row) for row in rows):
        raise ValueError("Audio extraction expects label-free, preflight-authorized Canonical input")
    profile, fields = DATASETS[dataset]
    started = time.monotonic()
    print(f"{dataset}/{split}/{profile}: {len(rows)} rows", flush=True)
    raw, valid, reasons = collect(rows, release, ffmpeg, profile, fields, workers)
    indices = sorted({0, len(rows) // 2, len(rows) - 1})
    fresh, flags, why = collect([rows[index] for index in indices], release, ffmpeg, profile, fields, workers)
    if not (np.array_equal(raw[indices], fresh) and np.array_equal(valid[indices], flags)
            and np.array_equal(reasons[indices], why)):
        raise ValueError(f"{dataset}/{split}: independently repeated raw audio rows differ")
    if dataset == "MELD":
        output = infer_meld(encoder, "standard", checkpoint, raw, valid, rows)
        raw_again = raw.copy()
        raw_again[indices] = fresh
        replay = infer_meld(encoder, "standard", checkpoint, raw_again, valid, rows)
        if not np.array_equal(output, replay):
            raise ValueError(f"{dataset}/{split}: independent contextual CPU forwards differ")
        mode = "fresh raw source re-extraction on fixed rows and bitwise repeat of the entire contextual BiGRU forward"
    else:
        output = raw
        mode = "fresh raw source re-extraction on fixed rows"
    repeat = {"indices": indices, "bitwise_equal": True, "max_absolute_error": 0.0, "mode": mode}
    execution = {
        "host": platform.node(), "device": "CPU", "python": platform.python_version(), "numpy": np.__version__,
        "tensorflow": version if dataset == "MELD" else None, "frontend_workers": workers,
        "runtime_seconds": round(time.monotonic() - started, 3),
        "freeze_manifest_sha256": FREEZE_SHA256,
        "audio_frozen_repeat_sha256": evidence["audio_frozen_repeat"]["sha256"],
        "profile": profile, "open_smile_executable_sha256": evidence["opensmile_engine"]["sha256"],
        "open_smile_config_sha256": receipt["tools"]["config_sha256"][profile],
        "raw_field_sha256": fields, "ffmpeg_sha256": receipt["tools"]["ffmpeg_sha256"],
        "weights_sha256": receipt["selected_meld_weight_sha256"] if dataset == "MELD" else None,
        "selector_sha256": receipt["selected_meld_selector_sha256"] if dataset == "MELD" else None,
        "raw_cache_reused": False, "train_fitting_performed": False, "test_labels_read": False,
        "driver_sha256": sha256(Path(__file__)),
    }
    write_shard(runtime, dataset, "audio", split, output, valid, reasons, repeat=repeat, execution=execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--verify-assets-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("Audio CPU workers must be within 1–16")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Set CUDA_VISIBLE_DEVICES=-1 and TF_ENABLE_ONEDNN_OPTS=0 for the frozen CPU recipe")
    tools = verified_recipe()
    encoder, version = frozen_encoder(tools[0], tools[-1])
    if args.verify_assets_only:
        print(f"Frozen audio tools, Standard selector and BiGRU verified on TensorFlow CPU {version}")
        return
    dataset_order = args.dataset or DATASETS
    roles = args.split or SPLITS
    for split in roles:
        for dataset in dataset_order:
            generate(args.runtime, dataset, split, args.workers, tools, encoder, version)


if __name__ == "__main__":
    main()
