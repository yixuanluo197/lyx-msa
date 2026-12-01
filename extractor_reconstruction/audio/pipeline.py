"""Extract audEERING audio functionals and fit the reconstructed MELD encoder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "canonical_split/canonical_split_manifest.json"
CANONICAL_HASH = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
ASSETS = ROOT / "features_reconstructed/assets/audio"
RELEASE_NAME = "opensmile-3.0.2-linux-x86_64"
RELEASE_HASH = "416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9"
RELEASE_URL = "https://github.com/audeering/opensmile/releases/download/v3.0.2/" + RELEASE_NAME + ".zip"
PROFILES = {
    "is10": ("IS10_paraling.conf", 1582),
    "is10_compat": ("IS10_paraling_compat.conf", 1582),
    "compare": ("IS13_ComParE.conf", 6373),
}
SEED = 67137


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        try:
            emit(stream)
            stream.flush()
            os.link(stream.name, path)
        finally:
            Path(stream.name).unlink()


def write_json(path, body):
    data = (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    write_new(path, lambda stream: stream.write(data))


def write_npz(path, **arrays):
    write_new(path, lambda stream: np.savez(stream, **arrays))


def get_rows(manifest, dataset, split, max_dialogues):
    if sha256(CANONICAL) != CANONICAL_HASH:
        raise ValueError("frozen canonical split changed")
    if split == "test" and max_dialogues:
        raise ValueError("Test cannot be used for smoke or configuration selection")
    if max_dialogues < 0:
        raise ValueError("max_dialogues cannot be negative")
    frozen = json.loads(CANONICAL.read_text())["datasets"][dataset]["splits"][split]
    allowed = frozen["dialogue_ids"]
    if max_dialogues:
        allowed = allowed[:max_dialogues]
    allowed_set = set(allowed)
    rows = []
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"] == dataset and row["split"] == split and row["dialogue_id"] in allowed_set:
                if split == "test" and ("label" in row or "label_source" in row):
                    raise ValueError("Test manifest contains a label field")
                rows.append(row)
    groups = [
        (key, list(group))
        for key, group in groupby(rows, key=lambda row: row["dialogue_id"])
    ]
    if [key for key, _ in groups] != allowed:
        raise ValueError(f"input dialogue roster differs from Canonical Split for {dataset}/{split}")
    if not max_dialogues and len(rows) != frozen["utterance_count"]:
        raise ValueError("input utterance roster count differs from Canonical Split")
    for key, group in groups:
        positions = [row["utterance_index"] for row in group]
        if positions != list(range(len(group))) or len(set(row["utterance_id"] for row in group)) != len(group):
            raise ValueError(f"invalid input order for dialogue {key}")
    return rows


def commands_assets(release, ffmpeg):
    executable = release / "bin/SMILExtract"
    ffmpeg = Path(ffmpeg).resolve()
    archive = release.parent / (release.name + ".zip")
    if sha256(archive) != RELEASE_HASH:
        raise ValueError("openSMILE release archive SHA-256 mismatch")
    paths = [archive, executable]
    paths.extend(p for p in sorted((release / "config").rglob("*")) if p.is_file())
    return {
        "release_url": RELEASE_URL,
        "smile_help": subprocess.run([str(executable), "-h"], capture_output=True, text=True, check=True).stdout.splitlines()[:8],
        "ffmpeg_version": subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0],
        "files": {str(path): sha256(path) for path in (*paths, ffmpeg)},
    }


def check_frozen(path):
    record = json.loads(path.read_text())
    if (record.get("kind") != "lyx_audio_reconstruction_frozen_v1"
            or record.get("canonical_sha256") != CANONICAL_HASH
            or record.get("pipeline_sha256") != sha256(Path(__file__))):
        raise ValueError("frozen audio receipt is missing or incompatible")
    return record


def authorize_generation(manifest, audio_freeze):
    root = ASSETS.parents[1]
    path = root / "extractor_config.json"
    if not path.is_file():
        raise ValueError("full audio generation requires the shared freeze receipt")
    config = json.loads(path.read_text(encoding="utf-8"))
    if not config.get("full_generation_approved") or config.get("raw_input_manifest_sha256") != sha256(manifest):
        raise ValueError("shared gate has not approved this full raw input manifest")
    assets = root / "asset_hash_manifest.json"
    if sha256(assets) != config.get("asset_hash_manifest_sha256"):
        raise ValueError("shared asset manifest changed after approval")
    authorized = json.loads(assets.read_text(encoding="utf-8"))["assets"]
    freeze_digest = sha256(audio_freeze)
    if not any((ROOT / value["path"]).resolve() == audio_freeze.resolve()
               and value["sha256"] == freeze_digest for value in authorized.values()):
        raise ValueError("audio freeze receipt is absent from the approved shared assets")


def preprocess(source, dest, ffmpeg):
    subprocess.run(
        [
            str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", "1", "-i", str(source), "-map", "0:a:0", "-vn",
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            "-fflags", "+bitexact", "-flags:a", "+bitexact", str(dest),
        ],
        check=True, capture_output=True, timeout=90,
    )


def functionals(release, profile, pcm, dest):
    config, width = PROFILES[profile]
    subprocess.run(
        [
            str(release / "bin/SMILExtract"), "-C", str(release / "config/is09-13" / config),
            "-I", str(pcm), "-csvoutput", str(dest), "-appendcsv", "0",
            "-timestampcsv", "0", "-instname", "utterance", "-l", "0",
        ],
        check=True, capture_output=True, timeout=90,
    )
    with dest.open(encoding="utf-8", newline="") as stream:
        table = list(csv.reader(stream, delimiter=";"))
    if len(table) != 2 or table[0][0] != "name" or len(table[0]) != width + 1:
        raise ValueError(f"unexpected {profile} output CSV shape")
    vector = np.asarray(table[1][1:], dtype=np.float32)
    if vector.shape != (width,) or not np.isfinite(vector).all():
        raise ValueError(f"{profile} returned invalid functionals")
    return tuple(table[0][1:]), vector


def measure_row(row, release, ffmpeg, profile, scratch):
    source = row.get("audio_path")
    if not source or not Path(source).is_file():
        return None, None, "", "missing_audio_source"
    path = Path(source)
    observed_sha = sha256(path)
    expected_sha = row.get("audio_sha256")
    if expected_sha and observed_sha != expected_sha:
        raise ValueError(f"audio source hash differs for {row['utterance_id']}")
    with tempfile.TemporaryDirectory(prefix="pcm-", dir=scratch) as temporary:
        pcm = Path(temporary) / "mono.wav"
        csv_path = Path(temporary) / "features.csv"
        try:
            preprocess(path, pcm, ffmpeg)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            reason = "audio_decode_timeout" if isinstance(error, subprocess.TimeoutExpired) else "audio_decode_error"
            return None, None, observed_sha, reason
        try:
            fields, vector = functionals(release, profile, pcm, csv_path)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
            return None, None, observed_sha, "opensmile_functionals_error"
    return fields, vector, observed_sha, ""


def collect(args):
    if (args.dataset == "MELD") != (args.profile == "compare"):
        raise ValueError("MELD requires ComParE. IEMOCAP requires an IS10 profile.")
    if not args.max_dialogues and (args.dataset == "IEMOCAP" or args.split == "test" or args.frozen):
        if not args.frozen:
            raise ValueError("full inference requires a frozen extractor receipt")
        authorize_generation(args.manifest, args.frozen)
    release = args.release.resolve()
    ffmpeg = args.ffmpeg.resolve()
    if not ffmpeg.is_file():
        raise FileNotFoundError(ffmpeg)
    frozen = check_frozen(args.frozen) if args.frozen else None
    if frozen:
        engine = commands_assets(release, ffmpeg)
        actual = engine["files"]
        expected = frozen["engine_files"]
        if actual != expected or args.profile != frozen["datasets"][args.dataset]["profile"]:
            raise ValueError("audio preprocessing assets or selected profile changed after freeze")
    rows = get_rows(args.manifest, args.dataset, args.split, args.max_dialogues)
    features = np.zeros((len(rows), PROFILES[args.profile][1]), dtype=np.float32)
    reasons, source_hashes = [], []
    fields = None
    start = time.monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audio-", dir=args.output.parent) as scratch:
        def extract(row):
            return measure_row(row, release, ffmpeg, args.profile, scratch)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (keys, vector, source_sha, reason) in enumerate(pool.map(extract, rows)):
                if keys:
                    if fields is not None and fields != keys:
                        raise ValueError(f"openSMILE field order changed at row {i}")
                    fields = keys
                    features[i] = vector
                reasons.append(reason)
                source_hashes.append(source_sha)
                if (i+1) % 500 == 0:
                    print(f"{args.dataset}/{args.split}/{args.profile}: {i+1}/{len(rows)}", flush=True)
    if fields is None:
        raise ValueError("all input utterances failed openSMILE preprocessing")
    names = np.asarray(fields)
    field_hash = hashlib.sha256("\n".join(fields).encode()).hexdigest()
    if frozen and field_hash != frozen["datasets"][args.dataset]["fields_sha256"]:
        raise ValueError("openSMILE columns changed after freeze")
    valid = np.asarray([not reason for reason in reasons], dtype=bool)
    key_dtype = np.int64 if args.dataset == "MELD" else str
    arrays = {
        "dialogue_id": np.asarray([r["dialogue_id"] for r in rows], dtype=key_dtype),
        "utterance_id": np.asarray([r["utterance_id"] for r in rows], dtype=key_dtype),
        "utterance_index": np.asarray([r["utterance_index"] for r in rows], dtype=np.int64),
        "features": features, "valid": valid, "missing_reason": np.asarray(reasons, dtype=str),
        "source_sha256": np.asarray(source_hashes), "column_names": names,
    }
    if args.dataset == "MELD" and args.split != "test":
        arrays["label"] = np.asarray([row["label"] if row.get("label") is not None else -1 for row in rows], dtype=np.int64)
    write_npz(args.output, **arrays)
    config_name = PROFILES[args.profile][0]
    meta = {
        "dataset": args.dataset, "split": args.split, "profile": args.profile,
        "smoke": bool(args.max_dialogues), "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest), "canonical_sha256": CANONICAL_HASH,
        "cache_sha256": sha256(args.output), "feature_fields_sha256": field_hash,
        "sample_rate": 16000, "channels": 1, "audio_unit": "existing sentence WAV or utterance MP4 first audio stream",
        "ffmpeg_sha256": sha256(ffmpeg), "open_smile_executable_sha256": sha256(release / "bin/SMILExtract"),
        "open_smile_config_sha256": sha256(release / "config/is09-13" / config_name),
        "rows": len(rows), "width": features.shape[1], "finite": bool(np.isfinite(features).all()),
        "missing": dict(Counter(reason for reason in reasons if reason)),
        "wall_seconds": time.monotonic()-start, "workers": args.workers,
    }
    write_json(args.output.with_suffix(".json"), meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def load_cache(path, split=None):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["cache_sha256"] != sha256(path) or meta["canonical_sha256"] != CANONICAL_HASH:
        raise ValueError(f"cache provenance mismatch: {path}")
    if split and meta["split"] != split:
        raise ValueError(f"expected {split} intermediate features, got {meta['split']}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    return arrays, meta


def align_cache(args):
    cache, meta = load_cache(args.cache)
    if meta["split"] == "test" or meta["smoke"]:
        raise ValueError("alignment command accepts full Train/Validation intermediate caches")
    rows = get_rows(args.manifest, meta["dataset"], meta["split"], 0)
    keys = list(zip(cache["dialogue_id"], cache["utterance_id"]))
    source = dict(zip(keys, range(len(keys))))
    if len(source) != len(keys) or len(rows) != len(keys):
        raise ValueError("duplicate or missing key in the intermediate cache")
    indices = np.asarray([source[(row["dialogue_id"], row["utterance_id"])] for row in rows])
    if len(np.unique(indices)) != len(indices):
        raise ValueError("shared manifest has duplicate keys")
    for i, row in zip(indices, rows):
        if row.get("audio_sha256") != (str(cache["source_sha256"][i]) or None):
            raise ValueError(f"canonical audio byte mismatch at {row['utterance_id']}")
        if "label" in cache:
            source_label = row["label"] if row.get("label") is not None else -1
            if cache["label"][i] != source_label:
                raise ValueError(f"canonical label changed at {row['utterance_id']}")
    reordered = {k: array if k == "column_names" else array[indices] for k, array in cache.items()}
    reordered["utterance_index"] = np.asarray([r["utterance_index"] for r in rows], dtype=np.int64)
    write_npz(args.output, **reordered)
    write_json(args.output.with_suffix(".json"), {
        **meta, "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest),
        "prior_cache_sha256": meta["cache_sha256"], "cache_sha256": sha256(args.output),
        "reordered_rows": int(np.count_nonzero(indices != np.arange(len(indices)))),
    })


def make_gru(tf):
    keras = tf.keras
    x = keras.Input(shape=(None, 1611), name="selected_functionals")
    valid = keras.Input(shape=(None,), dtype="bool", name="source_audio_present")

    def legacy_hard_sigmoid(values):
        # Keras 2.2 and 2.14 use slope 0.2. Keras 3 changes it to 1/6.
        return tf.clip_by_value(0.2 * values + 0.5, 0.0, 1.0)

    opts = dict(
        units=150, activation="tanh", recurrent_activation=legacy_hard_sigmoid, reset_after=False,
        return_sequences=True, zero_output_for_mask=False,
    )
    a = keras.layers.GRU(name="forward_utter", **opts)(x, mask=valid)
    b = keras.layers.GRU(go_backwards=True, name="backward_utter", **opts)(x, mask=valid)
    b = keras.layers.Lambda(lambda values: tf.reverse(values, axis=[1]), name="reverse_time")(b)
    embedding = keras.layers.Concatenate(name="utter")([a, b])
    scores = keras.layers.Dense(7, name="emotion")(embedding)
    model = keras.Model([x, valid], scores)
    encoder = keras.Model([x, valid], embedding)
    return model, encoder


def sequence(batch, coordinates, mean, scale):
    groups = np.split(np.arange(len(batch["dialogue_id"])), np.flatnonzero(
        batch["dialogue_id"][1:] != batch["dialogue_id"][:-1]) + 1)
    steps = max(map(len, groups))
    x = np.zeros((len(groups), steps, len(coordinates)), dtype=np.float32)
    valid = np.zeros((len(groups), steps), dtype=bool)
    y = np.full((len(groups), steps), -1, dtype=np.int64)
    for i, idx in enumerate(groups):
        existing = batch["valid"][idx]
        x[i, :len(idx)][existing] = (batch["features"][idx[existing]][:, coordinates] - mean) / scale
        valid[i, :len(idx)] = existing
        if "label" in batch:
            y[i, :len(idx)] = batch["label"][idx]
    return x, valid, y, groups


def load_prefit_selector(path, train_meta, n_train):
    receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (train_meta["smoke"] or receipt["kind"] != "vectorized_same_objective_train_only_selector_standby"
            or receipt["role"] != "train" or receipt["n_train_fit"] != n_train
            or receipt["canonical_sha256"] != CANONICAL_HASH
            or receipt["train_cache_sha256"] != train_meta["cache_sha256"]
            or receipt["feature_fields_sha256"] != train_meta["feature_fields_sha256"]
            or receipt["selector_sha256"] != sha256(path) or not receipt["success"]
            or not np.isfinite(receipt["objective"]) or not 0 <= receipt["max_abs_gradient"] <= 1e-3):
        raise ValueError("prefit selector has incompatible scope, inputs, or convergence evidence")
    with np.load(path, allow_pickle=False) as saved:
        coordinates = saved["coordinates"]
        mean = saved["train_mean"]
        scale = saved["train_scale"]
    if (coordinates.shape != (1611,) or not np.issubdtype(coordinates.dtype, np.integer)
            or not np.all(np.diff(coordinates) > 0) or not (0 <= coordinates[0] < coordinates[-1] < 6373)
            or mean.shape != coordinates.shape or scale.shape != coordinates.shape
            or mean.dtype != np.float32 or scale.dtype != np.float32
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("prefit selector arrays are invalid")
    return coordinates, mean, scale, receipt


def train_meld(args):
    # Import the framework only when fitting or applying the small MELD model.
    import sklearn
    import tensorflow as tf
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    started = time.monotonic()
    train, train_meta = load_cache(args.train, "train")
    dev, dev_meta = load_cache(args.validation, "validation")
    for rec in (train_meta, dev_meta):
        if rec["dataset"] != "MELD" or rec["profile"] != "compare" or rec["smoke"] != args.smoke:
            raise ValueError("MELD fitting needs matched ComParE train and validation caches")
    fields_hash = train_meta["feature_fields_sha256"]
    if fields_hash != dev_meta["feature_fields_sha256"] or not np.array_equal(train["column_names"], dev["column_names"]):
        raise ValueError("Train and Validation use different ComParE fields")
    if set(train["dialogue_id"]) & set(dev["dialogue_id"]):
        raise ValueError("Train and Validation overlap")
    supervised = train["valid"] & (train["label"] >= 0)
    n_classes = len(np.unique(train["label"][supervised]))
    if n_classes < 2 or (not args.smoke and n_classes != 7):
        raise ValueError("insufficient classes in labeled Train features")
    if any(np.any((b["label"] < -1) | (b["label"] > 6)) for b in (train, dev)):
        raise ValueError("MELD labels out of range")
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    prefit = None
    if args.selector:
        coordinates, mean, scale, prefit = load_prefit_selector(args.selector, train_meta, int(supervised.sum()))
        dual, n_iter = False, prefit["iterations"]
        print(f"verified prefit primal selector {prefit['selector_sha256']}", flush=True)
    else:
        scaler = StandardScaler().fit(train["features"][train["valid"]])
        # Solve the same squared-hinge objective using the primal when samples outnumber fields.
        dual = int(supervised.sum()) < train["features"].shape[1]
        ranker = LinearSVC(C=0.01, penalty="l2", loss="squared_hinge", dual=dual, random_state=SEED, max_iter=5000)
        print(f"fit LinearSVC (dual={dual}) on {supervised.sum()} Train utterances", flush=True)
        ranker.fit(scaler.transform(train["features"][supervised]), train["label"][supervised])
        strength = np.linalg.norm(ranker.coef_, axis=0)
        ranked = np.lexsort((np.arange(len(strength)), -strength))
        coordinates = np.sort(ranked[:1611])
        mean = scaler.mean_[coordinates].astype(np.float32)
        scale = scaler.scale_[coordinates].astype(np.float32)
        n_iter = int(ranker.n_iter_)
    n_fields = train["features"].shape[1]
    print(f"selected 1611 fields from {n_fields} in {time.monotonic()-started:.2f}s", flush=True)
    x, m, y, _ = sequence(train, coordinates, mean, scale)
    xv, mv, yv, _ = sequence(dev, coordinates, mean, scale)
    train_weights = m & (y >= 0)
    eval_weights = mv & (yv >= 0)
    if not eval_weights.any():
        raise ValueError("no labeled Validation utterances")
    model, encoder = make_gru(tf)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), jit_compile=False)
    rand = np.random.default_rng(SEED)
    best, best_epoch, params, history = -1.0, None, None, []
    for epoch in range(args.epochs):
        order = rand.permutation(len(x))
        losses = []
        for batch in np.array_split(order, np.ceil(len(order) / args.batch_size).astype(int)):
            loss = model.train_on_batch([x[batch], m[batch]], np.maximum(y[batch], 0),
                                        sample_weight=train_weights[batch].astype(np.float32))
            losses.append(float(loss))
        predictions = []
        for i in range(0, len(xv), args.batch_size):
            predictions.append(model([xv[i:i+args.batch_size], mv[i:i+args.batch_size]], training=False).numpy().argmax(axis=-1))
        observed = np.concatenate(predictions)[eval_weights]
        score = float(f1_score(yv[eval_weights], observed, average="weighted", zero_division=0))
        row = {"epoch": epoch+1, "training_loss": float(np.mean(losses)), "validation_weighted_f1": score,
               "wall_seconds": time.monotonic()-started}
        if not np.isfinite(row["training_loss"]):
            raise ValueError("nonfinite fit loss")
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best, best_epoch, params = score, epoch+1, encoder.get_weights()
    arrays = {"coordinates": coordinates, "train_mean": mean, "train_scale": scale,
              **{f"w_{i}": w for i, w in enumerate(params)}}
    write_npz(args.output, **arrays)
    write_json(args.output.with_suffix(".json"), {
        "kind": "new_train_only_selector_and_meld_bigru", "dataset": "MELD",
        "canonical_sha256": CANONICAL_HASH, "weight_sha256": sha256(args.output),
        "train_cache_sha256": train_meta["cache_sha256"], "validation_cache_sha256": dev_meta["cache_sha256"],
        "feature_fields_sha256": fields_hash, "used_official_hdf5_weights": False,
        "smoke": args.smoke, "standard_scaler_fit_role": "train",
        "svm_fit_role": "train", "selector_rank": "L2 norm across one-vs-rest LinearSVC coefficients",
        "C": 0.01, "svm_dual": dual, "svm_n_iter": n_iter,
        "prefit_selector": prefit,
        "prefit_selector_receipt_sha256": sha256(args.selector.with_suffix(".json")) if args.selector else None,
        "selected": 1611, "output": 300, "seed": SEED,
        "batch_size": args.batch_size, "epoch_limit": args.epochs, "selected_epoch": best_epoch,
        "selection": "Validation weighted F1 with earliest tie", "history": history,
        "tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", None),
        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "masked_policy": "directional carry with reverse to original time",
        "recurrent_activation": "clip(0.2*x + 0.5, 0, 1)",
        "hostname": socket.gethostname(), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_count": len(gpus), "pipeline_sha256": sha256(Path(__file__)),
        "n_train_fit": int(supervised.sum()), "n_validation_selection": int(eval_weights.sum()),
    })


def freeze(args):
    engine = json.loads(args.engine.read_text())
    iem_cache, iem = load_cache(args.iemocap, "validation")
    if iem["dataset"] != "IEMOCAP" or iem["profile"] != "is10" or iem_cache["features"].shape[1] != 1582:
        raise ValueError("freeze must use the selected standard IS10 validation audit")
    meld = json.loads(args.meld_weights.with_suffix(".json").read_text())
    if (meld["kind"] != "new_train_only_selector_and_meld_bigru" or meld["smoke"]
            or meld["weight_sha256"] != sha256(args.meld_weights)
            or meld["canonical_sha256"] != CANONICAL_HASH):
        raise ValueError("cannot freeze a smoke or incompatible MELD checkpoint")
    if any(sha256(path) != digest for path, digest in engine["files"].items()):
        raise ValueError("audio engine files changed before freeze")
    engines = {Path(path).name: digest for path, digest in engine["files"].items()}
    binary_keys = [key for key in engines if key.startswith("ffmpeg")]
    if len(binary_keys) != 1:
        raise ValueError("exactly one FFmpeg executable is required")
    common = {"ffmpeg_sha256": engines[binary_keys[0]], "open_smile_executable_sha256": engines["SMILExtract"]}
    recipes = {profile: {**common, "open_smile_config_sha256": engines[PROFILES[profile][0]]}
               for profile in ("is10", "compare")}
    if any(iem[name] != digest for name, digest in recipes["is10"].items()):
        raise ValueError("standard IS10 verification used different assets")
    write_json(args.output, {
        "kind": "lyx_audio_reconstruction_frozen_v1", "canonical_sha256": CANONICAL_HASH,
        "pipeline_sha256": sha256(Path(__file__)), "engine_files": engine["files"],
        "engine_receipt_sha256": sha256(args.engine),
        "datasets": {
            "IEMOCAP": {"profile": "is10", "fields_sha256": iem["feature_fields_sha256"],
                        "engine_sha256": recipes["is10"],
                        "validation_cache_sha256": iem["cache_sha256"]},
            "MELD": {"profile": "compare", "fields_sha256": meld["feature_fields_sha256"],
                     "engine_sha256": recipes["compare"],
                     "weights_sha256": meld["weight_sha256"],
                     "fit_receipt_sha256": sha256(args.meld_weights.with_suffix(".json"))},
        },
    })


def verify_export_rows(cache, meta, manifest):
    rows = get_rows(manifest, meta["dataset"], meta["split"], 0)
    for key in ("dialogue_id", "utterance_id", "utterance_index"):
        if cache[key].tolist() != [row[key] for row in rows]:
            raise ValueError(f"cached audio {key} differs from the approved raw manifest")
    if cache["source_sha256"].tolist() != [row.get("audio_sha256") or "" for row in rows]:
        raise ValueError("cached audio source SHA-256 differs from the approved raw manifest")
    if meta["split"] == "test" and "label" in cache:
        raise ValueError("Test intermediate audio contains labels")


def export(args):
    started = time.monotonic()
    cache, meta = load_cache(args.cache)
    export_manifest = args.input_manifest or Path(meta["manifest"])
    if not meta["smoke"] or meta["split"] == "test":
        if args.frozen is None:
            raise ValueError("full audio export requires a frozen extractor receipt")
        authorize_generation(export_manifest, args.frozen)
        verify_export_rows(cache, meta, export_manifest)
    frozen = check_frozen(args.frozen) if args.frozen else None
    fields_hash = meta["feature_fields_sha256"]
    if frozen:
        recipe = frozen["datasets"][meta["dataset"]]
        if (recipe["fields_sha256"] != fields_hash or recipe["profile"] != meta["profile"]
                or any(meta[name] != digest for name, digest in recipe["engine_sha256"].items())):
            raise ValueError("cache disagrees with frozen audio recipe")
    weight_hash = None
    if meta["dataset"] == "MELD":
        import tensorflow as tf

        if not args.weights:
            raise ValueError("MELD ComParE cache requires the new fitted GRU")
        receipt = json.loads(args.weights.with_suffix(".json").read_text())
        weight_hash = sha256(args.weights)
        if frozen and weight_hash != recipe["weights_sha256"]:
            raise ValueError("MELD readout weights changed after freeze")
        if (receipt["kind"] != "new_train_only_selector_and_meld_bigru"
                or receipt["weight_sha256"] != weight_hash
                or receipt["feature_fields_sha256"] != fields_hash
                or (receipt["smoke"] and not meta["smoke"])):
            raise ValueError("MELD weights are incompatible with the cache")
        _, model = make_gru(tf)
        with np.load(args.weights, allow_pickle=False) as weights:
            model.set_weights([weights[f"w_{i}"] for i in range(len(model.weights))])
            x, mask, _, groups = sequence(cache, weights["coordinates"], weights["train_mean"], weights["train_scale"])
        output = np.zeros((len(cache["features"]), 300), dtype=np.float32)
        for i in range(0, len(groups), args.batch_size):
            batch = model([x[i:i+args.batch_size], mask[i:i+args.batch_size]], training=False).numpy()
            for dialogue_rows, embedding in zip(groups[i:i+args.batch_size], batch):
                output[dialogue_rows] = embedding[:len(dialogue_rows)]
        output[~cache["valid"]] = 0.0
    else:
        output = cache["features"]
    if not np.isfinite(output).all():
        raise ValueError("nonfinite exported features")
    ids = ("dialogue_id", "utterance_id", "utterance_index", "valid", "missing_reason", "source_sha256")
    arrays = {"features": output, **{name: cache[name] for name in ids}}
    repeat_meta = {}
    if args.repeat_against:
        if not meta["smoke"]:
            raise ValueError("independent smoke repeat evidence requires smoke input")
        with np.load(args.repeat_against, allow_pickle=False) as repeat:
            if set(repeat.files) != set(arrays) or any(not np.array_equal(arrays[key], repeat[key]) for key in arrays):
                raise ValueError("independent raw-media repeat produced different audio features")
        repeat_meta = {"repeated_array_equal": True, "repeat_output_sha256": sha256(args.repeat_against)}
    write_npz(args.output, **arrays)
    export_meta = {
        **meta, **repeat_meta, "feature_width": output.shape[1], "dtype": str(output.dtype),
        "cache_manifest": meta["manifest"], "cache_manifest_sha256": meta["manifest_sha256"],
        "manifest": str(export_manifest), "manifest_sha256": sha256(export_manifest),
        "audio_freeze_sha256": sha256(args.frozen) if args.frozen else None,
        "output_sha256": sha256(args.output), "weights_sha256": weight_hash,
        "inference_wall_seconds": time.monotonic()-started,
        "missing_policy": (
            "carry directional context internally; export zero with valid false and missing reason"
            if meta["dataset"] == "MELD" else "zero sentinel and valid false for explicitly logged missing sources"
        ),
    }
    write_json(args.output.with_suffix(".json"), export_meta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    record = commands.add_parser("assets")
    record.add_argument("--release", type=Path, default=ASSETS / RELEASE_NAME)
    record.add_argument("--ffmpeg", type=Path, required=True)
    record.add_argument("--output", type=Path, required=True)
    cache = commands.add_parser("cache")
    cache.add_argument("--release", type=Path, default=ASSETS / RELEASE_NAME)
    cache.add_argument("--ffmpeg", type=Path, required=True)
    cache.add_argument("--manifest", type=Path, required=True)
    cache.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
    cache.add_argument("--split", choices=("train", "validation", "test"), required=True)
    cache.add_argument("--profile", choices=PROFILES, required=True)
    cache.add_argument("--max-dialogues", type=int, default=0)
    cache.add_argument("--workers", type=int, default=8)
    cache.add_argument("--frozen", type=Path)
    cache.add_argument("--output", type=Path, required=True)
    align = commands.add_parser("align-cache")
    align.add_argument("--cache", type=Path, required=True)
    align.add_argument("--manifest", type=Path, required=True)
    align.add_argument("--output", type=Path, required=True)
    fit = commands.add_parser("fit-meld")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--validation", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--smoke", action="store_true")
    fit.add_argument("--selector", type=Path, help="reuse a converged train-only primal selector checkpoint")
    lock = commands.add_parser("freeze")
    lock.add_argument("--iemocap", type=Path, required=True)
    lock.add_argument("--engine", type=Path, required=True)
    lock.add_argument("--meld-weights", type=Path, required=True)
    lock.add_argument("--output", type=Path, required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("--cache", type=Path, required=True)
    export_parser.add_argument("--weights", type=Path)
    export_parser.add_argument("--frozen", type=Path)
    export_parser.add_argument("--input-manifest", type=Path)
    export_parser.add_argument("--repeat-against", type=Path)
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.add_argument("--batch-size", type=int, default=16)
    args = cli.parse_args()
    if args.command == "assets":
        write_json(args.output, commands_assets(args.release.resolve(), args.ffmpeg))
    elif args.command == "cache":
        collect(args)
    elif args.command == "align-cache":
        align_cache(args)
    elif args.command == "fit-meld":
        train_meld(args)
    elif args.command == "freeze":
        freeze(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
