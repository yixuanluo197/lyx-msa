"""Re-extract actor-aware frozen DenseFace observations on keyed media."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np

from extractor_reconstruction_v2.full_generation.store import open_job, read_json, sha256, write_json


REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
MELD_RAW_PYTHON = REPO / "features_reconstructed/assets/visual/venv/bin/python"


def package(crops):
    parts, reasons = zip(*(crop[:2] for crop in crops), strict=True)
    offsets = np.r_[0, np.cumsum([len(part) for part in parts], dtype=np.int64)]
    return np.concatenate(parts), offsets, np.asarray(reasons, dtype=str)


def encode_crops(crops, forward):
    frames, offsets, reasons = package(crops)
    valid = reasons == ""
    if not np.array_equal(valid, np.diff(offsets) > 0):
        raise ValueError("Visual validity and accepted crop counts differ")
    features = forward(frames, offsets)
    if (features.shape != (len(crops), 342) or features.dtype != np.float32 or not np.isfinite(features).all()
            or not np.array_equal(np.any(features != 0, axis=1), valid)):
        raise ValueError("Expected finite native 342-dimensional features with explicit missing observations")
    return features, valid, reasons


def _iemocap_crops(rows, overrides):
    import torch

    from audio_visual_reconstruction import denseface, iemocap_visual
    from .audio import IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA, check_release, locked_audio

    release = check_release(IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA)
    lane = release["lanes"]["IEMOCAP/visual"]
    weight = locked_audio.locked_asset(lane["weights"], denseface.CHECKPOINT_SHA256)
    locked_audio.locked_asset(lane["source"])
    receipt = read_json(locked_audio.locked_asset(lane["validation_receipt"]))
    frozen = receipt["encoder"]
    if (frozen["torch"] != str(torch.__version__) or frozen["device"] != "cuda:0"
            or frozen["shared_encoder_source_sha256"] != sha256(denseface.__file__) or not torch.cuda.is_available()):
        raise ValueError("IEMOCAP visual smoke must use the signed Titan XP visual environment")
    reference, hashes = iemocap_visual.load_reference(iemocap_visual.FFMPEG, iemocap_visual.DETECTOR)
    if hashes != receipt["front_end_sha256"]:
        raise ValueError("IEMOCAP face tracking assets differ from the frozen lane")
    for source, digest in {(row["video_path"], row["video_sha256"]) for row in rows}:
        if source:
            iemocap_visual.require_sha(source, digest)
    initializer = (iemocap_visual.FFMPEG, iemocap_visual.DETECTOR, iemocap_visual.SITE, reference)
    requested = [*rows, *(overrides[i] for i in sorted(overrides))]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn"),
                             initializer=iemocap_visual.initialize, initargs=initializer) as pool:
        crops = list(pool.map(iemocap_visual.prepare_crops, requested, [row["video_path"] for row in requested]))
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    encoder = denseface.Encoder.load(weight, denseface.CHECKPOINT_SHA256, "cuda:0", frozen["frame_batch_size"])
    if torch.cuda.get_device_name(encoder.device) != frozen["device_name"]:
        raise ValueError("IEMOCAP visual device differs from the frozen device family")
    from audio_visual_reconstruction.meld_visual import pool_embeddings

    return crops[:len(rows)], crops[len(rows):], lambda frames, offsets: pool_embeddings(encoder, frames, offsets), {
        "encoder_sha256": denseface.CHECKPOINT_SHA256, "front_end_sha256": hashes, "device": "cuda:0",
        "frame_batch_size": frozen["frame_batch_size"]}


def _meld_worker(request, output):
    import cv2
    import imageio_ffmpeg

    from extractor_reconstruction_v2.full_generation.meld_visual import raw

    if (cv2.__version__, np.__version__, imageio_ffmpeg.__version__) != ("4.12.0", "2.2.6", "0.6.0"):
        raise ValueError("Use the frozen raw speaker-matching environment")
    payload = read_json(request)
    paths, assets = raw.assets()
    rows, patched = payload["rows"], payload["patched"]
    raw.start_worker(paths, rows, payload["role"])
    results = [raw.process(row) for row in rows]
    if patched:
        raw.start_worker(paths, patched, payload["role"])
        results.extend(raw.process(row) for row in patched)
    frames, offsets, reasons = package(results)
    with output.open("xb") as stream:
        np.savez(stream, gray=frames, offsets=offsets, reasons=reasons)


def _meld_crops(rows, overrides, raw_python):
    import torch

    from extractor_reconstruction_v2.full_generation.meld_visual import embeddings as frozen
    from .audio import check_release

    release = check_release(REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json", "ccee80b")
    shard = release["shards"][f"MELD/visual/{rows[0]['split']}"]
    receipt_path = RUNTIME / shard["receipt"]
    if sha256(receipt_path) != shard["receipt_sha256"]:
        raise ValueError("MELD visual reference receipt differs")
    receipt = read_json(receipt_path)
    execution = receipt["execution"]
    paths, digests = frozen.checked_assets()
    if ((str(torch.__version__), np.__version__) != (execution["torch"], execution["numpy"])
            or digests != execution["frozen_assets"] or sha256(frozen.__file__) != execution["encoder_adapter_sha256"]):
        raise ValueError("MELD visual matcher, dependencies or encoder runtime differs")
    with TemporaryDirectory(prefix="meld-paired-crops-") as scratch:
        request, contracted = Path(scratch) / "clips.json", Path(scratch) / "crops.npz"
        write_json(request, {"role": rows[0]["split"],
                             "rows": [{k: row[k] for k in frozen.INPUT_FIELDS} for row in rows],
                             "patched": [{k: overrides[i][k] for k in frozen.INPUT_FIELDS} for i in sorted(overrides)]})
        subprocess.run([str(raw_python), "-B", "-m", "paired_inference.visual", "--raw-meld-worker",
                        str(request), str(contracted)], cwd=REPO, check=True, timeout=180)
        with np.load(contracted, allow_pickle=False) as archive:
            frames, offsets, reasons = (archive[key] for key in ("gray", "offsets", "reasons"))
    crops = [(frames[start:stop], reason, None)
             for start, stop, reason in zip(offsets[:-1], offsets[1:], reasons, strict=True)]
    if len(crops) != len(rows) + len(overrides):
        raise ValueError("Wrong frozen matcher crop roster")
    torch.set_num_threads(2)
    frozen.init_worker(paths["meld_visual_weights"], digests["meld_visual_weights"],
                       read_json(paths["meld_visual_config"])["gray_normalization"])
    return crops[:len(rows)], crops[len(rows):], lambda x, offsets: frozen.embed(frozen.MODEL, x, offsets, frozen.GRAY_CONFIG), {
        "encoder_sha256": digests["meld_visual_weights"], "front_end_sha256": digests, "device": "cpu",
        "frame_batch_size": frozen.FRAME_BATCH}


def extract_visual_pair(dataset, rows, overrides=None, raw_python=MELD_RAW_PYTHON):
    from .audio import image_or_audio_overrides, require_dialogue

    require_dialogue(dataset, rows)
    overrides = overrides or {}
    patched = image_or_audio_overrides(rows, overrides, "video")
    inputs = {i: patched[i] for i in sorted(overrides)}
    clean_crops, changed, forward, provenance = (
        _iemocap_crops(rows, inputs) if dataset == "IEMOCAP" else _meld_crops(rows, inputs, raw_python))
    clean = encode_crops(clean_crops, forward)
    alternate = tuple(values.copy() if values.dtype.kind != "U" else values.astype("U128") for values in clean)
    if inputs:
        # Visual embeddings are utterance-local. Leave non-target features and masks byte-identical.
        new = encode_crops(changed, forward)
        for target, values in zip(alternate, new, strict=True):
            target[list(inputs)] = values
    return clean, alternate, {**provenance, "row_indices_reextracted_for_corrupted": list(inputs),
                             "original_valid": int(clean[1].sum()), "corrupted_valid": int(alternate[1].sum())}


def visual_features(dataset, rows, overrides=None, *, raw_python=MELD_RAW_PYTHON):
    clean, alternate, _ = extract_visual_pair(dataset, rows, overrides, raw_python)
    return alternate if overrides else clean


def edit_clip(dataset, row, output, brightness_control=False):
    from audio_visual_reconstruction.iemocap_visual import FFMPEG

    source = Path(row["video_path"])
    if not source.is_file() or sha256(source) != row["video_sha256"] or output.exists():
        raise ValueError("Video edit requires an unchanged frozen source and an unused output path")
    if brightness_control and dataset != "MELD":
        raise ValueError("The separate brightness fixture is registered for MELD only")
    filter_expr = "eq=brightness=0.015" if brightness_control else "gblur=sigma=1"
    if dataset == "IEMOCAP":
        start, end = row["media_start_seconds"], row["media_end_seconds"]
        filter_expr += f":enable='between(t,{start},{end})'"
    command = [str(FFMPEG), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
               "-filter_threads", "1", "-i", str(source), "-map", "0:v:0", "-vf", filter_expr,
               "-map", "0:a?", "-c:a", "pcm_f32le" if brightness_control else "copy",
               "-c:v", "ffv1", "-threads:v", "1", "-fps_mode", "passthrough",
               str(output)]
    subprocess.run(command, check=True, timeout=180)
    proof = {}
    if dataset == "MELD":
        from hashlib import sha256 as digest

        original, changed = [subprocess.check_output([str(FFMPEG), "-v", "error", "-threads", "1", "-i", str(path),
                             "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"], timeout=30)
                             for path in (source, output)]
        proof = {"clean_audio_decoded_pcm_sha256": digest(original).hexdigest(),
                 "corrupted_audio_decoded_pcm_sha256": digest(changed).hexdigest(),
                 "decoded_audio_equal": original == changed,
                 "decoded_pcm_bytes": [len(original), len(changed)]}
        if brightness_control and not proof["decoded_audio_equal"]:
            raise ValueError("Brightness control modified decoded audio")
    return sha256(output), proof


def run_pilot(dataset, output, raw_python, brightness_control):
    from .audio import PILOT, save_pair

    dialogue, index = PILOT[dataset]
    rows = [row for row in open_job(RUNTIME, dataset, "visual", "validation") if row["dialogue_id"] == dialogue]
    output.mkdir(parents=True, exist_ok=True)
    target = rows[index]
    mod = output / ("video_brightness_0015.mkv" if brightness_control else "video_blur_sigma_1.mkv")
    mutant_sha, media_qc = edit_clip(dataset, target, mod, brightness_control)
    clean, corrupt, evidence = extract_visual_pair(dataset, rows, {index: (mod, mutant_sha)}, raw_python)
    path = output / "visual.npz"
    save_pair(path, rows, clean, corrupt)
    write_json(path.with_suffix(".json"), {
        **evidence, "role": "validation", "dialogue_id": dialogue, "target_source_index": index,
        "target_utterance_id": target["utterance_id"],
        "transform": "video_brightness" if brightness_control else "gaussian_video_blur",
        "parameters": {**({"brightness": 0.015} if brightness_control else {"sigma": 1}), "encoding": "FFV1",
                       "audio_codec": "pcm_f32le" if brightness_control else "copy",
                       "scope": "target time bounds only" if dataset == "IEMOCAP" else "target clip"},
        "media_qc": media_qc,
        "clean_source_sha256": target["video_sha256"], "corrupted_source_sha256": mutant_sha,
        "corrupted_media_name": mod.name, "feature_archive_sha256": sha256(path),
        "target_valid_on_both_sides": bool(clean[1][index] and corrupt[1][index]),
        "target_changed_at_feature_level": not np.array_equal(clean[0][index], corrupt[0][index]),
    })
    if not clean[1][index] or not corrupt[1][index] or np.array_equal(clean[0][index], corrupt[0][index]):
        raise ValueError("The fixed video edit did not leave two observed changed features")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw-meld-worker", nargs=2, type=Path)
    parser.add_argument("--dataset", choices=("IEMOCAP", "MELD"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--brightness-control", action="store_true")
    parser.add_argument("--meld-raw-python", type=Path, default=MELD_RAW_PYTHON)
    args = parser.parse_args()
    if args.raw_meld_worker:
        _meld_worker(*args.raw_meld_worker)
    elif args.dataset and args.out:
        run_pilot(args.dataset, args.out, args.meld_raw_python, args.brightness_control)
    else:
        parser.error("--dataset and --out are required for the Validation smoke")


if __name__ == "__main__":
    main()
