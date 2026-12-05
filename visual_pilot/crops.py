"""Reproduce signed Validation face crops and encode fixed-frame pixel perturbations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256 as hash_bytes
from multiprocessing import get_context
from pathlib import Path
import subprocess

import numpy as np

from audio_pilot.assets import seed_for
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json
from text_adjective_masking_pilot.assets import open_validation, row_key

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
REPORTS = REPO / "reports/visual_pilot"
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
PARENT = "7c178d65f4bc5b7e4372b7d1139cb34133ac4153"
MELD_RAW_PYTHON = REPO / "features_reconstructed/assets/visual/venv/bin/python"
SOURCE_KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
QUOTA = 50
SELECTION_SEED = 20261203
PIXEL_SHAPE = (64, 64)
WIDTH = 342
MELD_MATCHER = None


def _assert_parent():
    subprocess.run(["git", "merge-base", "--is-ancestor", PARENT, "HEAD"], cwd=REPO, check=True)


def balance_roster(rows, dataset):
    """Round-robin known classes, preferring less-represented dialogues."""
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    for label, pool in by_label.items():
        pool.sort(key=lambda row: seed_for(SELECTION_SEED, dataset, label, *row_key(row)))
    selected, seen = [], Counter()
    while len(selected) < QUOTA and any(by_label.values()):
        for label in sorted(by_label):
            items = by_label[label]
            if items and len(selected) < QUOTA:
                i = min(range(len(items)), key=lambda j: seen[items[j]["dialogue_id"]])
                chosen = items.pop(i)
                selected.append(chosen)
                seen[chosen["dialogue_id"]] += 1
    if len(selected) != QUOTA:
        raise ValueError("Fewer than 50 eligible frozen Validation utterances")
    return selected


def signed_roster(dataset):
    from audio_visual_reconstruction import downstream_data as graph

    groups, provenance = open_validation()
    data = groups[dataset]
    rows = data["canonical_rows"]
    if any(row["dataset"] != dataset or row["split"] != "validation" for row in rows):
        raise ValueError("This visual Pilot only accepts Canonical Validation rows")
    alignment_sha, aligned = graph.read_manifest(Path(data["group"]["aligned"]))
    spec = aligned["sources"][f"{dataset}/visual"]["validation"]
    with np.load(graph.matches(spec), allow_pickle=False) as published:
        key_index = SOURCE_KEYS[-1] if SOURCE_KEYS[-1] in published else "utterance_index"
        match_keys = (*SOURCE_KEYS[:2], key_index)
        frozen = dict(zip(zip(*(published[k].tolist() for k in match_keys), strict=True),
                          zip(published["input_sha256"].tolist(), published["valid"].tolist(),
                              published["features"], strict=True), strict=True))
    media_keys = [tuple(row[k] for k in match_keys) for row in rows]
    if len(frozen) != len(media_keys) or set(frozen) != set(media_keys):
        raise ValueError("Frozen visual shard does not join the complete Validation roster")
    graph_rows = {}
    for item in data["items"]:
        for k, valid, features in zip(
            zip([item["dialogue_id"]] * len(item["utterance_ids"]), item["utterance_ids"],
                item["utterance_indices"], strict=True),
            item["valid"]["visual"].numpy().tolist(), item["features"]["visual"].numpy(), strict=True,
        ):
            if k in graph_rows:
                raise ValueError("Duplicate graph row identity")
            graph_rows[k] = (valid, features)
    candidates, counts = [], Counter()
    for row, key in zip(rows, media_keys, strict=True):
        video_sha, raw_valid, raw_features = frozen[key]
        valid, clean = graph_rows[row_key(row)]
        if video_sha != (row["video_sha256"] or "") or (valid and (not raw_valid or not np.array_equal(clean, raw_features))):
            raise ValueError("Original media or visual feature differs from signed graph input")
        counts["frozen_raw_visual_observed"] += int(raw_valid)
        counts["downstream_common_visual_observed"] += int(valid)
        if valid and row["label"] is not None and row["video_path"]:
            candidates.append(row)
    selected = balance_roster(candidates, dataset)
    rows_for_archive = []
    references = []
    for i, row in enumerate(selected, 1):
        fields = ("dataset", "split", *SOURCE_KEYS, "utterance_index", "speaker", "label", "source_emotion",
                  "video_path", "video_sha256", "media_start_seconds", "media_end_seconds")
        rows_for_archive.append(dict(case_id=f"{dataset.lower()}-{i:03d}", **{field: row[field] for field in fields}))
        references.append(graph_rows[row_key(row)][1])
    proof = {
        "dataset": dataset, "role": "validation", "test_inputs_opened": False, "parent_revision": PARENT,
        "selection_seed": SELECTION_SEED, "selection_method": "Round-robin labels and least-used dialogues on known, common-valid historical observations",
        "canonical_validation_rows": len(rows), "canonical_known_labels": sum(row["label"] is not None for row in rows),
        **counts, "eligible_known_common_valid": len(candidates), "selected_utterances": len(selected),
        "selected_dialogues": len({row["dialogue_id"] for row in selected}),
        "selected_classes": dict(sorted(Counter(row["source_emotion"] for row in selected).items())),
        "rebuilt_validation_visual_sha256": spec["sha256"], "frozen_alignment_sha256": alignment_sha,
        "canonical_sha256": provenance["canonical_split_sha256"],
        "signed_train_validation_roster_sha256": provenance["raw_roster_sha256"],
        "e1_parameters_sha256": provenance["e1_parameters_sha256"],
    }
    return rows_for_archive, np.stack(references), proof


class _RecordingTracker:
    """Record the exact track used by the existing IEMOCAP crop function."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.last = None

    def track_clip(self, *args):
        self.last = self.pipeline.track_clip(*args)
        return self.last

    def crop_frame(self, *args, **kwargs):
        return self.pipeline.crop_frame(*args, **kwargs)


def iem_initialize(ffmpeg, detector, site, reference):
    from audio_visual_reconstruction import iemocap_visual

    iemocap_visual.initialize(ffmpeg, detector, site, reference)
    iemocap_visual._WORKER["pipeline"] = _RecordingTracker(iemocap_visual._WORKER["pipeline"])


def iem_crop(row):
    from audio_visual_reconstruction import iemocap_visual

    worker = iemocap_visual._WORKER
    recorder = worker["pipeline"]
    recorder.last = None
    pixels, missing, stats = iemocap_visual.prepare_crops(row, row["video_path"])
    direct = [item for item in (recorder.last or {}).get("frames", ()) if item["frame_state"] == "direct"]
    if len(pixels) != len(direct) or len(pixels) != stats["direct"]:
        raise ValueError("IEMOCAP recorded indices differ from frozen direct crop selection")
    track = (recorder.last or {})
    return pixels, {
        "case_id": row["case_id"], "speaker": row["speaker"], "missing_reason": missing,
        "frame_indices": [item["frame_index"] for item in direct], "sampled_frames": stats["sampled"],
        "fps": worker["reference"]["video"]["fps"], "actor_panel": track.get("crop_xyxy"),
        "accepted_track_digest": _sha_json(direct), "video_sha256": row["video_sha256"],
    }


def _sha_json(value):
    import json

    return hash_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def meld_initialize(paths, rows):
    global MELD_MATCHER
    from extractor_reconstruction_v2.full_generation.meld_visual import raw

    raw.start_worker(paths, rows, "validation")
    MELD_MATCHER = raw.MATCHER


def meld_crop(row):
    projected, case_id = row
    selected, receipt = MELD_MATCHER.selected_faces(projected)
    indices = receipt["selected_relative_frame_indices"]
    if receipt["speaker"] != projected["speaker"] or receipt["video_sha256"] != projected["video_sha256"]:
        raise ValueError("MELD selected speaker or original video changed at the frozen matcher")
    if len(indices) != len(selected):
        raise ValueError("MELD selected indices differ from frozen crop count")
    return (np.stack(selected) if selected else np.empty((0, *PIXEL_SHAPE), dtype=np.uint8), {
        "case_id": case_id, "speaker": receipt["speaker"], "missing_reason": receipt["missing_reason"],
        "frame_indices": indices, "sampled_frames": receipt["sampled_frames"],
        "fps": MELD_MATCHER._matcher.evidence.video["fps"],
        "accepted_tracks_digest": _sha_json(receipt["speaker_track_evidence"]),
        "speaker_match": receipt["speaker_match"], "video_sha256": receipt["video_sha256"],
    })


def _collect(pool, function, jobs):
    """Run two independent Clean repetitions without touching edited inputs."""
    repeated_slots = (0, len(jobs) - 1)
    result = list(pool.map(function, [*jobs, *(jobs[i] for i in repeated_slots)]))
    for i, (gray, evidence) in zip(repeated_slots, result[len(jobs):], strict=True):
        first_gray, first_evidence = result[i]
        if evidence != first_evidence or not np.array_equal(gray, first_gray):
            raise ValueError("Clean repeated crop replay changed pixels or identity evidence")
    return result[:len(jobs)]


def _verify_video_bytes(rows):
    for path, expected in {(row["video_path"], row["video_sha256"]) for row in rows}:
        if not path or not expected or sha256(path) != expected:
            raise ValueError("Signed media missing or different")


def extract_iemocap(rows, workers):
    from audio_visual_reconstruction import iemocap_visual as frozen

    reference, digests = frozen.load_reference(frozen.FFMPEG, frozen.DETECTOR)
    _verify_video_bytes(rows)
    arguments = (frozen.FFMPEG, frozen.DETECTOR, frozen.SITE, reference)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=iem_initialize, initargs=arguments) as pool:
        result = _collect(pool, iem_crop, rows)
    return result, {"frontend_sha256": digests, "tracker_adapter_sha256": sha256(frozen.__file__),
                    "raw_opencv": "4.12.0"}


def raw_meld(request, output, workers):
    import cv2
    import imageio_ffmpeg

    from extractor_reconstruction_v2.full_generation.meld_visual import raw

    versions = (cv2.__version__, np.__version__, imageio_ffmpeg.__version__)
    if versions != ("4.12.0", "2.2.6", "0.6.0"):
        raise ValueError("MELD requires its registered raw media front-end environment")
    payload = read_json(request)
    rows = payload["rows"]
    if any(row["dataset"] != "MELD" or row["split"] != "validation" for row in rows):
        raise ValueError("Raw worker accepts Canonical Validation only")
    _verify_video_bytes(rows)
    paths, digests = raw.assets()
    projected = [{key: row[key] for key in raw.INPUT_FIELDS} for row in rows]
    # The frozen matcher validates speaker, time span and original MP4 bytes per row.
    jobs = [(row, requested["case_id"]) for row, requested in zip(projected, rows, strict=True)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                             initializer=meld_initialize, initargs=(paths, projected)) as pool:
        result = _collect(pool, meld_crop, jobs)
    pack_crop_result(payload, result, {"frontend_sha256": digests, "raw_opencv": versions[0],
                                       "raw_numpy": versions[1], "raw_imageio_ffmpeg": versions[2]}, output)


def pack_crop_result(request, result, frontend, output):
    rows = request["rows"]
    pixels, evidence = zip(*result, strict=True)
    offsets = np.r_[0, np.cumsum([len(x) for x in pixels], dtype=np.int64)]
    for row, crop, track in zip(rows, pixels, evidence, strict=True):
        indices = np.asarray(track["frame_indices"], dtype=np.int64)
        if (crop.dtype != np.uint8 or crop.shape != (len(indices), *PIXEL_SHAPE)
                or len(crop) == 0 or track["missing_reason"] or track["case_id"] != row["case_id"]
                or track["speaker"] != row["speaker"] or track["video_sha256"] != row["video_sha256"]
                or np.any(indices < 0) or np.any(indices >= track["sampled_frames"])
                or np.any(np.diff(indices) <= 0)):
            raise ValueError(f"Clean Visual QC failed for {row['case_id']}; frozen thresholds remain in force")
    # FFmpeg samples a constant-rate grid starting at zero after seeking to the signed clip bound.
    # These are decoded frame-grid timestamps in the source media timebase, not codec-native PTS.
    times = np.concatenate([(row["media_start_seconds"] or 0.) + np.asarray(item["frame_indices"]) / item["fps"]
                            for row, item in zip(rows, evidence, strict=True)])
    gray = np.concatenate(pixels)
    save_npz(output, **{k: np.asarray([row[k] for row in rows])
                        for k in (*SOURCE_KEYS, "case_id", "speaker", "label", "video_sha256")},
             offsets=offsets, gray=gray, frame_times_s=times,
             frame_indices=np.concatenate([item["frame_indices"] for item in evidence]).astype(np.int64))
    write_json(output.with_suffix(".json"), {
        "dataset": rows[0]["dataset"], "role": "validation", "test_inputs_opened": False,
        "archive_sha256": sha256(output), "rows": len(rows), "frames": len(gray),
        "tracking_evidence": list(evidence), "clean_crop_repeat_bitwise_equal": True,
        "timestamp_definition": "Signed media start (whole clips start at zero) + decoded fixed-rate index / fps",
        **frontend,
    })


def save_npz(path, **arrays):
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def protected_stage(stage):
    output = stage.resolve()
    if output != LOCAL and LOCAL not in output.parents:
        raise ValueError("Private visual outputs must be inside visual_pilot/local")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    return output


def extract(dataset, stage, workers):
    rows, references, proof = signed_roster(dataset)
    request = {"dataset": dataset, "role": "validation", "rows": rows}
    request_path = stage / f"{dataset}_crops_request.json"
    output = stage / f"{dataset}_crops.npz"
    save_npz(stage / f"{dataset}_reference.npz", clean_reference=references,
             **{k: np.asarray([row[k] for row in rows]) for k in SOURCE_KEYS})
    write_json(request_path, request)
    if dataset == "IEMOCAP":
        result, frontend = extract_iemocap(rows, workers)
        pack_crop_result(request, result, frontend, output)
    else:
        subprocess.run([str(MELD_RAW_PYTHON), "-B", "-m", "visual_pilot.crops", "raw-meld",
                        str(request_path), str(output), "--workers", str(workers)], cwd=REPO, check=True)
    write_json(stage / f"{dataset}_crop_source_proof.json", {
        **proof, "private_crop_archive_sha256": sha256(output),
        "private_crop_receipt_sha256": sha256(output.with_suffix(".json")),
        "clean_reference_sha256": sha256(stage / f"{dataset}_reference.npz"),
        "private_roster_sha256": sha256(request_path),
    })
    print(f"{dataset}: {len(rows)} frozen Clean crop sequences ready", flush=True)


def frozen_encoder(dataset):
    """Reuse the registered per-dataset encoder and float64 utterance pooling."""
    import torch

    from paired_inference.audio import IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA, check_release, locked_audio

    if dataset == "IEMOCAP":
        from audio_visual_reconstruction import denseface
        from audio_visual_reconstruction.meld_visual import pool_embeddings

        lane = check_release(IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA)["lanes"]["IEMOCAP/visual"]
        weight = locked_audio.locked_asset(lane["weights"], denseface.CHECKPOINT_SHA256)
        locked_audio.locked_asset(lane["source"])
        receipt = read_json(locked_audio.locked_asset(lane["validation_receipt"]))["encoder"]
        if (receipt["torch"] != str(torch.__version__) or receipt["device"] != "cuda:0"
                or receipt["shared_encoder_source_sha256"] != sha256(denseface.__file__) or not torch.cuda.is_available()):
            raise ValueError("IEMOCAP DenseFace runtime differs from registered GPU inference")
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        encoder = denseface.Encoder.load(weight, denseface.CHECKPOINT_SHA256, "cuda:0", receipt["frame_batch_size"])
        if encoder.receipt() != receipt:
            raise ValueError("IEMOCAP DenseFace run configuration drift")
        return lambda gray, offsets: pool_embeddings(encoder, gray, offsets), receipt
    from extractor_reconstruction_v2.full_generation.meld_visual import embeddings as frozen

    release = check_release(REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json", "ccee80b")
    shard = release["shards"]["MELD/visual/validation"]
    receipt_path = RUNTIME / shard["receipt"]
    if sha256(receipt_path) != shard["receipt_sha256"]:
        raise ValueError("MELD visual Validation receipt differs")
    receipt = read_json(receipt_path)["execution"]
    paths, hashes = frozen.checked_assets()
    if ((str(torch.__version__), np.__version__) != (receipt["torch"], receipt["numpy"])
            or hashes != receipt["frozen_assets"] or sha256(frozen.__file__) != receipt["encoder_adapter_sha256"]):
        raise ValueError("MELD CPU DenseFace runtime or frozen assets differ")
    gray = read_json(paths["meld_visual_config"])["gray_normalization"]
    frozen.init_worker(paths["meld_visual_weights"], hashes["meld_visual_weights"], gray)
    return lambda pixels, offsets: frozen.embed(frozen.MODEL, pixels, offsets, frozen.GRAY_CONFIG), {
        "weight_sha256": hashes["meld_visual_weights"], "device": "cpu", "torch": str(torch.__version__),
        "frame_batch_size": frozen.FRAME_BATCH, "gray_mean": gray["mean"], "gray_std": gray["std"],
        "encoder_adapter_sha256": receipt["encoder_adapter_sha256"], "frozen_assets": hashes,
    }


def _check_output(features, rows):
    if (features.dtype != np.float32 or features.shape != (rows, WIDTH) or not np.isfinite(features).all()
            or not np.any(features != 0, axis=1).all()):
        raise ValueError("Expected nonzero finite float32 native DenseFace 342-dimensional observations")


def encode(dataset, stage):
    from visual_pilot.pixels import CONDITIONS, apply_condition, require_frozen_normalization

    crop_file = stage / f"{dataset}_crops.npz"
    receipt_file = crop_file.with_suffix(".json")
    request_path = stage / f"{dataset}_crops_request.json"
    reference_path = stage / f"{dataset}_reference.npz"
    proof = read_json(stage / f"{dataset}_crop_source_proof.json")
    meta = read_json(receipt_file)
    request = read_json(request_path)
    expected = (dataset, "validation", False, QUOTA)
    actual = (meta["dataset"], meta["role"], meta["test_inputs_opened"], meta["rows"])
    if (expected != actual or sha256(crop_file) != meta["archive_sha256"]
            or sha256(crop_file) != proof["private_crop_archive_sha256"]
            or sha256(receipt_file) != proof["private_crop_receipt_sha256"]
            or sha256(reference_path) != proof["clean_reference_sha256"]
            or sha256(request_path) != proof["private_roster_sha256"]):
        raise ValueError("Clean visual provenance differs")
    rows = request["rows"]
    with np.load(crop_file, allow_pickle=False) as data, np.load(reference_path, allow_pickle=False) as reference:
        arrays = {k: data[k] for k in data.files}
        for key in SOURCE_KEYS:
            if data[key].tolist() != reference[key].tolist() or data[key].tolist() != [row[key] for row in rows]:
                raise ValueError("Wrong Clean visual utterance identity")
        signed = reference["clean_reference"]
    gray, offsets = arrays["gray"], arrays["offsets"]
    forward, weights = frozen_encoder(dataset)
    require_frozen_normalization(weights["gray_mean"], weights["gray_std"])
    tolerance = read_json(REPO / "paired_inference/validation_protocol.json")["absolute_tolerance"]["visual"]
    clean = forward(gray, offsets)
    _check_output(clean, len(rows))
    error = float(np.abs(clean.astype(np.float64) - signed).max())
    if error > tolerance or not np.array_equal(clean, forward(gray, offsets)):
        raise ValueError(f"Clean replay not deterministic or outside signed tolerance: {error:.9g}")
    bins = []
    entries = [{"case_id": row["case_id"], **{k: row[k] for k in SOURCE_KEYS},
                "label": row["label"], "speaker": row["speaker"], "video_sha256": row["video_sha256"],
                "frames": int(offsets[i + 1] - offsets[i]), "variants": []} for i, row in enumerate(rows)]
    private_pixels = {}
    repeat_counts, acceptance = Counter(), Counter()
    for name in CONDITIONS:
        blocks = []
        for i, entry in enumerate(entries):
            first, last = offsets[i:i + 2]
            source = gray[first:last]
            altered, details = apply_condition(source, name)
            rerun, repeated = apply_condition(source, name)
            if details != repeated or not np.array_equal(altered, rerun) or altered.shape != source.shape:
                raise ValueError("Visual pixel replay changed its recipe, frame list or output")
            repeat_counts[name] += 1
            blocks.append(altered)
            entry["variants"].append({"variant_id": name, **details,
                "source_frame_identity_sha256": _sha_json({
                    "indices": arrays["frame_indices"][first:last].tolist(),
                    "times": arrays["frame_times_s"][first:last].tolist(),
                    "video_sha256": entry["video_sha256"], "speaker": entry["speaker"],
                    "track": meta["tracking_evidence"][i],
                })})
        changed_pixels = np.concatenate(blocks)
        alternate = forward(changed_pixels, offsets)
        _check_output(alternate, len(rows))
        if not np.array_equal(alternate, forward(changed_pixels, offsets)):
            raise ValueError("Edited DenseFace replay was not bitwise stable")
        for i, entry in enumerate(entries):
            delta = float(np.abs(alternate[i].astype(np.float64) - clean[i]).max())
            current = entry["variants"][-1]
            valid = current["changed_frames"] > 0 and delta > 0
            current.update(valid=valid, target_embedding_max_abs_delta=delta,
                           reason=None if valid else "NO_EFFECTIVE_PIXEL_OR_EMBEDDING_CHANGE")
            acceptance[name] += int(valid)
        bins.append(alternate)
        private_pixels[name] = changed_pixels
    n = len(rows)
    scope = (n, len(CONDITIONS), WIDTH)
    edited = np.stack(bins, axis=1)
    if edited.shape != scope:
        raise ValueError("Incomplete Condition × Target visual embedding bank")
    feature_file = stage / f"{dataset}_visual_features.npz"
    save_npz(feature_file, **{k: arrays[k] for k in (*SOURCE_KEYS, "case_id")}, clean=clean, edited=edited,
             variant_ids=np.asarray(CONDITIONS))
    edited_images = stage / f"{dataset}_edited_pixels.npz"
    save_npz(edited_images, **private_pixels, offsets=offsets, frame_indices=arrays["frame_indices"],
             frame_times_s=arrays["frame_times_s"])
    review = stage / f"{dataset}_VISUAL_HUMAN_REVIEW.csv"
    write_review(review, rows, entries, offsets, crop_file.name, edited_images.name)
    published = {
        **proof, "encoder": weights, "clean_feature_max_abs_error": error, "clean_feature_tolerance": tolerance,
        "clean_feature_bitwise_equal": bool(np.array_equal(clean, signed)),
        "clean_and_edited_repeated_inference_bitwise_equal": True,
        "pixel_replay_counts": dict(repeat_counts), "admitted_variant_counts": dict(acceptance),
        "resampled_original_frames": len(gray), "same_frame_indices_timestamps_and_match_masks": True,
        "private_feature_archive_sha256": sha256(feature_file),
        "private_edited_pixels_sha256": sha256(edited_images), "private_human_review_sha256": sha256(review),
        "human_review_status": "PENDING_HUMAN_REVIEW", "completed_independent_double_reviews": 0,
    }
    index = stage / f"{dataset}_visual_index.json"
    write_json(index, {
        "dataset": dataset, "role": "validation", "test_inputs_opened": False,
        "targets": entries,
        "archive": {"path": feature_file.name, "sha256": sha256(feature_file), "rows": n, "variants": list(CONDITIONS)},
        "provenance": published,
    })
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_json(REPORTS / f"QC_{dataset}_VISUAL.json", {**published, "private_visual_index_sha256": sha256(index)})
    print(f"{dataset}: {n} clean-matched cases; {dict(acceptance)}", flush=True)


def write_review(path, rows, entries, offsets, clean_file, edited_file):
    base = ("dataset", "case_id", *SOURCE_KEYS, "speaker", "label_name", "variant_id",
            "clean_crop_archive", "edited_crop_archive", "frame_start", "frame_stop_exclusive",
            "visual_qc_pass", "visual_qc_reason")
    review = ("speaker_identity_preserved", "occlusion_or_blur_reasonable", "label_preserved", "notes")
    fields = (*base, *(f"reviewer_{r}_{key}" for r in (1, 2) for key in review), "review_status")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for i, (row, entry) in enumerate(zip(rows, entries, strict=True)):
            for item in entry["variants"]:
                writer.writerow({
                    "dataset": row["dataset"], "case_id": row["case_id"],
                    **{k: row[k] for k in SOURCE_KEYS}, "speaker": row["speaker"], "label_name": row["source_emotion"],
                    "variant_id": item["variant_id"], "clean_crop_archive": clean_file,
                    "edited_crop_archive": edited_file, "frame_start": int(offsets[i]),
                    "frame_stop_exclusive": int(offsets[i + 1]), "visual_qc_pass": item["valid"],
                    "visual_qc_reason": item["reason"], "review_status": "PENDING_HUMAN_REVIEW",
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="step", required=True)
    for step in ("extract", "encode"):
        entry = command.add_parser(step)
        entry.add_argument("dataset", choices=("IEMOCAP", "MELD"))
        entry.add_argument("--stage", type=Path, default=LOCAL)
        if step == "extract":
            entry.add_argument("--workers", type=int, default=8)
    raw = command.add_parser("raw-meld")
    raw.add_argument("request", type=Path)
    raw.add_argument("output", type=Path)
    raw.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    _assert_parent()
    if getattr(args, "workers", 1) < 1:
        raise ValueError("Workers must be positive")
    if args.step == "raw-meld":
        protected_stage(args.request.parent)
        protected_stage(args.output.parent)
        raw_meld(args.request, args.output, args.workers)
    elif args.step == "extract":
        extract(args.dataset, protected_stage(args.stage), args.workers)
    else:
        encode(args.dataset, protected_stage(args.stage))


if __name__ == "__main__":
    main()
