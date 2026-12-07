"""Reconstruct V3-only from authenticated raw worker caches, without V0 retention.

Never open historical final/features/combined. Raw worker track embeddings are
independent: run.process saved its pooled `combined` before overriding the legacy
acceptance flag. Recompute the selectors and pool to verify that distinction.
Only formerly gated improved frontends need new frozen-model inference.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from meld_visual_reconstruction_v3 import run as base
from meld_visual_reconstruction_v3.assets import SPLITS, file_sha, load_assets, require, row_key
from meld_visual_reconstruction_v3.finalize import (
    _save_arrays, _write_immutable, apply_anonymous_links, collect_records, core_signatures,
    normalize_diagnostics,
)
from meld_visual_reconstruction_v3.selection import select


BASE_COMMIT = "3a94eb112ae40c26fb183f85b199325e9dc98f52"
REFERENCE = "reports/meld_visual_reconstruction_v3"
DEFAULT_ORIGINAL = base.PRIVATE / "final"
DEFAULT_PRIVATE = base.PRIVATE.parent / "meld_denseface_v0_v3_audit"
PENDING = "PENDING_HUMAN_REVIEW"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _code_sha():
    return file_sha(Path(__file__))


def _reference(repo):
    def read(name):
        return subprocess.check_output(["git", "show", f"{BASE_COMMIT}:{REFERENCE}/{name}"], cwd=repo)
    manifest = read("VISUAL_FEATURE_MANIFEST.json")
    inventory = json.loads(read("SHA256_MANIFEST.json"))["files"]
    require(sha256(manifest).hexdigest() == inventory[f"{REFERENCE}/VISUAL_FEATURE_MANIFEST.json"],
            "Pinned V3 public manifest SHA-256 differs")
    return json.loads(manifest), sha256(manifest).hexdigest()


@dataclass(frozen=True)
class CompletionJob:
    row: dict
    path: str
    context: dict
    input_sha256: str


@dataclass
class Plan:
    records: dict
    track_features: dict
    jobs: list
    protocol: dict
    upstream: dict
    private: Path
    original_root: Path
    proof: dict
    source_cache_sha256: dict = field(default_factory=dict)


def _job_signature(row, context):
    return sha256(_json({"row": row, "context": context})).hexdigest()


def _chosen(tracks, protocol):
    return select(tracks, None, {**protocol["acceptance"], **protocol["combined"]}, combined=True)


def _validate_pool(path, case, selected):
    """Read only a raw worker/completion NPZ and verify its independent pool."""
    tracks = case.get("tracks", [])
    with np.load(path, allow_pickle=False) as archive:
        require("combined" in archive.files, "Raw worker combined pool is missing")
        pooled = archive["combined"].copy()
        vectors = archive["track_features"].copy() if "track_features" in archive.files else np.empty((0, 342), np.float32)
    require(vectors.dtype == np.float32 and vectors.shape == (len(tracks), 342)
            and np.isfinite(vectors).all(), "Raw per-track DenseFace cache is incomplete")
    values = []
    for i, track in enumerate(tracks):
        require(type(track.get("feature_frames")) is int and 1 <= track["feature_frames"] <= 32,
                "Cached track DenseFace observation count differs")
        values.append({**track, "feature": vectors[i]})
    require(len(selected) == len(set(selected)) and all(type(i) is int and 0 <= i < len(values) for i in selected),
            "Selected cached track index differs")
    expected = base.pool(values, selected)
    require(pooled.dtype == np.float32 and pooled.shape == (342,) and np.isfinite(pooled).all()
            and pooled.tobytes() == expected.tobytes(),
            "Raw combined pool is not the recomputed independent selected-track pool")
    require(not selected or np.any(expected != 0), "Independent acceptance cannot have zero features")
    return vectors


def plan_reconstruction(assets, original_root, private, repo):
    """Authenticate every original row, then identify only missing improved work."""
    original_root, private, repo = map(lambda p: Path(p).resolve(), (original_root, private, repo))
    require(not private.is_relative_to(original_root) and not original_root.is_relative_to(private),
            "Independent audit outputs must be outside historical cache roots")
    reference, reference_sha = _reference(repo)
    protocol, code = base.load_protocol(repo), core_signatures(repo)
    protocol_sha = file_sha(repo / "meld_visual_reconstruction_v3/PROTOCOL.json")
    require(code == reference["core_code_sha256"] and protocol_sha == reference["protocol_sha256"],
            "Base inference code or protocol changed")
    require(json.loads((original_root / "LOCKED_PROTOCOL.json").read_bytes()) == protocol,
            "Original run's locked protocol differs")
    upstream = base.upstream_receipts(original_root)
    require(upstream["talknet"]["checkpoint_sha256"] == reference["upstream_models"]["talknet"]["checkpoint_sha256"]
            and upstream["light_asd"]["weights"]["sha256"] == reference["upstream_models"]["light_asd"]["checkpoint_sha256"],
            "Original frozen model checkpoints differ")
    original, proof = collect_records(assets, original_root, protocol_sha, code, upstream,
                                      expected_total=reference["canonical_cases"])
    require(proof["ordered_worker_artifact_digest"] == reference["ordered_worker_artifact_digest"]
            and proof["full_run_receipt_sha256"] == reference["full_run_receipt_sha256"],
            "Raw full-run artifacts differ from the published frozen experiment")
    jobs, matrices, sources, counts = [], {}, {}, Counter()
    records = deepcopy(original)
    for split in SPLITS:
        for row, raw, case in zip(assets["rows"][split], original[split], records[split], strict=True):
            key = split, row_key(row)
            path = base.cache_path(original_root, row)
            case["legacy_original_valid_for_audit_only"] = case.pop("original_valid")
            if raw.get("decode_reason"):
                require(not raw.get("tracks") and not raw.get("selected", {}).get("combined"),
                        "Decode-failed worker unexpectedly selected a track")
                chosen, reason, decisions, route = [], raw["decode_reason"], [], "reused_decode_failure"
                pending = False
            else:
                require("standard_tracks" in raw, "Original standard tracks were not retained")
                chosen, reason, decisions = _chosen(raw["standard_tracks"], protocol)
                if "improved" in raw["frontends"]:
                    require(not chosen and "improved_tracks" in raw, "Original fallback ordering differs")
                    chosen, reason, decisions = _chosen(raw["improved_tracks"], protocol)
                    route, pending = "reused_improved", False
                else:
                    route = "reused_standard"
                    pending = not chosen
                    require(not pending or raw["original_valid"], "Missing improved data is not the legacy gate")
                require(chosen == raw["selected"]["combined"], "Raw selector indices differ after independent replay")
            vectors = _validate_pool(path, raw, chosen)
            matrices[key] = vectors
            sources[str(path)] = raw["feature_archive_sha256"]
            sources[str(path.with_suffix(".json"))] = file_sha(path.with_suffix(".json"))
            case["methods"]["combined"] = {"accepted": None if pending else bool(chosen),
                "reason": "PENDING_IMPROVED_COMPLETION" if pending else reason, "route": route, "decisions": decisions}
            case.setdefault("selected", {})["combined"] = chosen
            case["independent_source"] = "raw_worker_pool_and_tracks"
            case["v3_only_lineage"] = ("pending_improved" if pending else
                                       {"reused_standard": "raw_standard", "reused_improved": "raw_improved",
                                        "reused_decode_failure": "raw_decode_failure"}[route])
            case["raw_worker_feature_archive_sha256"] = raw["feature_archive_sha256"]
            case["independent_track_feature_archive_sha256"] = raw["feature_archive_sha256"]
            counts[f"{split}/{route}"] += 1
            if pending:
                context = {"independent_code_sha256": _code_sha(), "protocol_sha256": protocol_sha,
                           "base_core_code_sha256": code, "raw_json_sha256": sources[str(path.with_suffix('.json'))],
                           "raw_npz_sha256": raw["feature_archive_sha256"],
                           "talknet_sha256": upstream["talknet"]["checkpoint_sha256"],
                           "light_asd_sha256": upstream["light_asd"]["weights"]["sha256"]}
                target = private / "completions" / split / path.name
                jobs.append(CompletionJob(deepcopy(row), str(target), context, _job_signature(row, context)))
                counts[f"{split}/needs_improved_completion"] += 1
    proof.update(base_commit=BASE_COMMIT, base_public_manifest_sha256=reference_sha,
                 protocol_sha256=protocol_sha, core_code_sha256=code, independent_code_sha256=_code_sha(),
                 reused_route_counts=dict(counts), completion_jobs=len(jobs),
                 v0_feature_arrays_used_by_independent_builder=False,
                 historical_final_combined_feature_archives_opened=0,
                 independent_policy="Standard consensus; improved on every standard rejection, regardless of V0; fixed independent donors then one anonymous-link pass; no V0 feature or acceptance fallback")
    return Plan(records, matrices, jobs, protocol, upstream, private, original_root, proof, sources)


def _verify_job(job):
    require(job.row["split"] in SPLITS and job.context["independent_code_sha256"] == _code_sha()
            and job.input_sha256 == _job_signature(job.row, job.context),
            "Independent completion job input/code signature changed")


def complete_job(job):
    """GPU worker entry: improved only; parent explicitly starts the pool."""
    _verify_job(job)
    target = Path(job.path)
    require(not target.exists() and not target.with_suffix(".json").exists(), "Do not overwrite completed audit caches")
    frames, audio, error = base.FRONTEND.decode(job.row)
    require(not error, "Previously decoded source failed during improved completion: " + str(error))
    tracks, stats = base.FRONTEND.tracks(frames, job.row["speaker"], "improved")
    base.score_tracks(tracks, audio)
    chosen, reason, decisions = _chosen(tracks, base.PROTOCOL)
    features = np.stack([t["feature"] for t in tracks]) if tracks else np.empty((0, 342), np.float32)
    record = {name: job.row[name] for name in ("split", "dialogue_id", "utterance_id", "source_utterance_index", "speaker", "video_sha256")}
    record.update(input_sha256=job.input_sha256, tracks=[base.private_track(t) for t in tracks],
                  frontends={"improved": stats}, selected={"combined": chosen},
                  methods={"combined": {"accepted": bool(chosen), "reason": reason, "route": "completed_improved", "decisions": decisions}})
    _save_arrays(target, {"combined": base.pool(tracks, chosen), "track_features": features})
    record["feature_archive_sha256"] = file_sha(target)
    _write_immutable(target.with_suffix(".json"), _json(record) + b"\n")
    return record


def _completion(job):
    _verify_job(job)
    path = Path(job.path)
    require(path.is_file() and path.with_suffix(".json").is_file(),
            "Independent improved completion missing; cannot substitute a rejection or V0")
    record = json.loads(path.with_suffix(".json").read_bytes())
    require(record["input_sha256"] == job.input_sha256 and record["split"] == job.row["split"]
            and row_key(record) == row_key(job.row) and record["speaker"] == job.row["speaker"]
            and record["video_sha256"] == job.row["video_sha256"]
            and record["feature_archive_sha256"] == file_sha(path), "Improved completion identity/signature/archive changed")
    chosen, reason, decisions = _chosen(record["tracks"], base.load_protocol(Path(__file__).resolve().parents[1]))
    require(record["selected"]["combined"] == chosen
            and record["methods"]["combined"]["accepted"] == bool(chosen)
            and record["methods"]["combined"]["reason"] == reason,
            "Improved completion selection differs from frozen rules")
    return record, _validate_pool(path, record, chosen)


def run_completions(plan, paths, repo, *, workers=1, gpu=None, gpu_uuid=None, shard_index=0, num_shards=1, limit=None):
    """Explicit, resumable launcher; this function is never called by planning."""
    require(workers > 0 and 0 <= shard_index < num_shards and (limit is None or limit > 0), "Invalid worker/shard/limit")
    require(plan.proof["independent_code_sha256"] == _code_sha(), "Audit code changed after planning")
    if gpu is not None:
        actual = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        require(actual == gpu_uuid and os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu),
                "Bind the authorized physical GPU index and UUID explicitly")
    pending, complete = [], 0
    for job in plan.jobs:
        shard = int(sha256(f"{job.row['split']}/{row_key(job.row)}".encode()).hexdigest(), 16) % num_shards
        if shard != shard_index:
            continue
        path = Path(job.path)
        if path.exists() or path.with_suffix(".json").exists():
            _completion(job)
            complete += 1
        else:
            pending.append(job)
    expected_full_shard_jobs = complete + len(pending)
    if limit is not None:
        pending = pending[:max(0, limit - complete)]
    started = time.monotonic()
    print(f"Independent improved shard {shard_index}: {complete} reused, {len(pending)} new jobs", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=base.init_worker,
                             initargs=(paths, Path(repo), plan.protocol, gpu, plan.upstream)) as pool:
        for future in as_completed([pool.submit(complete_job, job) for job in pending]):
            future.result()
            complete += 1
            if complete % 25 == 0 or complete == expected_full_shard_jobs:
                print(f"Independent improved shard {shard_index}: {complete}/{expected_full_shard_jobs} completed", flush=True)
    receipt = {"completed": complete, "new_jobs": len(pending), "shard_index": shard_index,
               "num_shards": num_shards, "limit": limit, "gpu": gpu, "gpu_uuid": gpu_uuid,
               "workers": workers, "elapsed_seconds": time.monotonic() - started,
               "expected_full_shard_jobs": expected_full_shard_jobs,
               "independent_code_sha256": _code_sha(), "protocol_sha256": plan.proof["protocol_sha256"],
               "completed_at": datetime.now(timezone.utc).isoformat()}
    path = plan.private / f"completion_receipt_shard{shard_index}.json"
    if limit is not None:
        path = path.with_name(path.stem + f"_limit{limit}.json")
    if path.exists():
        previous = json.loads(path.read_bytes())
        require(all(previous.get(name) == receipt[name] for name in (
            "completed", "expected_full_shard_jobs", "shard_index", "num_shards", "limit",
            "independent_code_sha256", "protocol_sha256")), "Existing completion receipt belongs to different work")
        return previous
    _write_immutable(path, _json(receipt) + b"\n")
    return receipt


def _denseface_frames(case):
    selected = []
    for index in case["selected"]["combined"]:
        track = case["tracks"][index]
        observations = track["frame_boxes"]
        require(len(observations) == track["observed_frames"], "DenseFace observation indexing changed")
        positions = np.unique(np.linspace(0, len(observations) - 1, min(32, len(observations)), dtype=int))
        frames = [int(observations[i][0]) for i in positions]
        require(len(frames) == track["feature_frames"], "Cached DenseFace frame count differs from exact observed-frame sampling")
        selected.append({"track": index, "frames": frames, "times_seconds": [i / 25 for i in frames]})
    return selected


def assemble_independent(plan):
    """Require all completions, rebuild all donors, and export only V3 embeddings."""
    require(plan.proof["independent_code_sha256"] == _code_sha(), "Audit code changed after planning")
    for path, expected in plan.source_cache_sha256.items():
        require(file_sha(path) == expected, "Historical raw cache changed after planning")
    records, matrices, positions = deepcopy(plan.records), dict(plan.track_features), {}
    for split in SPLITS:
        positions.update({(split, row_key(case)): i for i, case in enumerate(records[split])})
    completion_sha = {}
    for job in plan.jobs:
        item, vectors = _completion(job)
        split, key = job.row["split"], row_key(job.row)
        current = records[split][positions[split, key]]
        current["tracks"] = deepcopy(item["tracks"])
        current["improved_tracks"] = deepcopy(item["tracks"])
        current["frontends"].update(item["frontends"])
        current["methods"]["combined"] = deepcopy(item["methods"]["combined"])
        current["selected"]["combined"] = list(item["selected"]["combined"])
        current["independent_source"] = "new_improved_completion"
        current["v3_only_lineage"] = "new_improved"
        current["independent_completion_input_sha256"] = item["input_sha256"]
        current["independent_track_feature_archive_sha256"] = item["feature_archive_sha256"]
        matrices[split, key] = vectors
        completion_sha[str(Path(job.path).relative_to(plan.private))] = item["feature_archive_sha256"]
    require(all(type(c["methods"]["combined"]["accepted"]) is bool for s in SPLITS for c in records[s]),
            "Pending completion cannot become a technical rejection")
    records, reasons = normalize_diagnostics(records)
    records, links = apply_anonymous_links(records, plan.protocol)
    result, archives = {"features": {}, "valid": {}, "records": records}, {}
    for split in SPLITS:
        cases = records[split]
        features, valid, missing = np.zeros((len(cases), 342), np.float32), np.zeros(len(cases), bool), []
        for i, case in enumerate(cases):
            if case["methods"]["combined"].get("route") == "anonymous_dialogue":
                case["v3_only_track_source"] = case["v3_only_lineage"]
                case["v3_only_lineage"] = "anonymous"
            valid[i] = case["methods"]["combined"]["accepted"]
            selected = case["selected"]["combined"]
            if valid[i]:
                vectors = matrices[split, row_key(case)]
                if case["methods"]["combined"].get("route") == "anonymous_dialogue":
                    require(len(selected) == 1, "Anonymous rescue must select one independent track")
                    vector = vectors[selected[0]].copy()
                else:
                    vector = base.pool([{**t, "feature": vectors[j]} for j, t in enumerate(case["tracks"])], selected)
                require(vector.shape == (342,) and vector.dtype == np.float32
                        and np.isfinite(vector).all() and np.any(vector != 0), "Invalid independently accepted DenseFace vector")
                features[i] = vector
            else:
                require(not selected, "Rejected independent candidate still selects a track")
            case["selected_denseface_frames"] = _denseface_frames(case)
            missing.append("" if valid[i] else case["methods"]["combined"]["reason"])
        arrays = {"features": features, "valid": valid, "missing_reason": np.asarray(missing, dtype=str),
                  **{name: np.asarray([c[name] for c in cases], np.int64) for name in ("dialogue_id", "utterance_id", "source_utterance_index")},
                  "human_approved": np.zeros(len(cases), bool), "human_review_status": np.full(len(cases), PENDING)}
        path = plan.private / "v3_only" / f"{split}.npz"
        _save_arrays(path, arrays)
        archives[split] = {"sha256": file_sha(path), "shape": list(features.shape), "valid": int(valid.sum()), "human_approved": 0}
        result["features"][split], result["valid"][split] = features, valid
    manifest = {**plan.proof, "independent_completion_npz_sha256": completion_sha,
                "independent_anonymous_links": links, "diagnostic_reason_normalization": reasons,
                "archives": archives, "human_review_status": PENDING,
                "acceptance_counts": {s: int(result["valid"][s].sum()) for s in SPLITS}}
    _write_immutable(plan.private / "v3_only/rows.jsonl", b"".join(_json(c) + b"\n" for s in SPLITS for c in records[s]))
    _write_immutable(plan.private / "v3_only/manifest.json", _json(manifest) + b"\n")
    result["manifest"] = manifest
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--private", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--phase", choices=("plan", "complete", "assemble"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    assets = load_assets(args.source_root, repo)
    plan = plan_reconstruction(assets, args.original_root, args.private, repo)
    if args.phase == "plan":
        _write_immutable(args.private / "independent_plan.json", _json(plan.proof) + b"\n")
        print(json.dumps(plan.proof, ensure_ascii=False))
    elif args.phase == "complete":
        print(json.dumps(run_completions(plan, assets["paths"], repo, workers=args.workers, gpu=args.gpu,
                         gpu_uuid=args.gpu_uuid, shard_index=args.shard_index, num_shards=args.num_shards, limit=args.limit)))
    else:
        output = assemble_independent(plan)
        print(json.dumps(output["manifest"]["acceptance_counts"]))


if __name__ == "__main__":
    main()
