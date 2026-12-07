"""Run frozen ASD candidates on explicit MELD Train/Validation media only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .assets import dialogue_group, file_sha, load_assets, row_key
from .frontend import Frontend
from .selection import anonymous_rescue, select, summarize_scores

PRIVATE = Path("/data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/meld_visual_reconstruction_v3")


def json_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def load_protocol(repo):
    return json.loads((repo / "meld_visual_reconstruction_v3/PROTOCOL.json").read_text())


def init_worker(paths, repo, protocol, gpu, receipts):
    import torch
    from audio_visual_reconstruction.denseface import Encoder
    from .talknet import Runner as TalkNet
    from .light_asd import Runner as LightASD
    global FRONTEND, MODELS, DENSEFACE, PROTOCOL
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = "cpu" if gpu is None else "cuda:0"
    FRONTEND = Frontend(paths, repo, protocol)
    MODELS = {
        "talknet": TalkNet(receipts["talknet"]["repo_path"], receipts["talknet"]["checkpoint_path"], device=device),
        "light_asd": LightASD(receipts["light_asd"]["upstream"]["repo_path"], receipts["light_asd"]["weights"]["local_path"], device=device),
    }
    DENSEFACE = Encoder.load(checkpoint=paths["denseface_checkpoint"], device=device, frame_batch_size=32)
    PROTOCOL = protocol


def score_tracks(tracks, audio):
    for track in tracks:
        wave = audio[track["start"] * 640:track["stop"] * 640]
        for name, model in MODELS.items():
            raw = model.score(wave, track["asd_pixels"])
            track["scores"][name] = summarize_scores(raw)
        gray = track["gray64"]
        embeddings = DENSEFACE.encode(gray)
        track["feature"] = embeddings.astype(np.float64).mean(axis=0).astype(np.float32)
        track["feature_frames"] = len(gray)


def pool(tracks, chosen):
    if not chosen:
        return np.zeros(342, dtype=np.float32)
    weights = np.asarray([tracks[i]["feature_frames"] for i in chosen], dtype=float)
    return np.average(np.stack([tracks[i]["feature"] for i in chosen]).astype(np.float64), axis=0, weights=weights).astype(np.float32)


def private_track(track):
    return {key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in track.items() if key not in ("asd_pixels", "gray64", "feature")}


def process(job):
    row, old_valid, cache, signature = job
    started = time.time()
    frames, audio, error = FRONTEND.decode(row)
    record = {"split": row["split"], "dialogue_id": row["dialogue_id"], "utterance_id": row["utterance_id"],
              "source_utterance_index": row["source_utterance_index"], "speaker": row["speaker"],
              "video_sha256": row["video_sha256"], "input_sha256": signature,
              "group": dialogue_group(row["split"], row["dialogue_id"]), "original_valid": old_valid,
              "methods": {}, "frontends": {}, "tracks": [], "selected": {}}
    features = {}
    gray_review = {}
    if error:
        record["decode_reason"] = error
        for method in ("talknet", "light_asd", "combined"):
            record["methods"][method] = {"accepted": False, "reason": error}
            features[method] = np.zeros(342, dtype=np.float32)
    else:
        standard, stats = FRONTEND.tracks(frames, row["speaker"], "standard")
        score_tracks(standard, audio)
        record["frontends"]["standard"] = stats
        record["tracks"] = [private_track(t) for t in standard]
        record["standard_tracks"] = list(record["tracks"])
        for method in ("talknet", "light_asd"):
            chosen, reason, evidence = select(standard, method, PROTOCOL["acceptance"])
            record["methods"][method] = {"accepted": bool(chosen), "reason": reason, "decisions": evidence}
            record["selected"][method] = chosen
            features[method] = pool(standard, chosen)
        rules = {**PROTOCOL["acceptance"], **PROTOCOL["combined"]}
        chosen, reason, evidence = select(standard, None, rules, combined=True)
        route = "standard"
        used = standard
        if not chosen and not old_valid:
            improved, stats = FRONTEND.tracks(frames, row["speaker"], "improved")
            score_tracks(improved, audio)
            record["frontends"]["improved"] = stats
            chosen, reason, evidence = select(improved, None, rules, combined=True)
            record["tracks"] = [private_track(t) for t in improved]
            record["improved_tracks"] = list(record["tracks"])
            used, route = improved, "improved"
        record["methods"]["combined"] = {"accepted": bool(chosen), "reason": reason, "route": route, "decisions": evidence}
        record["selected"]["combined"] = chosen
        features["combined"] = pool(used, chosen)
        # Preserve track candidate embeddings for a later leave-one-utterance-out
        # anonymous link; these are private and never enter public reports.
        features["track_features"] = np.stack([t["feature"] for t in used]) if used else np.empty((0, 342), dtype=np.float32)
        for method, ids in record["selected"].items():
            tracks = used if method == "combined" else standard
            if ids:
                gray_review[method] = np.concatenate([tracks[i]["gray64"] for i in ids])[:32]
    if old_valid:
        record["methods"]["combined"].update(accepted=True, reason="RETAIN_ORIGINAL_FROZEN_FEATURE", route="legacy_retained")
    record["elapsed_seconds"] = time.time() - started
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".part.npz")
    np.savez_compressed(temp, **features, **{f"review_{name}": v for name, v in gray_review.items()})
    temp.replace(cache)
    record["feature_archive_sha256"] = file_sha(cache)
    json_write(cache.with_suffix(".json"), record)
    return record


def upstream_receipts(private):
    return {"talknet": json.loads((private / "upstream/talknet/upstream_receipt.json").read_text()),
            "light_asd": json.loads((private / "upstream/light-asd/upstream_receipt.json").read_text())}


def cache_path(private, row):
    return private / "cases" / row["split"] / ("_".join(map(str, row_key(row))) + ".npz")


def signature(row, protocol_sha, code_sha, receipts):
    value = {"row": row, "protocol_sha": protocol_sha, "code_sha": code_sha,
             "talknet_sha": receipts["talknet"]["checkpoint_sha256"],
             "light_asd_sha": receipts["light_asd"]["weights"]["sha256"]}
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, default=PRIVATE)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Bounded resource benchmark; not a completed full run")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.shard_index < args.num_shards or args.limit is not None and args.limit < 1:
        parser.error("Positive workers, valid shard membership and positive limit required")
    repo = Path(__file__).resolve().parents[1]
    if args.gpu is not None:
        actual = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        if actual != args.gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
            raise ValueError("Physical local GPU and UUID must be explicitly bound")
    protocol = load_protocol(repo)
    locked = args.private / "LOCKED_PROTOCOL.json"
    if locked.exists() and json.loads(locked.read_text()) != protocol:
        raise ValueError("Do not alter the locked acceptance/review protocol after results")
    json_write(locked, protocol)
    assets = load_assets(args.source_root, repo)
    args.private.mkdir(parents=True, exist_ok=True)
    json_write(args.private / "ASSET_MANIFEST.json", assets["manifest"])
    receipts = upstream_receipts(args.private)
    protocol_sha = file_sha(repo / "meld_visual_reconstruction_v3/PROTOCOL.json")
    paths = [repo / f"meld_visual_reconstruction_v3/{name}.py" for name in ("frontend", "selection", "talknet", "light_asd", "run")]
    code_sha = {p.name: file_sha(p) for p in paths}
    jobs, completed = [], []
    for split, rows in assets["rows"].items():
        selected = list(enumerate(rows))
        if args.phase == "pilot":
            # Actual old failures and old accept controls from development only.
            selected, used = [], set()
            for reason in ("NO_VERIFIED_SPEAKER_SHOT", "CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES", "NO_STABLE_FACE", ""):
                candidates = [(i, r) for i, r in enumerate(rows) if dialogue_group(split, r["dialogue_id"]) == "development"
                              and str(assets["baseline"][split]["v0_reasons"][i]) == reason]
                candidates.sort(key=lambda item: sha256(f"v3-pilot/{split}/{row_key(item[1])}".encode()).hexdigest())
                for i, row in candidates:
                    if row["dialogue_id"] not in used:
                        selected.append((i, row))
                        used.add(row["dialogue_id"])
                        if sum(str(assets["baseline"][split]["v0_reasons"][j]) == reason for j, _ in selected) >= 4:
                            break
        for i, row in selected:
            shard = int(sha256(f"{split}/{row_key(row)}".encode()).hexdigest(), 16) % args.num_shards
            if shard != args.shard_index:
                continue
            path = cache_path(args.private, row)
            sig = signature(row, protocol_sha, code_sha, receipts)
            if path.exists() and path.with_suffix(".json").exists():
                record = json.loads(path.with_suffix(".json").read_text())
                if record["input_sha256"] != sig or record["feature_archive_sha256"] != file_sha(path):
                    raise ValueError("Cached candidate differs from the immutable input/code protocol")
                completed.append(record)
            else:
                jobs.append((row, bool(assets["baseline"][split]["v0_valid"][i]), str(path), sig))
    if args.limit is not None:
        jobs = jobs[:max(0, args.limit - len(completed))]
    start = time.time()
    total_cases = len(jobs) + len(completed)
    print(f"{args.phase}: verified assets; {len(jobs)} new clips and {len(completed)} cached clips; workers={args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(assets["paths"], repo, protocol, args.gpu, receipts)) as pool:
        futures = {pool.submit(process, job): job[0] for job in jobs}
        for future in as_completed(futures):
            row = futures[future]
            record = future.result()
            completed.append(record)
            if args.phase == "pilot" or len(completed) % 100 == 0:
                print(f"{args.phase} {len(completed)}/{total_cases} "
                      f"{row['split']} {row_key(row)} {record['methods']['combined']['reason']} "
                      f"{record['elapsed_seconds']:.2f}s", flush=True)
    summary = {"phase": args.phase, "completed": len(completed), "new_clips": len(jobs),
               "elapsed_seconds": time.time() - start, "workers": args.workers, "gpu": args.gpu,
               "gpu_uuid": args.gpu_uuid, "protocol_sha256": protocol_sha, "code_sha256": code_sha,
               "completed_at": datetime.now(timezone.utc).isoformat(),
               "shard_index": args.shard_index, "num_shards": args.num_shards, "limit": args.limit,
               "accepted": {name: sum(r["methods"][name]["accepted"] for r in completed) for name in ("talknet", "light_asd", "combined")}}
    receipt_name = f"{args.phase}_receipt" + (f"_shard{args.shard_index}" if args.num_shards > 1 else "")
    if args.limit is not None:
        receipt_name += f"_limit{args.limit}_workers{args.workers}"
    json_write(args.private / f"{receipt_name}.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
