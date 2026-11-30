"""Generate visual split shards after shared approval and resume validated outputs."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from extract_visual import authorize_generation, dialogue_boundaries, sha256
from feature_store import load_shard, read_rows


SPLITS = [(dataset, role) for role in ("train", "test", "validation") for dataset in ("MELD", "IEMOCAP")]
TARGET_ROWS = 256


def check_receipt(receipt, output, dataset, split, rows, frozen, dialogue_range=None):
    sidecar = output.with_suffix(".rows.jsonl")
    expected = {
        **frozen,
        "dataset": dataset,
        "split": split,
        "utterances": len(rows),
        "dialogue_range": dialogue_range,
        "feature_sha256": sha256(output),
        "row_provenance_sha256": sha256(sidecar),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Cannot resume or approve a changed shard: {output}")
    arrays = load_shard(output, dataset, "visual", rows)
    if int(arrays["valid"].sum()) != receipt["valid"]:
        raise ValueError(f"Receipt coverage differs from shard: {output}")
    with sidecar.open(encoding="utf-8") as handle:
        for row, entry in zip(rows, handle, strict=True):
            record = json.loads(entry)
            keys = ("dialogue_id", "utterance_id", "utterance_index")
            if any(row[key] != record[key] for key in keys):
                raise ValueError(f"Receipt sidecar ordering differs from manifest: {output}")


def existing_receipt(output):
    sidecar = output.with_suffix(".rows.jsonl")
    receipt_path = output.with_suffix(".json")
    if any(path.exists() for path in (output, sidecar, receipt_path)):
        if not all(path.is_file() for path in (output, sidecar, receipt_path)):
            raise ValueError(f"Preserving incomplete artifacts for inspection: {output}")
        return json.loads(receipt_path.read_bytes())
    return None


def dialogue_chunks(rows, target_rows=TARGET_ROWS):
    bounds = dialogue_boundaries(rows)
    start = 0
    chunks = []
    for end in range(1, len(bounds)):
        if bounds[end] - bounds[start] >= target_rows or end == len(bounds) - 1:
            chunks.append(([start, end], rows[bounds[start]:bounds[end]]))
            start = end
    return chunks


def run_chunk(root, manifest, config, dataset, split, rows, interval, output, frozen, attempt_dir):
    receipt = existing_receipt(output)
    if receipt is not None:
        check_receipt(receipt, output, dataset, split, rows, frozen, interval)
        return receipt
    command = [sys.executable, "-B", str(Path(__file__).with_name("extract_visual.py")),
               "--generation-root", str(root), "--manifest", str(manifest), "--config", str(config),
               "--dataset", dataset, "--split", split, "--output", str(output),
               "--dialogue-range", *map(str, interval)]
    if split == "test":
        command.append("--allow-frozen-test")
    stem = f"{dataset}_{split}_{output.stem}_{time.time_ns()}"
    result = subprocess.run(command, capture_output=True, text=True,
                            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    (attempt_dir / f"{stem}.stdout").write_text(result.stdout, encoding="utf-8")
    (attempt_dir / f"{stem}.stderr").write_text(result.stderr, encoding="utf-8")
    result.check_returncode()
    receipt = json.loads(result.stdout)
    receipt["shared_asset_manifest_sha256"] = frozen["shared_asset_manifest_sha256"]
    check_receipt(receipt, output, dataset, split, rows, frozen, interval)
    with output.with_suffix(".json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    return receipt


def combine_split(output, dataset, split, rows, chunk_outputs, receipts, frozen):
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    sidecar = output.with_suffix(".rows.jsonl")
    pending_npz = output.with_suffix(f".{os.getpid()}.tmp")
    pending_sidecar = sidecar.with_suffix(f".{os.getpid()}.tmp")
    try:
        with pending_sidecar.open("xb") as sink:
            for chunk in chunk_outputs:
                with np.load(chunk, allow_pickle=False) as data:
                    for name in data.files:
                        arrays.setdefault(name, []).append(data[name])
                with chunk.with_suffix(".rows.jsonl").open("rb") as source:
                    shutil.copyfileobj(source, sink)
        joined = {name: np.concatenate(parts) for name, parts in arrays.items()}
        with pending_npz.open("xb") as handle:
            np.savez(handle, **joined)
        load_shard(pending_npz, dataset, "visual", rows)
        pending_sidecar.rename(sidecar)
        pending_npz.rename(output)
    finally:
        pending_sidecar.unlink(missing_ok=True)
        pending_npz.unlink(missing_ok=True)
    reasons, counts = np.unique(joined["missing_reason"][~joined["valid"]], return_counts=True)
    receipt = {**frozen, "dataset": dataset, "split": split, "dialogue_range": None,
               "utterances": len(rows), "valid": int(joined["valid"].sum()),
               "missing_reasons": dict(zip(reasons.tolist(), counts.tolist())),
               "seconds": sum(ch["seconds"] for ch in receipts),
               "timing_scope": "sum of per-chunk extraction elapsed seconds, excludes initialization and overlapping workers",
               "feature_sha256": sha256(output), "row_provenance_sha256": sha256(sidecar),
               "chunks": [{"path": str(path), "dialogue_range": ch["dialogue_range"], "utterances": ch["utterances"],
                           "feature_sha256": ch["feature_sha256"], "row_provenance_sha256": ch["row_provenance_sha256"],
                           "receipt_sha256": sha256(path.with_suffix(".json"))}
                          for path, ch in zip(chunk_outputs, receipts, strict=True)]}
    check_receipt(receipt, output, dataset, split, rows, frozen)
    with output.with_suffix(".json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-root", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    root = args.generation_root.resolve()
    asset_dir = root / "assets" / "visual"
    manifest = root / "raw_input_manifest.jsonl"
    config = asset_dir / "visual_extractor_config.json"
    for dataset in ("IEMOCAP", "MELD"):
        authorize_generation(root, manifest, dataset, config)
    frozen = {"input_manifest_sha256": sha256(manifest), "asset_config_sha256": sha256(config),
              "shared_asset_manifest_sha256": sha256(root / "asset_hash_manifest.json")}
    attempt_dir = asset_dir / "full_logs"
    attempt_dir.mkdir(exist_ok=True)
    with (attempt_dir / "run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans = {}
        pending = []
        for dataset, split in SPLITS:
            rows = read_rows(manifest, dataset, split)
            output = root / dataset / "visual" / f"{split}.npz"
            completed = existing_receipt(output)
            if completed is not None:
                check_receipt(completed, output, dataset, split, rows, frozen)
                print(json.dumps({"state": "verified_existing", **completed}), flush=True)
                continue
            chunk_dir = asset_dir / "full_chunks" / dataset / split
            chunk_dir.mkdir(parents=True, exist_ok=True)
            work = []
            for interval, chunk_rows in dialogue_chunks(rows):
                path = chunk_dir / f"d{interval[0]:04d}-{interval[1]:04d}.npz"
                work.append(path)
                pending.append((dataset, split, chunk_rows, interval, path))
            plans[(dataset, split)] = (rows, output, work)
        # Larger chunks enter first to reduce the longest remaining tail.
        pending.sort(key=lambda item: -len(item[2]))
        completed_chunks = {}
        failures = []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_chunk, root, manifest, config, dataset, split, rows,
                                   interval, path, frozen, attempt_dir): path
                       for dataset, split, rows, interval, path in pending}
            for future in as_completed(futures):
                path = futures[future]
                try:
                    completed_chunks[path] = future.result()
                    print(f"Verified visual chunk {path.relative_to(root)}", file=sys.stderr, flush=True)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    failures.append(f"{path}: {error}")
        for (dataset, split), (rows, output, work) in plans.items():
            if all(path in completed_chunks for path in work):
                receipt = combine_split(output, dataset, split, rows, work, [completed_chunks[path] for path in work],
                                        frozen)
                print(json.dumps({"state": "generated", **receipt}), flush=True)
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
