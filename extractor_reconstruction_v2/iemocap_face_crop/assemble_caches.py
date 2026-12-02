"""Assemble complementary CPU cache shards after independent provenance checks."""

import argparse
import json
import os
from pathlib import Path

from extractor_reconstruction_v2.iemocap.native_3dcnn import file_sha256
from extractor_reconstruction_v2.iemocap_face_crop.prepare_caches import BASE


def read(path):
    return json.loads(path.read_bytes())


def same_runtime_receipt(first, other):
    if first != other:
        raise ValueError("Cross-host comparison changed decoded frames, detector evidence or A/B/C pixels")
    if not first["rows"] or sum(row["frame_count"] for row in first["rows"]) == 0:
        raise ValueError("Empty cross-host comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "first-log", "local-probe", "remote-probe", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--tail", required=True, type=Path, action="append")
    args = parser.parse_args()
    first_probe, remote_probe = read(args.local_probe), read(args.remote_probe)
    same_runtime_receipt(first_probe, remote_probe)
    segments = sorted([(read(path / "metadata.json"), path) for path in args.tail],
                      key=lambda item: item[0]["first_index"])
    bounds = [(segment["first_index"], segment["end_index_exclusive"]) for segment, _ in segments]
    if bounds[-1][1] != 120 or bounds[0][0] <= 0 or any(interval[0] >= interval[1] for interval in bounds):
        raise ValueError("Expected terminal complementary Train/Validation ranges")
    if any(previous[1] != following[0] for previous, following in zip(bounds, bounds[1:])):
        raise ValueError("Remote portions leave gaps or overlaps")
    metadata_keys = ("first_index", "end_index_exclusive")
    contexts = [{key: item for key, item in segment.items() if key not in metadata_keys} for segment, _ in segments]
    context = contexts[0]
    if context["test_used"] or any(row != context for row in contexts[1:]):
        raise ValueError("Remote preprocessing receipts differ")
    for resource, field in (("face_pipeline.py", "face_pipeline_sha256"), ("prepare_caches.py", "implementation_sha256")):
        source = Path(__file__).with_name(resource)
        if file_sha256(source) != context[field]:
            raise ValueError(f"Source drift between cache hosts: {resource}")
    boundary = bounds[0][0]
    first_receipts = {}
    with args.first_log.open() as stream:
        for line in stream:
            try:
                ended = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "completed_dialogues" in ended:
                index = ended.pop("completed_dialogues") - 1
                if index < boundary:
                    first_receipts[index] = ended
    if set(first_receipts) != set(range(boundary)):
        raise ValueError("Both ordered portions must be complete before assembly")
    assigned = {index: (item, args.first) for index, item in first_receipts.items()}
    remote_provenance = []
    for (begin, end), (_, path) in zip(bounds, segments, strict=True):
        with (path / "receipt.jsonl").open() as stream:
            portion = {int(row.pop("dialogue_index")): (row, path) for row in map(json.loads, stream)}
        if set(portion) != set(range(begin, end)) or portion.keys() & assigned.keys():
            raise ValueError("Unexpected item indices in completed remote portion")
        assigned.update(portion)
        remote_provenance.append({
            "host": "biggpu", "begin": begin, "end": end,
            "metadata_sha256": file_sha256(path / "metadata.json"),
            "receipt_sha256": file_sha256(path / "receipt.jsonl"),
        })
    expected = read(BASE / "receipt.json")["dialogues"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    for group in ("B", "C", "evidence"):
        for role in ("train", "validation"):
            (output / group / role).mkdir(parents=True)
    rows = {"B": [], "C": []}
    for index, a in enumerate(expected):
        item, source = assigned[index]
        if any(item[key] != a[key] for key in ("role", "dialogue_id", "rows", "frames", "path", "source_video_sha256")):
            raise ValueError("Merged item differs from Canonical A identity/time grid")
        evidence = source / item["evidence_path"]
        if file_sha256(evidence) != item["evidence_sha256"]:
            raise ValueError(f"Evidence hash mismatch: {evidence}")
        os.link(evidence, output / item["evidence_path"])
        for view in ("B", "C"):
            digest = item["view_sha256"][view]
            npz = source / view / item["path"]
            if file_sha256(npz) != digest:
                raise ValueError(f"Pixel cache hash mismatch: {npz}")
            os.link(npz, output / view / item["path"])
            rows[view].append({**{key: value for key, value in item.items() if key != "view_sha256"}, "sha256": digest})
    context["production"] = {
        "portions": [{"host": "local", "begin": 0, "end": boundary,
                      "receipt_sha256": file_sha256(args.first_log)}, *remote_provenance],
        "cross_host_probe_frames": sum(row["frame_count"] for row in first_probe["rows"]),
        "cross_host_raw_A_B_C_and_tracker_evidence_bitwise_equal": True,
        "cross_host_probe_sha256": file_sha256(args.local_probe),
        "assembly_source_sha256": file_sha256(__file__),
    }
    for view in ("B", "C"):
        receipt = {**context, "view": view, "dialogues": rows[view]}
        (output / view / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
