"""Process a Canonical dialogue range with the shared face-cache implementation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from extractor_reconstruction_v2.formal.iemocap.prepare_video import groups
from extractor_reconstruction_v2.iemocap.native_3dcnn import CANONICAL_SHA256, file_sha256
from extractor_reconstruction_v2.iemocap_face_crop.face_pipeline import DETECTOR_SHA256, SETTINGS
from extractor_reconstruction_v2.iemocap_face_crop.prepare_caches import (
    A_RECEIPT_SHA256, BASE, CANONICAL, MANIFEST, NATIVE_MODEL_SHA256, REFERENCE, REFERENCE_SHA256,
    V2, gather_dialogue, initialize,
)


ROW_KEYS = (
    "dialogue_id", "utterance_id", "utterance_index", "speaker", "split",
    "video_path", "video_sha256", "media_start_seconds", "media_end_seconds", "label",
)


def emit_inputs(path):
    source = groups(MANIFEST, CANONICAL)
    ordered = [
        {"role": role, "dialogue_id": dialogue, "rows": [
            {key: row[key] for key in ROW_KEYS} for row in rows]}
        for role, dialogue_set in source.items()
        for dialogue, rows in dialogue_set.items()
    ]
    payload = {
        "source_manifest_sha256": file_sha256(MANIFEST), "canonical_sha256": file_sha256(CANONICAL),
        "dialogues": ordered,
    }
    with path.open("x", encoding="utf-8") as fd:
        json.dump(payload, fd, allow_nan=False)
        fd.write("\n")


def load_inputs(path, sha256):
    if file_sha256(path) != sha256 or file_sha256(CANONICAL) != CANONICAL_SHA256:
        raise ValueError("Unexpected projected or Canonical data digest")
    expected = json.loads(CANONICAL.read_bytes())["datasets"]["IEMOCAP"]["splits"]
    order = [(role, dialogue) for role in ("train", "validation") for dialogue in expected[role]["dialogue_ids"]]
    projected = json.loads(path.read_bytes())
    if projected["canonical_sha256"] != CANONICAL_SHA256:
        raise ValueError("Unexpected projected data Canonical linkage")
    if [(item["role"], item["dialogue_id"]) for item in projected["dialogues"]] != order:
        raise ValueError("Expected only the ordered 120 Canonical Train/Validation dialogues")
    for item in projected["dialogues"]:
        if any(row["split"] != item["role"] or row["dialogue_id"] != item["dialogue_id"]
               or row["utterance_index"] != idx or set(row) != set(ROW_KEYS)
               for idx, row in enumerate(item["rows"])):
            raise ValueError("Invalid projected utterance order or fields")
    return projected


def process(args):
    projected = load_inputs(args.input, args.input_sha256)
    reference = json.loads(REFERENCE.read_bytes())
    if (
        file_sha256(REFERENCE) != REFERENCE_SHA256
        or file_sha256(BASE / "receipt.json") != A_RECEIPT_SHA256
        or file_sha256(args.ffmpeg) != reference["ffmpeg_sha256"]
        or file_sha256(args.detector) != DETECTOR_SHA256
        or file_sha256(V2 / "iemocap/native_3dcnn.py") != NATIVE_MODEL_SHA256
    ):
        raise ValueError("Pinned reference, baseline, detector or FFmpeg changed")
    local = args.output
    local.mkdir(parents=True, exist_ok=False)
    for view in ("B", "C", "evidence"):
        for role in ("train", "validation"):
            (local / view / role).mkdir(parents=True)
    index = json.loads((BASE / "receipt.json").read_bytes())["dialogues"]
    selected = projected["dialogues"][args.begin:args.end]
    receipts = index[args.begin:args.end]
    if not selected or len(selected) != args.end-args.begin:
        raise ValueError("Unexpected dialogue range")
    tasks = [(item["role"], item["dialogue_id"], item["rows"], args.ffmpeg, reference, local, base)
             for item, base in zip(selected, receipts, strict=True)]
    with (local / "receipt.jsonl").open("x", encoding="utf-8") as saved:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(args.detector,)) as pool:
            for i, item in enumerate(pool.map(gather_dialogue, tasks), args.begin):
                row = {"dialogue_index": i, **item}
                payload = json.dumps(row, allow_nan=False)
                saved.write(payload + "\n")
                saved.flush()
                print(payload, flush=True)
    metadata = {
        "source_manifest_sha256": projected["source_manifest_sha256"],
        "canonical_sha256": CANONICAL_SHA256, "input_sha256": args.input_sha256,
        "native_model_sha256": NATIVE_MODEL_SHA256, "reference_config_sha256": REFERENCE_SHA256,
        "ffmpeg_sha256": reference["ffmpeg_sha256"], "detector_sha256": DETECTOR_SHA256,
        "A_receipt_sha256": A_RECEIPT_SHA256,
        "implementation_sha256": file_sha256(Path(__file__).with_name("prepare_caches.py")),
        "face_pipeline_sha256": file_sha256(Path(__file__).with_name("face_pipeline.py")),
        "shard_code_sha256": file_sha256(__file__),
        "detector_settings": SETTINGS, "video": reference["video"], "panel": reference["panel"],
        "opencv": cv2.__version__, "numpy": np.__version__, "pilot": False,
        "test_used": False, "first_index": args.begin, "end_index_exclusive": args.end,
    }
    (local / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    project = commands.add_parser("project")
    project.add_argument("output", type=Path)
    run = commands.add_parser("run")
    for item in ("input", "output", "ffmpeg", "detector"):
        run.add_argument(f"--{item}", type=Path, required=True)
    run.add_argument("--input-sha256", required=True)
    for item in ("begin", "end", "workers"):
        run.add_argument(f"--{item}", type=int, required=True)
    args = parser.parse_args()
    if args.step == "project":
        emit_inputs(args.output)
        return
    if args.begin < 0 or args.end > 120 or not 1 <= args.workers <= 48:
        parser.error("Invalid dialogue range or worker count")
    process(args)


if __name__ == "__main__":
    main()
