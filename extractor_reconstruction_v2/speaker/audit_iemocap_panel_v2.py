"""Check actual V2 RGB panel crops against independent IEMOCAP point annotations."""

import argparse
import json
import sys
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
IEMOCAP = DIRECTORY.parent / "iemocap"
sys.path.insert(0, str(IEMOCAP))
import native_3dcnn as v2


def read_json(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = read_json(DIRECTORY / "protocol.json")
    if v2.file_sha256(args.manifest) != protocol["input_manifest_sha256"]:
        raise ValueError("Unexpected Train/Validation manifest")
    reference_file = DIRECTORY / "blind_reference_annotations.json"
    references = {row["utterance_id"]: (case, row) for case, row in read_json(reference_file).items()
                  if row["dataset"] == "IEMOCAP"}
    config_file = IEMOCAP / "cmn_style_100.json"
    config = read_json(config_file)
    if v2.file_sha256(args.ffmpeg) != config["ffmpeg_sha256"]:
        raise ValueError("Unexpected FFmpeg digest")
    archive_config = read_json(IEMOCAP / "archive_interface_512.json")
    if any(archive_config[key] != config[key] for key in ("video", "panel", "ffmpeg_sha256")):
        raise ValueError("The two IEMOCAP candidate branches no longer share panel extraction")

    results = {"train": [], "validation": []}
    with args.manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] not in results:
                raise ValueError("Only Train/Validation rows are allowed")
            if row["dataset"] != "IEMOCAP" or row["utterance_id"] not in references:
                continue
            case, reference = references[row["utterance_id"]]
            if any(row[k] != reference[k] for k in ("split", "dialogue_id", "speaker", "video_sha256")):
                raise ValueError(f"Reference identity changed at {case}")
            video = Path(row["video_path"])
            if v2.file_sha256(video) != reference["video_sha256"]:
                raise ValueError(f"Source video changed at {case}")
            frames = v2.decode(args.ffmpeg, video, row["media_start_seconds"],
                               row["media_end_seconds"], config["video"])
            if len(frames) != reference["sampled_frames"]:
                raise ValueError(f"Frame count changed at {case}")
            crop, reason, meta = v2.speaker_panel(frames, row, config["panel"])
            inside = []
            for mark in reference["annotations"]:
                if mark["status"] != "visible_target":
                    continue
                hit = False
                if crop is not None:
                    x, y = mark["normalized_face_center"]
                    left, top, right, bottom = meta["crop_xyxy"]
                    hit = left <= x * frames.shape[2] < right and top <= y * frames.shape[1] < bottom
                inside.append(hit)
            results[row["split"]].append({"case": case, "crop_emitted": crop is not None,
                                           "reason": reason, "face_centers_inside": inside, **meta})

    if sum(map(len, results.values())) != len(references):
        raise ValueError("Canonical manifest did not cover all IEMOCAP reference cases")
    aggregates = {}
    for split, rows in results.items():
        hits = [hit for row in rows for hit in row["face_centers_inside"]]
        aggregates[split] = {"clips": len(rows), "emitted": sum(row["crop_emitted"] for row in rows),
                             "points_inside": sum(hits), "reference_points": len(hits),
                             "cases": sorted(rows, key=lambda r: r["case"])}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"architecture_evaluation": "panel_path_only_no_model_initialized",
                   "references_sha256": v2.file_sha256(reference_file),
                   "v2_source_sha256": v2.file_sha256(IEMOCAP / "native_3dcnn.py"),
                   "v2_config_sha256": v2.file_sha256(config_file),
                   "alternate_config_sha256": v2.file_sha256(IEMOCAP / "archive_interface_512.json"),
                   "groups": aggregates}, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
