"""Prepare prediction-blind MELD crops and verify the final matcher on held-out clips."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from matcher import (
    PROTOCOL, RUNTIME, VisualEvidence, canonical_rows, evaluate, load_json, sha256_file,
)


BLIND = Path(__file__).resolve().parents[2] / "speaker/blind_reference_annotations.json"
V1_RESULT = BLIND.with_name("matching_audit_evidence.json")
FIELDS = ("split", "dialogue_id", "utterance_id", "speaker", "video_sha256")


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def case_key(row):
    return row["split"], row["dialogue_id"], row["utterance_id"]


def old_cases():
    return {key: row for key, row in load_json(BLIND).items() if row["dataset"] == "MELD"}


def roster(rows, protocol):
    old = list(old_cases().values())
    dialogues = {(row["split"], row["dialogue_id"]) for row in old}
    hashes = {row["video_sha256"] for row in old}
    samples = {}
    for split, count in protocol["roster_candidates"].items():
        for role in protocol["role_ids"]:
            candidates = [row for row in rows.values() if row["speaker"] == role and row["split"] == split
                          and row["video_path"] and row["utterance_end_seconds"] - row["utterance_start_seconds"]
                          >= protocol["minimum_media_duration_seconds"]]

            def rank(row):
                value = [protocol["roster_seed"], *case_key(row)]
                return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

            number = 0
            for row in sorted(candidates, key=rank):
                dialogue = (split, row["dialogue_id"])
                if dialogue in dialogues or row["video_sha256"] in hashes:
                    continue
                number += 1
                dialogues.add(dialogue)
                hashes.add(row["video_sha256"])
                samples[f"{split}-{role}-{number:02d}"] = row
                if number == count:
                    break
            if number != count:
                raise ValueError(f"Not enough distinct clips for {split}/{role}")
    return samples


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    detector = VisualEvidence(args.sface)
    rows = roster(canonical_rows(), detector.protocol)
    width, height, title = 352, 198, 25
    references = {}
    by_role = defaultdict(list)
    for case, row in rows.items():
        by_role[(row["split"], row["speaker"])].append((case, row))
    for (split, speaker), cases in by_role.items():
        sheet = np.zeros((len(cases) * (height + title), 3 * width, 3), dtype=np.uint8)
        for i, (case, row) in enumerate(cases):
            frames = detector.video_frames(row)
            anchors = sorted({round((len(frames) - 1) * pct) for pct in detector.protocol["annotation_fractions"]})
            references[case] = {k: row[k] for k in FIELDS}
            references[case].update(sampled_frames=len(frames), anchors=anchors)
            y = i * (height + title)
            for j, index in enumerate(anchors):
                tile = cv2.resize(frames[index], (width, height))
                # Border ticks assist annotation without showing predicted boxes.
                for tick in range(1, 10):
                    x_t, y_t = round(width * tick / 10), round(height * tick / 10)
                    cv2.line(tile, (x_t, 0), (x_t, 6), (235, 235, 235), 1)
                    cv2.line(tile, (0, y_t), (6, y_t), (235, 235, 235), 1)
                x = j * width
                sheet[y + title:y + title + height, x:x + width] = tile
                cv2.putText(sheet, f"{case}, {index}", (x + 4, y + 17),
                            cv2.FONT_HERSHEY_SIMPLEX, .47, (225, 225, 225), 1, cv2.LINE_AA)
        path = args.output / f"{split}-{speaker}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise OSError(f"Could not save {path}")
    write_json(args.output / "roster.json", references)


def read_annotations(path, available):
    annotations = load_json(path)
    if set(annotations) != set(available):
        raise ValueError("The annotations must cover the exact frozen roster")
    result = {}
    for case, row in available.items():
        points = annotations[case]
        if len(points) != len(row["anchors"]):
            raise ValueError(f"Annotated anchor count drift for {case}")
        marks = []
        for frame, point in zip(row["anchors"], points):
            if point in ("absent", "uncertain"):
                label = "target_face_not_visible" if point == "absent" else "indeterminate"
                marks.append({"frame": frame, "status": label})
            else:
                x, y = point
                if not (0 <= x < 1 and 0 <= y < 1):
                    raise ValueError(f"Face center outside the frame: {case}")
                marks.append({"frame": frame, "status": "visible_target", "normalized_face_center": [x, y]})
        result[case] = {**row, "annotations": marks}
    return result


def includes_point(box, x, y, width, height):
    left, top, w, h = box
    return left <= width * x <= left + w and top <= height * y <= top + h


def fit_templates(detector, rows, annotations):
    templates, counts, used = defaultdict(list), Counter(), []
    for case, item in annotations.items():
        if item["split"] != "train":
            raise ValueError("Only Canonical Train may enroll identity templates")
        row = rows[case_key(item)]
        frames = detector.video_frames(row)
        if len(frames) != item["sampled_frames"] or any(row[field] != item[field] for field in FIELDS):
            raise ValueError(f"Training annotation provenance drift for {case}")
        vectors = []
        for mark in item["annotations"]:
            if mark["status"] != "visible_target":
                continue
            index = mark["frame"]
            matches = [o for o in detector.observations(frames[index], index)
                       if includes_point(o.face.box, *mark["normalized_face_center"],
                                         detector.video["width"], detector.video["height"])]
            if len(matches) == 1:
                vectors.append(detector.embed(frames[index], matches[0]))
        if vectors:
            role = item["speaker"]
            templates[role].extend(vectors)
            counts[role] += 1
            used.append({"case": case, "role": role, "dialogue_id": row["dialogue_id"], "anchors": len(vectors)})
    minimum = detector.protocol["minimum_train_dialogues_per_role"]
    required = detector.protocol["role_ids"]
    if any(counts[role] < minimum for role in required):
        raise ValueError(f"Insufficient Train identity support across distinct dialogues: {dict(counts)}")
    return {role: np.stack(templates[role]) for role in required}, used


def observations(detector, rows, annotations):
    result = {}
    for case, reference in annotations.items():
        row = rows[case_key(reference)]
        if any(row[field] != reference[field] for field in FIELDS):
            raise ValueError(f"Canonical reference drift at {case}")
        count, cuts, tracks, error = detector.observe_clip(row)
        if count and count != reference["sampled_frames"]:
            raise ValueError(f"Frame anchor drift at {case}")
        result[case] = count, cuts, tracks, error
    return result


def score(detector, samples, prepared, templates, thresholds, details=False):
    decisions = []
    statistics = Counter()
    for case, reference in samples.items():
        count, cuts, tracks, error = prepared[case]
        if error is None:
            selected, reason, evidence = evaluate(tracks, templates, reference["speaker"],
                                                  detector.protocol["track_verification"], thresholds)
        else:
            selected, reason, evidence = [], error, []
        boxes = {face.frame: face.box for face in selected}
        hits = []
        for mark in reference["annotations"]:
            index = mark["frame"]
            if mark["status"] == "indeterminate" or index not in boxes:
                continue
            matched = mark["status"] == "visible_target" and includes_point(
                boxes[index], *mark["normalized_face_center"], detector.video["width"], detector.video["height"])
            hits.append({"frame": index, "reference_status": mark["status"], "correct": bool(matched)})
        statistics["clips"] += 1
        statistics["accepted_clips"] += bool(boxes)
        statistics["rejected_clips"] += not boxes
        statistics["clips_with_shot_boundaries"] += bool(cuts)
        statistics["comparable_anchors"] += len(hits)
        statistics["correct_anchors"] += sum(entry["correct"] for entry in hits)
        if hits:
            statistics["comparable_accepted_clips"] += 1
            if all(entry["correct"] for entry in hits):
                statistics["all_comparable_anchors_correct_clips"] += 1
            else:
                statistics["incorrect_accepted_clips"] += 1
        if boxes and not hits:
            statistics["unscorable_accepted_clips"] += 1
        if not boxes and any(mark["status"] == "visible_target" for mark in reference["annotations"]):
            statistics["rejected_visible_target_clips"] += 1
        if details:
            decisions.append({"case": case, "expected_role": reference["speaker"], "accepted": bool(boxes),
                              "decision": reason, "sampled_frames": count, "shot_boundaries": cuts,
                              "selected_frames": list(boxes), "comparable_anchors": hits, "tracks": evidence})
    numbers = dict(sorted(statistics.items()))
    if details:
        numbers["cases"] = decisions
    return numbers


def fit_and_select(args):
    args.output.mkdir(parents=True, exist_ok=False)
    detector = VisualEvidence(args.sface)
    rows = canonical_rows()
    roster_json = load_json(args.roster)
    recreated = roster(rows, detector.protocol)
    if set(roster_json) != set(recreated) or any(
            any(row[k] != recreated[case][k] for k in FIELDS) for case, row in roster_json.items()):
        raise ValueError("The Train/development roster differs from the deterministic manifest")
    marked = read_annotations(args.annotations, roster_json)
    training = {key: row for key, row in marked.items() if row["split"] == "train"}
    development = {key: row for key, row in marked.items() if row["split"] == "validation"}
    templates, used = fit_templates(detector, rows, training)
    template_file = args.output / "identity_templates.npz"
    with template_file.open("xb") as handle:
        np.savez_compressed(handle, **templates)
    development_observations = observations(detector, rows, development)
    grid = detector.protocol["validation_grid"]
    candidates = []
    for values in itertools.product(*grid.values()):
        thresholds = dict(zip(grid, values))
        receipt = score(detector, development, development_observations, templates, thresholds)
        candidates.append({"thresholds": thresholds, "results": receipt})
    feasible = [m for m in candidates if m["results"].get("incorrect_accepted_clips", 0) == 0
                and m["results"].get("correct_anchors", 0)]
    if not feasible:
        write_json(args.output / "validation_grid.json", candidates)
        raise ValueError("Development input has no passing non-vacuous candidate")
    chosen = max(feasible, key=lambda entry: (
        entry["results"].get("all_comparable_anchors_correct_clips", 0),
        entry["results"].get("correct_anchors", 0),
        -entry["results"].get("unscorable_accepted_clips", 0),
        *entry["thresholds"].values(),
    ))
    freeze = {"status": "validation_selected", "roles": detector.protocol["role_ids"],
              "templates_sha256": sha256_file(template_file), "protocol_sha256": sha256_file(PROTOCOL),
              "matcher_sha256": sha256_file(Path(__file__).with_name("matcher.py")),
              "fit_audit_source_sha256": sha256_file(__file__),
              "annotation_sha256": sha256_file(args.annotations), "roster_sha256": sha256_file(args.roster),
              "thresholds": chosen["thresholds"], "fit_role": "train", "tuning_role": "validation",
              "classifier_asset_sha256": detector.protocol["model"]["sha256"],
              "selection_rule": "no comparable incorrect accepted clip; maximize correct clips then anchors, minimize unscorable accepts, prefer stricter thresholds"}
    write_json(args.output / "frozen_matching.json", freeze)
    development_score = score(detector, development, development_observations, templates, chosen["thresholds"], True)
    external = old_cases()
    external_scores = {}
    for split in ("train", "validation"):
        subset = {case: row for case, row in external.items() if row["split"] == split}
        external_scores[split] = score(detector, subset, observations(detector, rows, subset),
                                      templates, chosen["thresholds"], True)
    baseline = load_json(V1_RESULT)
    comparison = {split: baseline["grouped"][f"MELD/{split}"] for split in ("train", "validation")}
    write_json(args.output / "matching_audit.json", {
        "scope": "no Test, independent dialogues and source hashes for enrolment, development, and historical audit",
        "train_templates_per_role": {role: len(values) for role, values in templates.items()},
        "train_support": used, "development_candidates": candidates, "development_selected": development_score,
        "historical_blind": external_scores,
        "historical_v1": {split: {k: v for k, v in values.items() if k != "cases"}
                          for split, values in comparison.items()},
        "historical_reference_sha256": sha256_file(BLIND),
        "historical_v1_results_sha256": sha256_file(V1_RESULT),
        "frozen_matching_sha256": sha256_file(args.output / "frozen_matching.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "fit-and-audit"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--sface", type=Path, required=True)
        if name == "fit-and-audit":
            command.add_argument("--roster", type=Path, required=True)
            command.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(RUNTIME.resolve()):
        parser.error("Use a separate run path under features_reconstructed_v2/formal/speaker")
    if args.action == "prepare":
        prepare(args)
    else:
        fit_and_select(args)


if __name__ == "__main__":
    main()
