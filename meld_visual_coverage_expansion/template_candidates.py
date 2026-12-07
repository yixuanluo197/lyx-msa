"""Prepare private Canonical Train MELD identity review materials."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys


VALIDATION_SHA256 = "00e3eb366c03a84d268cdf7ebba8f1f8d88cc8ce45fd7447704abab660de03f5"
MISSING_TEMPLATE = "CANONICAL_ROLE_WITHOUT_TRAIN_IDENTITIES"
GENERIC_ROLES = {
    "All", "Cookie", "Doctor", "Guy", "Monica and Rachel", "Passerby", "Ross and Rachel",
    "Stage Manager", "The Dry Cleaner", "The Hot Girl", "TV Announcer", "Waitress", "Woman",
}
REVIEW_SEED = "meld-visual-coverage-train-templates-v1"
MIN_SOURCE_DIALOGUES = 2
SCAN_DIALOGUES = 8
SCAN_ROWS_PER_DIALOGUE = 2
REVIEW_ROWS_PER_ROLE = 4
WORKER = None


def source_key(row):
    return (row["dialogue_id"], row["utterance_id"], row["utterance_index"])


def order_key(*parts):
    name = json.dumps([REVIEW_SEED, *parts], ensure_ascii=True)
    return hashlib.sha256(name.encode()).hexdigest()


def validation_counts(path, roster):
    import numpy as np
    from extractor_reconstruction_v2.formal.speaker.matcher import require_digest

    require_digest(path, VALIDATION_SHA256)
    validation = {source_key(row): row["speaker"] for row in roster.values() if row["split"] == "validation"}
    with np.load(path, allow_pickle=False) as shard:
        keys = list(zip(shard["dialogue_id"], shard["utterance_id"], shard["utterance_index"]))
        reasons = shard["missing_reason"]
        valid = shard["valid"]
    if len(keys) != 1109 or len(set(keys)) != len(keys) or set(keys) != set(validation):
        raise ValueError("Frozen MELD visual shard and Canonical Validation roster disagree")
    if any((reason == "") != bool(ok) for reason, ok in zip(reasons, valid, strict=True)):
        raise ValueError("Frozen MELD visual flags and reasons disagree")
    return Counter(validation[key] for key, reason in zip(keys, reasons, strict=True) if reason == MISSING_TEMPLATE)


def plan_rows(roster, counts):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in roster.values():
        if row["split"] == "train" and row["speaker"] in counts:
            grouped[row["speaker"]][row["dialogue_id"]].append(row)

    plans, rows = {}, []
    for role, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        dialogues = grouped[role]
        available = [row for group in dialogues.values() for row in group]
        viable = defaultdict(list)
        for row in available:
            if row["video_path"] and row["video_sha256"] and (
                    row["utterance_end_seconds"] - row["utterance_start_seconds"] >= 2.0):
                viable[row["dialogue_id"]].append(row)
        reasons = ("AMBIGUOUS_OR_GROUP_ROLE" if role in GENERIC_ROLES else
                   "INSUFFICIENT_DISTINCT_TRAIN_DIALOGUES" if len(viable) < MIN_SOURCE_DIALOGUES else "")
        plan = {
            "validation_missing_template": count, "train_rows": len(available),
            "train_dialogues": len(dialogues), "train_dialogues_with_eligible_duration": len(viable),
            "status": reasons or "PENDING_HUMAN_REVIEW",
        }
        plans[role] = plan
        if reasons:
            continue
        for dialogue in sorted(viable, key=lambda d: order_key(role, d))[:SCAN_DIALOGUES]:
            rows.extend(sorted(viable[dialogue], key=lambda row: order_key(*source_key(row)))[:SCAN_ROWS_PER_DIALOGUE])
    return plans, rows


def init_worker():
    global WORKER
    from extractor_reconstruction_v2.formal.speaker.matcher import MeldSpeakerMatcher
    from extractor_reconstruction_v2.full_generation.meld_visual.raw import assets

    paths, _ = assets()
    WORKER = MeldSpeakerMatcher(paths["meld_matcher_templates"], paths["meld_matcher_sface"],
                                paths["meld_matcher_yunet"], paths["meld_matcher_frozen_config"])


def inspect_train_row(row):
    import numpy as np
    from extractor_reconstruction_v2.formal.speaker.matcher import evaluate

    if row["split"] != "train":
        raise ValueError("Speaker candidate media must come from Canonical Train")
    evidence = WORKER.evidence
    frame_count, cuts, tracks, error = evidence.observe_clip(row)
    result = {"row": row, "status": error or "NO_UNAMBIGUOUS_SYNCHRONOUS_TRACK",
              "track_count": len(tracks), "frame_count": frame_count, "cuts": cuts}
    if error:
        return result

    cfg = evidence.protocol["track_verification"]
    thresholds = WORKER.freeze["thresholds"]
    qualified = defaultdict(list)
    for index, track in enumerate(tracks):
        if (len(track["vectors"]) >= cfg["minimum_identity_frames_per_track"]
                and track["activity"] >= cfg["minimum_mouth_activity"] and track["sync"] is not None
                and track["sync"] >= thresholds["minimum_av_correlation"]):
            qualified[track["shot"]].append(index)

    unambiguous = []
    for indices in qualified.values():
        indices.sort(key=lambda index: (-tracks[index]["sync"], index))
        if (len(indices) == 1 or tracks[indices[0]]["sync"] - tracks[indices[1]]["sync"]
                >= cfg["same_role_multi_track_sync_margin"]):
            unambiguous.append(indices[0])
    if not unambiguous:
        return result

    eligible = []
    for index in unambiguous:
        track = tracks[index]
        if any(evaluate([track], WORKER.templates, role, cfg, thresholds)[0] for role in WORKER.templates):
            continue
        positions = np.linspace(0, len(track["track"]) - 1, min(3, len(track["track"])), dtype=int)
        examples = [track["track"][index] for index in positions]
        area = float(np.median([entry.landmarks[2] * entry.landmarks[3] for entry in track["track"]]))
        eligible.append({
            "track_index": index, "shot": track["shot"], "sync": track["sync"], "activity": track["activity"],
            "track_frames": len(track["track"]), "median_box_pixels": area,
            "examples": [{"frame": item.face.frame, "box_xywh": item.landmarks[:4].tolist()} for item in examples],
        })
    if not eligible:
        result["status"] = "CONFLICT_WITH_FROZEN_ROLE"
        return result
    result["candidate"] = min(eligible, key=lambda item: (-item["sync"], -item["track_frames"],
                                                          -item["median_box_pixels"], item["track_index"]))
    result["status"] = "PENDING_HUMAN_REVIEW"
    return result


def choose_review_cases(observations, plans):
    by_role = defaultdict(list)
    for observation in observations:
        by_role[observation["row"]["speaker"]].append(observation)
    selected = []
    for role, plan in plans.items():
        observed = by_role[role]
        ready = [item for item in observed if item["status"] == "PENDING_HUMAN_REVIEW"]
        ready.sort(key=lambda item: (-item["candidate"]["sync"], -item["candidate"]["track_frames"],
                                     -item["candidate"]["median_box_pixels"], order_key(*source_key(item["row"]))))
        role_cases, dialogues, digests = [], set(), set()
        for item in ready:
            row = item["row"]
            if row["dialogue_id"] in dialogues or row["video_sha256"] in digests:
                continue
            dialogues.add(row["dialogue_id"])
            digests.add(row["video_sha256"])
            role_cases.append(item)
            if len(role_cases) == REVIEW_ROWS_PER_ROLE:
                break
        plan.update(scanned_clips=len(observed), technical_candidate_clips=len(ready),
                    technical_candidate_dialogues=len({item["row"]["dialogue_id"] for item in ready}),
                    review_clips=len(role_cases), human_confirmations=0)
        if plan["status"] == "PENDING_HUMAN_REVIEW" and len(role_cases) < MIN_SOURCE_DIALOGUES:
            plan["status"] = "INSUFFICIENT_DISTINCT_TECHNICAL_CANDIDATES"
        selected.extend(role_cases)
    return sorted(selected, key=lambda item: order_key("case", *source_key(item["row"])))


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def emit_packet(output, cases, observations, plans, hashes):
    import cv2
    import imageio_ffmpeg
    import numpy as np
    from extractor_reconstruction_v2.formal.speaker.matcher import require_digest, sha256_file

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    assets = output / "media"
    assets.mkdir(mode=0o700)
    rows = []
    evidence = WORKER.evidence
    for index, observation in enumerate(cases, start=1):
        row = observation["row"]
        case_id = f"B{index:03d}"
        clip = assets / f"{case_id}.mp4"
        shutil.copyfile(row["video_path"], clip)
        require_digest(clip, row["video_sha256"])
        frames = evidence.video_frames(row)
        panels = []
        for sample in observation["candidate"]["examples"]:
            frame = frames[sample["frame"]].copy()
            x, y, w, h = (round(coord) for coord in sample["box_xywh"])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 255), 2)
            cv2.putText(frame, f"{sample['frame'] / evidence.video['fps']:.2f}s", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            panels.append(frame)
        sheet = assets / f"{case_id}.png"
        if not cv2.imwrite(str(sheet), np.concatenate(panels, axis=1)):
            raise IOError(f"Cannot write contact sheet {case_id}")
        observation["case_id"] = case_id
        observation["review_clip_sha256"] = sha256_file(clip)
        observation["contact_sheet_sha256"] = sha256_file(sheet)
        rows.append({"case_id": case_id, "expected_role": row["speaker"], "clip": str(clip.relative_to(output)),
                     "contact_sheet": str(sheet.relative_to(output)), "reviewer_id": "",
                     "character_identity": "", "on_screen_speaker": "", "track_quality": "",
                     "same_actor_identity_group": "", "notes": ""})
    fields = ("case_id", "expected_role", "clip", "contact_sheet", "reviewer_id", "character_identity",
              "on_screen_speaker", "track_quality", "same_actor_identity_group", "notes")
    for reviewer in ("A", "B"):
        write_csv(output / f"REVIEWER_{reviewer}.csv", rows, fields)
    (output / "INSTRUCTIONS.md").write_text(
        "# Train 身份模板独立审核\n\n"
        "两位审核者各填写自己的 CSV。播放带原声视频，参照带框接触图确认候选人脸。CSV 已注明目标角色，"
        "音画自动分数和模型结果均未提供给审核者。请各自核对后再对照。\n\n"
        "- 填写可核验的审核者 ID。身份、实际发声人和轨迹质量列各填 yes、no 或 uncertain。\n"
        "- 对同一角色核对不同片段是否是同一演员，使用同一身份组标识。演员更换、双胞胎、群体发声或"
        "反应镜头填备注。角色名称相同不能替代演员身份确认。\n"
        "- 仅两位独立审核者一致确认角色、在场发声和人脸轨迹，且同一演员来自至少两个不同 Train Dialogue，"
        "才允许提议模板。结果交叉核验后记录来源，未确认的候选保持待审。\n",
        encoding="utf-8",
    )
    hash_entries = {str(path.relative_to(output)): sha256_file(path) for path in sorted(output.rglob("*"))
                    if path.is_file()}
    receipt = {"status": "PENDING_HUMAN_REVIEW", "confirmed_new_roles": [], "roles": plans,
               "validation_rows": sum(plan["validation_missing_template"] for plan in plans.values()),
               "freeze_assets_sha256": hashes, "validation_visual_sha256": VALIDATION_SHA256,
               "input_manifest_sha256": evidence.protocol["canonical_train_validation_sha256"],
               "candidate_code_sha256": sha256_file(Path(__file__)),
               "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                               "numpy": np.__version__, "ffmpeg": imageio_ffmpeg.get_ffmpeg_version()},
               "admission_rule": {"independent_human_reviewers": 2, "minimum_train_dialogues": MIN_SOURCE_DIALOGUES},
               "observations": observations, "packet_files_sha256": hash_entries}
    (output / "TRAIN_TEMPLATE_CANDIDATE_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.output.exists():
        parser.error("Choose positive workers and a new private output directory")
    os.umask(0o077)
    sys.path.insert(0, str(args.runtime_root.resolve()))
    from extractor_reconstruction_v2.formal.speaker.matcher import canonical_rows
    from extractor_reconstruction_v2.full_generation.meld_visual.raw import assets

    roster = canonical_rows()
    _, hashes = assets()
    validation = args.runtime_root / "features_reconstructed_v2/full_generation/MELD/visual/validation.npz"
    counts = validation_counts(validation, roster)
    plans, rows = plan_rows(roster, counts)
    print(f"Scanning {len(rows)} Canonical Train clips for {len(counts)} Validation-rejected roles", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        observations = list(pool.map(inspect_train_row, rows, chunksize=1))
    cases = choose_review_cases(observations, plans)
    init_worker()
    emit_packet(args.output, cases, observations, plans, hashes)
    print(json.dumps({"scan_status": Counter(item["status"] for item in observations),
                      "clip_count": len(cases), "role_count": len({item["row"]["speaker"] for item in cases}),
                      "confirmed_new_roles": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
