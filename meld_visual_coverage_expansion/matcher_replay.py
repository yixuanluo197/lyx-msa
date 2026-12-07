"""Reconcile Validation matcher arms and prepare private, independent blind review."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess

import numpy as np

DATASET = "MELD"
ROLE = "validation"
HIST = Path("features_reconstructed_v2/av_rebuild_20261204/meld_visual")
SOURCE = Path("features_reconstructed/train_validation_input_manifest.jsonl")
ROSTER_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
RAW_RECEIPT = Path("audio_visual_reconstruction/evidence/meld_visual/VALIDATION_RAW_RECEIPT.json")
ARCHIVES = {"v0": "v2", "v2": "finite_sync_010"}
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
STRATA = ("newly_accepted", "originally_accepted", "rejected_by_both")
POLICY = {
    "split": ROLE,
    "scope": "MELD only",
    "seed": "LYX-MELD-visual-coverage-new-review-v1",
    "target_cases_per_stratum": 12,
    "minimum_distinct_dialogues_per_stratum": 6,
    "reviewers": 2,
    "independence": "Exclude prior reviewed Validation dialogues; at most one sampled case per current Dialogue.",
    "boxes": "At each supplied frame mark a normalized face box and indicate speaking status or absent/uncertain. Review audio in real time. Record face switches, wrong-person reaction shots and alignment conflicts.",
    "pass_rule": "Per accepting arm, require six or more scorable independently double-reviewed newly accepted cases and six or more scorable original controls in distinct Dialogue IDs. Both reviewers must confirm the target actor and audiovisual alignment in all scorable accepted cases. A wrong actor, wrongly accepted reaction shot, unreliable track/sync, disagreements, unresolved edits, or insufficient scorable cases block promotion. Box audit uses intersection-over-union >= 0.50 when a selected frame meets the anchor; unscorable anchors never count as passes.",
    "review_state": "PENDING_HUMAN_REVIEW",
    "test_accessed": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def key(row):
    return tuple(int(row[k]) for k in KEYS)


def raw_rows(asset_root):
    source = asset_root / SOURCE
    require(file_sha(source) == ROSTER_SHA, "Original raw MELD source index digest changed")
    rows = {}
    with source.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            require(row["split"] in {"train", ROLE}, "Held-out row outside the signed raw input scope")
            if row["split"] == ROLE and row["dataset"] == DATASET:
                keep = (*KEYS, "utterance_index", "dataset", "split", "speaker", "video_path", "video_sha256",
                        "media_start_seconds", "media_end_seconds")
                value = {name: row[name] for name in keep}
                value["label_mask"] = row["label"] is not None
                require(key(value) not in rows, "Repeated Validation identity")
                rows[key(value)] = value
    require(len(rows) == 1109 and len({k[0] for k in rows}) == 114, "Validation roster count differs")
    return rows


def read_arm(root, receipt, policy, source_rows):
    records = {}
    selection = receipt["matcher_thresholds"]
    require(selection[ARCHIVES["v0"]]["minimum_av_correlation"] == 0.15 and
            selection[ARCHIVES["v2"]] == {**selection[ARCHIVES["v0"]], "minimum_av_correlation": 0.10},
            "The threshold replay differs beyond the fixed sync parameter")
    for entry in receipt["chunks"]:
        path = root / entry["file"]
        require(file_sha(path) == entry["sha256"], "Frozen matcher chunk receipt drifted")
        chunk = read_json(path)
        archive = root / policy / path.with_suffix(".npz").name
        require(file_sha(archive) == chunk["members"][policy]["sha256"], "Frozen crop chunk changed")
        with np.load(archive, allow_pickle=False) as data:
            rows = list(zip(*(data[k].tolist() for k in KEYS), strict=True))
            offsets, gray, reasons, media = (data[k] for k in ("offsets", "gray", "reasons", "input_sha256"))
            require(len(rows) == chunk["end"] - chunk["begin"] and offsets.shape == (len(rows) + 1,)
                    and offsets[0] == 0 and offsets[-1] == len(gray) and gray.dtype == np.uint8
                    and gray.shape[1:] == (64, 64) and np.array_equal(np.diff(offsets) > 0, reasons == "")
                    and np.all(np.diff(offsets) >= 0), "Invalid frozen crop fields or selected lengths")
            for i, ident in enumerate(rows):
                require(ident in source_rows and ident not in records
                        and media[i] == (source_rows[ident]["video_sha256"] or ""),
                        "Replayed row or original video differs from signed Validation")
                records[ident] = (str(reasons[i]), gray[offsets[i]:offsets[i + 1]].copy())
    require(records.keys() == source_rows.keys(), "Matcher policies do not cover every Validation key")
    return records


def v0_parity(asset_root, repo, rows, incumbent):
    manifest = read_json(repo / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json")
    relative = "features_reconstructed_v2/full_generation/MELD/visual/validation.npz"
    path = asset_root / relative
    # Manifest layout is pinned and verification fails if the Validation shard digest is absent.
    expected = manifest["shards"]["MELD/visual/validation"]["sha256"]
    require(file_sha(path) == expected, "Original frozen visual features changed")
    source = {}
    with np.load(path, allow_pickle=False) as shard:
        use = "source_utterance_index" if "source_utterance_index" in shard.files else "utterance_index"
        positions = {(d, u): i for i, (d, u) in enumerate(zip(
            shard["dialogue_id"].tolist(), shard["utterance_id"].tolist(), strict=True))}
        require(len(positions) == len(rows), "Frozen visual row identities differ")
        for ident in rows:
            i = positions[ident[:2]]
            require(shard[use][i] == rows[ident][use]
                    and str(shard["missing_reason"][i]) == incumbent[ident][0]
                    and bool(shard["valid"][i]) == bool(len(incumbent[ident][1])),
                    "V0 equality with original frozen validity/reasons failed")
            source[ident] = i
    return expected


def history_dialogues(repo):
    rosters = [
        ("audio_visual_reconstruction/MELD_BLIND_ROSTER.json", False),
        ("audio_visual_reconstruction/MELD_BLIND_CONFIRMATION_ROSTER.json", True),
        ("extractor_reconstruction_v2/formal/speaker/reference_roster.json", False),
        ("extractor_reconstruction_v2/speaker/blind_reference_annotations.json", False),
    ]
    excluded, hashes = set(), {}
    for name, only_val in rosters:
        path = repo / name
        hashes[name] = file_sha(path)
        for row in read_json(path).values():
            if row.get("dataset", DATASET) == DATASET and (only_val or row.get("split") == ROLE):
                excluded.add(int(row["dialogue_id"]))
    return excluded, hashes


def blind_select(rows, mask, excluded):
    """Use independent Dialogue sampling and balance available roles in each stratum."""
    selected, used = {}, set(excluded)
    for stratum in STRATA:
        by_role = {}
        for ident, source in rows.items():
            if mask[ident] == stratum and source["video_path"]:
                by_role.setdefault(source["speaker"], []).append(ident)
        order = lambda marker, *items: digest([POLICY["seed"], marker, *items])
        speaker_order = sorted(by_role, key=lambda name: order("role-order", name))
        for name, queue in by_role.items():
            queue.sort(key=lambda ident: order(stratum, name, *ident))
        part = {}
        while len(part) < POLICY["target_cases_per_stratum"]:
            found = False
            for name in speaker_order:
                queue = by_role[name]
                while queue and queue[0][0] in used:
                    queue.pop(0)
                if not queue:
                    continue
                ident = queue.pop(0)
                used.add(ident[0])
                part[ident] = stratum
                found = True
                if len(part) == POLICY["target_cases_per_stratum"]:
                    break
            if not found:
                break
        selected.update(part)
    return dict(sorted(selected.items(), key=lambda pair: digest([POLICY["seed"], "blind-order", *pair[0]])))


def replay(asset_root, repo, output):
    rows = raw_rows(asset_root)
    raw = asset_root / HIST / "raw" / ROLE
    original = raw / "receipt.json"
    pinned = repo / RAW_RECEIPT
    require(file_sha(original) == file_sha(pinned), "Historical Validation receipt differs from public freeze")
    receipt = read_json(original)
    require(receipt["split"] == ROLE and receipt["role_count"] == len(rows)
            and receipt["media_override_sha256"] is None and receipt["rows_sha256"] == digest(list(rows.values())),
            "Invalid source roster in archived matcher")
    require(receipt["matcher_source_sha256"] == file_sha(repo / "audio_visual_reconstruction/meld_visual.py")
            and receipt["assets_sha256"]["meld_matcher_source"] ==
            file_sha(repo / "extractor_reconstruction_v2/formal/speaker/matcher.py"),
            "Matcher source no longer matches the signed replay")
    arms = {name: read_arm(raw, receipt, policy, rows) for name, policy in ARCHIVES.items()}
    v0, v2 = arms["v0"], arms["v2"]
    feature_sha = v0_parity(asset_root, repo, rows, v0)
    old = {ident for ident, (_, frames) in v0.items() if len(frames)}
    new = {ident for ident, (_, frames) in v2.items() if len(frames)}
    gains = [ident for ident in rows if ident in new - old]
    rejected = rows.keys() - (old | new)
    require(old <= new and (len(old), len(new), len(gains), len(rejected)) == (445, 500, 55, 609),
            "Archived threshold comparison differs from its frozen count")
    changed_accepted = sum(not np.array_equal(v0[k][1], v2[k][1]) for k in old)
    reasons = {name: dict(Counter(reason for reason, _ in records.values() if reason))
               for name, records in arms.items()}
    require(all(reasons[name] == receipt["policies"][policy]["missing_reasons"] for name, policy in ARCHIVES.items()),
            "Archived missing-reason totals differ")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    mask = {ident: ("originally_accepted" if ident in old else "newly_accepted" if ident in new else "rejected_by_both")
            for ident in rows}
    excluded, rosters = history_dialogues(repo)
    review_cases = blind_select(rows, mask, excluded)
    locked = output / "review_protocol.json"
    if not locked.exists():
        write_json(locked, {**POLICY, "archived_validation_matcher_sha256": file_sha(original),
                            "previous_review_roster_sha256": rosters, "excluded_dialogue_count": len(excluded)})
    require(all(read_json(locked)[k] == v for k, v in POLICY.items()), "Blind review protocol changed")
    records = output / "rows.jsonl"
    with records.open("x", encoding="utf-8") as f:
        for ident, row in rows.items():
            entry = dict(zip(KEYS, ident, strict=True))
            entry.update(speaker=row["speaker"], v0_valid=ident in old, v0_reason=v0[ident][0],
                         v2_valid=ident in new, v2_reason=v2[ident][0],
                         v0_crop_count=len(v0[ident][1]), v2_crop_count=len(v2[ident][1]))
            f.write(json.dumps(entry, separators=(",", ":")) + "\n")
    crop_archive = output / "new_v2_crops.npz"
    np.savez(crop_archive,
             **{field: np.asarray([ident[index] for ident in gains], dtype=np.int64)
                for index, field in enumerate(KEYS)},
             offsets=np.r_[0, np.cumsum([len(v2[ident][1]) for ident in gains], dtype=np.int64)],
             gray=np.concatenate([v2[ident][1] for ident in gains]),
             input_sha256=np.asarray([rows[key]["video_sha256"] for key in gains]))
    proof = {
        "dataset": DATASET, "split": ROLE, "test_accessed": False,
        "status": "PENDING_HUMAN_REVIEW", "rows": len(rows), "rows_sha256": file_sha(records),
        "historical_matcher_receipt_sha256": file_sha(original), "frozen_visual_sha256": feature_sha,
        "validation_raw_index_sha256": ROSTER_SHA, "frozen_assets_sha256": receipt["assets_sha256"],
        "thresholds": {name: receipt["matcher_thresholds"][policy] for name, policy in ARCHIVES.items()},
        "technical_coverage": {"v0": len(old), "v2": len(new)}, "rejected_reasons": reasons,
        "track_decisions": {name: receipt["policies"][policy]["track_decisions"] for name, policy in ARCHIVES.items()},
        "new_v2_count": len(gains), "v2_lost": len(old - new), "v2_changed_incumbent_crops": changed_accepted,
        "v2_gains_by_speaker": dict(Counter(rows[k]["speaker"] for k in gains)),
        "v2_gain_previous_reasons": dict(Counter(v0[k][0] for k in gains)),
        "new_v2_crops_sha256": file_sha(crop_archive),
        "review_protocol_sha256": file_sha(locked),
        "review_cases_by_stratum": dict(Counter(review_cases.values())),
        "previous_review_excluded_dialogues": len(excluded),
    }
    private_map = output / "private_blind_mapping.json"
    write_json(private_map, {f"review_{i:03d}": {**row, "stratum": stratum} for i, (ident, stratum)
                            in enumerate(review_cases.items(), 1) for row in [rows[ident]]})
    write_json(output / "replay_receipt.json", proof)
    print(f"MELD Validation: {len(old)}→{len(new)} ({len(gains)} technical additions); staged signed crops.", flush=True)


def _worker_start():
    from audio_visual_reconstruction.meld_visual import evidence_context

    global CONTEXT
    CONTEXT = evidence_context()


def diagnose(row):
    from audio_visual_reconstruction.meld_visual import run_policies

    matcher, templates, thresholds, _ = CONTEXT
    outcomes, counts = run_policies(row, matcher, templates, thresholds, tuple(ARCHIVES.values()))
    result, crops = {}, {}
    for arm, name in ARCHIVES.items():
        faces, reason, tracks = outcomes[name]
        result[arm] = {
            "reason": "" if faces else reason,
            "tracks": tracks,
            "selected": [{"frame": int(face.frame), "box": [float(x) for x in face.box]} for face in faces],
        }
        crops[arm] = np.stack([face.gray for face in faces]) if faces else np.empty((0, 64, 64), np.uint8)
    return result, crops, counts


def summarize_diagnostics(result, gains, control_changes):
    counters = {arm: Counter() for arm in ARCHIVES}
    added = []
    for ident, row in result.items():
        for arm, matcher in row["arms"].items():
            counters[arm].update(track["decision"] for track in matcher["tracks"])
        if ident in gains:
            winner = [t for t in row["arms"]["v2"]["tracks"] if t["decision"] == "ACCEPTED"]
            require(bool(winner) and all(0.10 <= t["av_sync"] < 0.15 for t in winner),
                    "A newly accepted clip contains a track outside the threshold band")
            added.extend(winner)
    return {
        "replayed_cases": len(result),
        "replayed_newly_accepted": len(gains),
        "replayed_changed_incumbent": len(control_changes),
        "track_decisions": {arm: dict(counter) for arm, counter in counters.items()},
        "added_selected_tracks": len(added),
        "added_track_min_sync": min(t["av_sync"] for t in added),
        "added_track_max_sync": max(t["av_sync"] for t in added),
        "added_track_lag_frames": dict(Counter(t["av_lag_frames"] for t in added)),
    }


def render_case(case, row, review_dir, matcher):
    import cv2

    frames = matcher.video_frames(row)
    require(len(frames) > 0, "A sampled Validation clip cannot be decoded")
    roi = list(dict.fromkeys(round((len(frames) - 1) * q) for q in (.2, .5, .8)))
    width, height = 512, 288
    still = np.zeros((height + 24, width * len(roi), 3), np.uint8)
    for i, idx in enumerate(roi):
        x = i * width
        still[24:, x:x + width] = frames[idx]
        cv2.putText(still, f"{case}   frame {idx}   {idx / matcher.video['fps']:.3f} s", (x + 8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    require(cv2.imwrite(str(review_dir / f"{case}_frames.png"), still), "Cannot write blind frame packet")
    command = [matcher.ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1", "-n"]
    start, end = (row[k] for k in ("media_start_seconds", "media_end_seconds"))
    if start is not None:
        command += ["-ss", f"{start:.6f}"]
    command += ["-i", row["video_path"]]
    if end is not None:
        require(start is not None and end > start, "MELD review timestamp invalid")
        command += ["-t", f"{end - start:.6f}"]
    command += ["-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
                "-c:v", "libx264", "-threads:v", "1", "-c:a", "aac",
                "-metadata", "title=", "-metadata", "comment=", str(review_dir / f"{case}.mp4")]
    subprocess.run(command, check=True, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return roi


def write_review_forms(review_dir, manual_entries):
    fields = [
        "reviewer", "case", "expected_speaker", "frame", "timestamp_seconds",
        "visibility", "box_x0", "box_y0", "box_x1", "box_y1", "speaking_at_anchor",
        "reaction_shot", "track_continuity", "audio_video_sync", "comment",
    ]
    for reviewer in ("A", "B"):
        with (review_dir / f"reviewer_{reviewer}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows({**r, "reviewer": reviewer} for r in manual_entries)
    (review_dir / "INSTRUCTIONS.md").write_text(
        "# MELD Validation 人工盲审\n\n"
        "审核者 A 与 B 各自打开 MP4（听原声）和三处无框原视频截图，再单独填写 CSV。"
        "填写目标角色是否可见、是否说话、是否为反打镜头，并检查人脸轨迹及声音是否同步。"
        "可见时按截图归一化坐标填写脸框（左上和右下角，总范围 0 至 1）；"
        "看不到目标脸可填 absent，不能判断可填 uncertain。说话、反打、轨迹和同步分别填 yes、no 或 uncertain。"
        "Track continuity 用 yes 表示能连续追踪同一目标说话人，audio_video_sync 用 yes 表示嘴部与音轨一致。"
        "查看整段剪辑，再按截图标注相应时间点。请独立提交，保留不确定判断。"
        "两份表封存后才会由协调员统一与机器轨迹核对。\n", encoding="utf-8")


def prepare_review(asset_root, repo, output, workers):
    import cv2
    import imageio_ffmpeg

    from audio_visual_reconstruction.meld_visual import evidence_context

    signed = read_json(output / "replay_receipt.json")
    require(file_sha(output / "review_protocol.json") == signed["review_protocol_sha256"] and
            file_sha(output / "rows.jsonl") == signed["rows_sha256"], "Blind review selection drifted")
    raw = asset_root / HIST / "raw" / ROLE
    receipt = read_json(raw / "receipt.json")
    require(file_sha(raw / "receipt.json") == signed["historical_matcher_receipt_sha256"],
            "Original Validation matcher receipt changed")
    rows = raw_rows(asset_root)
    arms = {name: read_arm(raw, receipt, policy, rows) for name, policy in ARCHIVES.items()}
    private_map = read_json(output / "private_blind_mapping.json")
    mask = {
        ident: "originally_accepted" if len(arms["v0"][ident][1])
        else "newly_accepted" if len(arms["v2"][ident][1])
        else "rejected_by_both"
        for ident in rows
    }
    excluded, roster_hashes = history_dialogues(repo)
    locked = read_json(output / "review_protocol.json")
    expected_review = blind_select(rows, mask, excluded)
    require(locked["previous_review_roster_sha256"] == roster_hashes
            and [(key(row), row["stratum"]) for row in private_map.values()] == list(expected_review.items())
            and all({k: row[k] for k in rows[key(row)]} == rows[key(row)] for row in private_map.values()),
            "The private review mapping differs from the locked independent selection")
    gains, changed = set(), set()
    for ident in rows:
        v0, v2 = (arms[name][ident][1] for name in ARCHIVES)
        if not len(v0) and len(v2):
            gains.add(ident)
        elif len(v0) and not np.array_equal(v0, v2):
            changed.add(ident)
    wanted = sorted(gains | changed | {key(row) for row in private_map.values()})
    detailed = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"), initializer=_worker_start) as pool:
        for ident, (evidence, current, counts) in zip(
                wanted, pool.map(diagnose, [rows[k] for k in wanted], chunksize=1), strict=True):
            require(all(np.array_equal(current[arm], arms[arm][ident][1])
                        and evidence[arm]["reason"] == arms[arm][ident][0] for arm in ARCHIVES),
                    "New matcher diagnostics do not reproduce archived selected crops")
            detailed[ident] = {**dict(zip(KEYS, ident, strict=True)), "arms": evidence, "video_sha256": rows[ident]["video_sha256"],
                               "counts": dict(zip(("frames", "checked", "detected", "aligned", "cuts", "tracks"),
                                                  (int(v) for v in counts), strict=True))}
    stats = summarize_diagnostics(detailed, gains, changed)
    matcher, _, _, assets = evidence_context()
    require(assets == signed["frozen_assets_sha256"], "Review runtime assets differ")
    review_dir = output / "reviewer_packet"
    review_dir.mkdir(mode=0o700, exist_ok=False)
    review_rows = []
    for case, row in private_map.items():
        anchors = render_case(case, row, review_dir, matcher)
        row["anchors"] = anchors
        review_rows.extend({"case": case, "expected_speaker": row["speaker"], "frame": a,
                            "timestamp_seconds": f"{a / matcher.video['fps']:.3f}"} for a in anchors)
    write_review_forms(review_dir, review_rows)
    write_json(output / "private_frame_mapping.json", private_map)
    details_file = output / "diagnostics.jsonl"
    with details_file.open("x", encoding="utf-8") as f:
        for value in detailed.values():
            f.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    historical = repo / "audio_visual_reconstruction/evidence/meld_visual/BLIND_CONFIRMATION_RESULT.json"
    old = read_json(historical)
    facts = {
        "old_confirmation_receipt_sha256": file_sha(historical), "old_first_review_counts": old["summary"],
        "old_finite_threshold_remained_unpromoted": True,
        "details_sha256": file_sha(details_file), "diagnostics": stats,
        "review_mapping_sha256": file_sha(output / "private_frame_mapping.json"),
        "review_packet_sha256": {p.name: file_sha(p) for p in sorted(review_dir.iterdir())},
        "review_count": len(private_map), "reviewer_assignments_received": 0,
        "human_verified_new_utterances": 0, "new_blind_review_completed": False,
        "review_status": "PENDING_HUMAN_REVIEW",
        "replay_runtime": {"opencv": cv2.__version__, "numpy": np.__version__,
                           "ffmpeg_sha256": file_sha(Path(imageio_ffmpeg.get_ffmpeg_exe())), "workers": workers},
    }
    write_json(output / "receipt.json", {**signed, **facts})
    print(f"MELD exact matcher replay: {stats['replayed_cases']} clips; blind packet: {len(private_map)} clips.",
          flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", choices=("archive", "review"), default="archive")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output == args.asset_root.resolve() / "formal_modality_interference/local/meld_visual_coverage_expansion/matcher",
            "Use the private ignored matcher directory")
    if args.phase == "archive":
        replay(args.asset_root.resolve(), args.repo.resolve(), output)
    else:
        require(1 <= args.workers <= 12, "Use one to twelve reviewed CPU workers")
        prepare_review(args.asset_root.resolve(), args.repo.resolve(), output, args.workers)


if __name__ == "__main__":
    main()
