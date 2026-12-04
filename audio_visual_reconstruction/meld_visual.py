"""Reproduce and audit MELD MP4 to frozen, keyed DenseFace representations."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, KEYS, REPO, open_job, read_json, sha256 as file_hash, write_json,
)


HISTORICAL = REPO / "features_reconstructed_v2/full_generation"
ROLES = ("train", "validation")
CLASSES = ("Chandler", "Joey", "Monica", "Phoebe", "Rachel", "Ross")
POLICIES = {
    "v2": {},
    "role_margin_005": {"minimum_role_margin": 0.05},
    "finite_sync_010": {"minimum_av_correlation": 0.10},
}
BLIND_SEED = "LYX-MELD-new-prediction-blind-20261204"
ROW_FIELDS = (*KEYS, "source_utterance_index", "split", "dataset", "speaker", "video_path",
              "video_sha256", "media_start_seconds", "media_end_seconds", "label_mask")
CHUNK_SIZE = 128


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def select_rows(role, overrides=None):
    rows = [{name: row[name] for name in ROW_FIELDS}
            for row in open_job(HISTORICAL, "MELD", "visual", role)]
    if overrides is None:
        return rows
    patches = read_json(overrides)
    keys = {(r["dialogue_id"], r["utterance_id"], r["source_utterance_index"]): r for r in rows}
    replaced = set()
    for patch in patches:
        if set(patch) != {"dialogue_id", "utterance_id", "source_utterance_index", "video_path", "video_sha256"}:
            raise ValueError("A media override must only replace the video path and digest of a keyed row")
        key = tuple(patch[name] for name in ("dialogue_id", "utterance_id", "source_utterance_index"))
        if key in replaced or key not in keys or len(patch["video_sha256"]) != 64:
            raise ValueError("Invalid or duplicate MELD media override")
        keys[key].update(video_path=patch["video_path"], video_sha256=patch["video_sha256"])
        replaced.add(key)
    if not replaced:
        raise ValueError("Empty media override")
    return rows


def evidence_context():
    from extractor_reconstruction_v2.formal.speaker.matcher import Observation, VisualEvidence
    from extractor_reconstruction_v2.full_generation.meld_visual.raw import assets

    class MeasuredEvidence(VisualEvidence):
        def reset_counts(self):
            self.frames_presented = self.frames_detected = self.frames_aligned = 0

        def observations(self, frame, index):
            detected = self.utils.detect_faces(frame, self.detector, self.video, False)
            faces = []
            for landmarks in sorted(detected, key=lambda row: tuple(row[:4])):
                face = self.utils.align_face(frame, landmarks, index, self.video)
                if face is not None:
                    faces.append(Observation(face, landmarks))
            self.frames_presented += 1
            self.frames_detected += bool(len(detected))
            self.frames_aligned += bool(faces)
            return faces

    paths, hashes = assets()
    matcher = MeasuredEvidence(paths["meld_matcher_sface"], paths["meld_matcher_yunet"])
    freeze = read_json(paths["meld_matcher_frozen_config"])
    with np.load(paths["meld_matcher_templates"], allow_pickle=False) as archive:
        templates = {role: archive[role].copy() for role in CLASSES}
    return matcher, templates, freeze["thresholds"], hashes


def run_policies(row, matcher, templates, thresholds, names):
    from extractor_reconstruction_v2.formal.speaker.matcher import evaluate

    matcher.reset_counts()
    n, cuts, tracks, error = matcher.observe_clip(row)
    outcomes = {}
    for name in names:
        if error:
            outcomes[name] = [], error, []
        else:
            outcomes[name] = evaluate(tracks, templates, row["speaker"],
                                      matcher.protocol["track_verification"], {**thresholds, **POLICIES[name]})
    counts = (n, matcher.frames_presented, matcher.frames_detected, matcher.frames_aligned, len(cuts), len(tracks))
    return outcomes, counts


def init_matcher(names):
    global MATCHER
    MATCHER = (*evidence_context()[:3], names)


def crop_worker(row):
    outcomes, counts = run_policies(row, *MATCHER)
    return {name: (np.stack([face.gray for face in faces]) if faces else np.empty((0, 64, 64), dtype=np.uint8),
                   "" if faces else reason, dict(Counter(track["decision"] for track in details)))
            for name, (faces, reason, details) in outcomes.items()}, counts


def save_package(path, **arrays):
    with NamedTemporaryFile(prefix=".", suffix=".npz", dir=path.parent) as temp:
        np.savez(temp, **arrays)
        temp.flush()
        from os import link
        link(temp.name, path)


def key_arrays(rows):
    return {name: np.asarray([row[name] for row in rows]) for name in (*KEYS, "source_utterance_index")}


def match(args):
    if args.split == "test" or args.media_override:
        recipe = check_recipe(args)
        names = (recipe["chosen_matcher"],)
    else:
        names = tuple(POLICIES if args.policies is None else args.policies)
    if not names or not set(names) <= POLICIES.keys() or len(names) != len(set(names)):
        raise ValueError("Unknown or duplicate matcher policies")
    rows = select_rows(args.split, args.media_override)
    output = args.output / "raw" / args.split
    output.mkdir(parents=True, exist_ok=True)
    override_sha = file_hash(args.media_override) if args.media_override else None
    _, _, thresholds, hashes = evidence_context()
    provenance = {"canonical_sha256": CANONICAL_SHA, "matcher_source_sha256": file_hash(__file__),
                  "assets_sha256": hashes, "decoding": {"fps": 8, "width": 512, "height": 288},
                  "matcher_thresholds": {name: {**thresholds, **POLICIES[name]} for name in names},
                  "media_override_sha256": override_sha, "rows_sha256": digest(rows)}
    inventory = []
    reasons = {name: Counter() for name in names}
    rejection = {name: Counter() for name in names}
    total_counts = np.zeros(6, dtype=np.int64)
    for name in names:
        (output / name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork"),
                             initializer=init_matcher, initargs=(names,)) as pool:
        for begin in range(0, len(rows), CHUNK_SIZE):
            part_rows = rows[begin:begin + CHUNK_SIZE]
            chunk_receipt = output / f"{begin:06d}.json"
            paths = {name: output / name / f"{begin:06d}.npz" for name in names}
            if chunk_receipt.is_file():
                chunk = read_json(chunk_receipt)
                if (chunk["provenance_sha256"] != digest(provenance)
                        or chunk["keys_sha256"] != digest([{k: r[k] for k in (*KEYS, "source_utterance_index")}
                                                           for r in part_rows])
                        or any(file_hash(path) != chunk["members"][name]["sha256"] for name, path in paths.items())):
                    raise ValueError("Cached MELD crop chunk is stale")
            else:
                results = list(pool.map(crop_worker, part_rows, chunksize=1))
                counts = np.asarray([item[1] for item in results], dtype=np.int64)
                chunk = {"provenance_sha256": digest(provenance), "begin": begin,
                         "end": begin + len(part_rows),
                         "keys_sha256": digest([{k: r[k] for k in (*KEYS, "source_utterance_index")} for r in part_rows]),
                         "counts": counts.sum(axis=0).tolist(), "checked_clips": int((counts[:, 1] > 0).sum()),
                         "detected_clips": int((counts[:, 2] > 0).sum()), "members": {}}
                for name, path in paths.items():
                    parts = [item[0][name] for item in results]
                    why = [item[1] for item in parts]
                    track_reasons = Counter()
                    for _, _, stats in parts:
                        track_reasons.update(stats)
                    save_package(path, gray=np.concatenate([item[0] for item in parts]),
                                 offsets=np.r_[0, np.cumsum([len(item[0]) for item in parts], dtype=np.int64)],
                                 reasons=np.asarray(why, dtype=str),
                                 input_sha256=np.asarray([r["video_sha256"] or "" for r in part_rows]),
                                 **key_arrays(part_rows))
                    chunk["members"][name] = {"sha256": file_hash(path), "reasons": dict(Counter(why)),
                                               "track_reasons": dict(track_reasons)}
                write_json(chunk_receipt, chunk)
            inventory.append({"file": chunk_receipt.name, "sha256": file_hash(chunk_receipt)})
            total_counts += chunk["counts"]
            for name in names:
                reasons[name].update(chunk["members"][name]["reasons"])
                rejection[name].update(chunk["members"][name]["track_reasons"])
            print(f"MELD {args.split} clips processed {begin + len(part_rows)}/{len(rows)}", flush=True)
    receipts = [read_json(output / entry["file"]) for entry in inventory]
    report = {**provenance, "split": args.split,
              "role_count": len(rows), "chunks": inventory,
              "counts": dict(zip(("decoded_frames", "detection_checked_frames", "detected_frames", "aligned_frames",
                                  "shot_boundaries", "stable_tracks"), map(int, total_counts))),
              "checked_clips": sum(r["checked_clips"] for r in receipts),
              "detected_clips": sum(r["detected_clips"] for r in receipts),
              "policies": {name: {"accepted": reasons[name].get("", 0),
                                  "missing_reasons": {k: v for k, v in reasons[name].items() if k},
                                  "track_decisions": dict(rejection[name])} for name in names}}
    write_json(output / "receipt.json", report)


def blind_roster(args):
    import cv2

    matcher, _, _, _ = evidence_context()
    output = args.output / "blind"
    output.mkdir(parents=True, exist_ok=False)
    used = set()
    for name in ("formal/speaker/reference_roster.json", "speaker/blind_reference_annotations.json"):
        older = read_json(REPO / "extractor_reconstruction_v2" / name)
        used.update((r["split"], r["dialogue_id"]) for r in older.values() if r.get("dataset", "MELD") == "MELD")
    roster = {}
    groups = {}
    for role in ROLES:
        rows = open_job(HISTORICAL, "MELD", "visual", role)
        for speaker in CLASSES:
            for kind in ("short", "regular"):
                def duration(row):
                    return row["utterance_end_seconds"] - row["utterance_start_seconds"]

                eligible = [r for r in rows if r["speaker"] == speaker and r["video_path"]
                            and ((0.50 <= duration(r) < 1.60) if kind == "short"
                                 else (2.00 <= duration(r) <= 4.00))]
                eligible.sort(key=lambda r: digest([BLIND_SEED, role, speaker, kind, *[r[k] for k in KEYS]]))
                row = next(r for r in eligible if (role, r["dialogue_id"]) not in used)
                used.add((role, row["dialogue_id"]))
                frames = matcher.video_frames(row)
                if not len(frames):
                    raise ValueError("Predicted-independent sample could not be decoded")
                anchors = list(dict.fromkeys(round((len(frames) - 1) * q) for q in (.2, .5, .8)))
                sample = {"split": role, "speaker": speaker, "stratum": kind, "anchors": anchors,
                          "decoded_frames": len(frames), "duration": duration(row),
                          "video_sha256": row["video_sha256"], **{k: row[k] for k in (*KEYS, "source_utterance_index")}}
                case = f"{role}_{speaker}_{kind}"
                roster[case] = sample
                groups.setdefault(speaker, []).append((case, [frames[i] for i in anchors]))
    width, height = 256, 144
    for speaker, parts in groups.items():
        sheet = np.zeros((len(parts) * (height + 22), width * 3, 3), np.uint8)
        for r, (case, frames) in enumerate(parts):
            y = r * (height + 22)
            for c, image in enumerate(frames):
                x = c * width
                sheet[y + 22:y + 22 + height, x:x + width] = cv2.resize(image, (width, height))
                cv2.putText(sheet, f"{case} {c + 1}", (x + 3, y + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .39, (255, 255, 255), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(output / f"{speaker}.png"), sheet):
            raise OSError(f"Could not produce blind sheet: {speaker}")
    write_json(output / "roster.json", roster)


def blind_score(args):
    matcher, templates, thresholds, hashes = evidence_context()
    output = args.output / "blind"
    roster = read_json(output / "roster.json")
    annotations = read_json(args.annotations)
    if set(annotations) != set(roster):
        raise ValueError("Manual visual judgments must cover the exact blind roster")
    source = {(r["split"], r["dialogue_id"], r["utterance_id"]): r for s in ROLES for r in select_rows(s)}
    results = {}
    summary = {role: {name: Counter() for name in POLICIES} for role in ROLES}
    for case, reference in roster.items():
        split = reference["split"]
        row = source[(split, reference["dialogue_id"], reference["utterance_id"])]
        if any(row[k] != reference[k] for k in ("video_sha256", "speaker", *KEYS, "source_utterance_index")):
            raise ValueError("Blind media source identity changed")
        marks = annotations[case]
        if len(marks) != len(reference["anchors"]):
            raise ValueError(f"Missing prediction-blind anchor judgment in {case}")
        if any(not (mark in ("absent", "uncertain") if isinstance(mark, str)
                    else isinstance(mark, list) and len(mark) == 2 and all(0 <= q < 1 for q in mark))
               for mark in marks):
            raise ValueError(f"Invalid blind target annotation in {case}")
        outcomes, counts = run_policies(row, matcher, templates, thresholds, tuple(POLICIES))
        result = {"frame_counts": counts, "policies": {}}
        if counts[0] != reference["decoded_frames"]:
            raise ValueError("Blind frame anchor inventory changed")
        for name, (faces, reason, details) in outcomes.items():
            boxes = {face.frame: face.box for face in faces}
            local = summary[split][name]
            hits = []
            for frame, mark in zip(reference["anchors"], marks):
                if mark == "uncertain" or frame not in boxes:
                    continue
                left, top, width, height = boxes[frame]
                correct = isinstance(mark, list) and (left <= matcher.video["width"] * mark[0] <= left + width
                                                       and top <= matcher.video["height"] * mark[1] <= top + height)
                hits.append({"frame": frame, "correct": bool(correct)})
            local.update({
                "reviewed": 1, "any_detector": bool(counts[2]), "accepted": bool(faces),
                "scorable_accepted": bool(hits), "all_anchors_correct_accepted": bool(hits) and all(h["correct"] for h in hits),
                "incorrect_accepted": any(not h["correct"] for h in hits), "unscorable_accepted": bool(faces) and not hits,
                "scored_anchors": len(hits), "correct_anchors": sum(h["correct"] for h in hits),
                "rejected_visible_target": not faces and any(isinstance(mark, list) for mark in marks),
            })
            result["policies"][name] = {"accepted": bool(faces), "decision": reason, "hits": hits, "track_evidence": details}
        results[case] = result
    validation = summary["validation"]
    base = validation["v2"]
    candidates = [name for name, row in validation.items() if name != "v2" and not row["incorrect_accepted"]
                  and row["all_anchors_correct_accepted"] > base["all_anchors_correct_accepted"]
                  and row["unscorable_accepted"] <= base["unscorable_accepted"]
                  and row["scored_anchors"] >= base["scored_anchors"]]
    chosen = max(candidates, key=lambda n: (validation[n]["all_anchors_correct_accepted"],
                                           validation[n]["correct_anchors"], -validation[n]["unscorable_accepted"])) \
        if candidates else "v2"
    receipt = {"chosen_matcher": chosen, "validation_only": True, "test_accessed": False,
               "reviewer": "One assistant visually inspected the prediction-blind frame contact sheets",
               "review_evidence": "Manual visual judgments on still frames, no external human rater or clip-lip-reading test",
               "roster_sha256": file_hash(output / "roster.json"), "annotations_sha256": file_hash(args.annotations),
               "assets_sha256": hashes, "policy_thresholds": {name: {**thresholds, **v} for name, v in POLICIES.items()},
               "selection_rule": "Prefer unchanged V2 unless a candidate adds correctly accepted validation clips, "
                                 "with zero audited wrong matches, no increase in unscorable accepts and no loss of scored anchors",
               "summary": summary, "cases": results}
    write_json(output / "selection.json", receipt)
    print(json.dumps({"chosen": chosen, "summary": summary}, ensure_ascii=False), flush=True)


def check_recipe(args):
    if not args.freeze or not args.freeze_sha256 or file_hash(args.freeze) != args.freeze_sha256:
        raise ValueError("This MELD media job requires an independently supplied freeze permit hash")
    permit = read_json(args.freeze)
    if (permit["status"] != "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
            or permit["canonical_sha256"] != CANONICAL_SHA
            or permit["downstream_selection_count"] != 80
            or permit["test_labels_accessed"] is not False):
        raise ValueError("The frozen Test media gate is incomplete")
    lane = permit["lanes"]["MELD/visual"]
    if (lane["approved"] is not True or lane["code_sha256"] != file_hash(__file__)
            or not args.validation_receipt or file_hash(args.validation_receipt) != lane["validation_receipt_sha256"]):
        raise ValueError("Frozen MELD code or Validation receipt drift")
    receipt = read_json(args.validation_receipt)
    if receipt["split"] != "validation" or receipt["weight_sha256"] != lane["weight_sha256"]:
        raise ValueError("MELD encoder is not bound to the active Validation freeze")
    return receipt


def pool_embeddings(encoder, frames, offsets):
    embeddings = encoder.encode(frames)
    if embeddings.shape != (len(frames), 342) or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError("Shared encoder changed the native finite 342-dimensional readout")
    features = np.zeros((len(offsets) - 1, 342), dtype=np.float32)
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        if stop > start:
            features[i] = embeddings[start:stop].mean(axis=0, dtype=np.float64)
    return features


def encode(args):
    from audio_visual_reconstruction.denseface import Encoder

    if args.split == "test" or args.media_override:
        frozen = check_recipe(args)
        policy, selection_sha = frozen["chosen_matcher"], frozen["selection_sha256"]
        if args.weights_sha256 != frozen["weight_sha256"]:
            raise ValueError("The requested DenseFace weights differ from the frozen recipe")
    else:
        decision = read_json(args.selection)
        if decision["validation_only"] is not True or decision["test_accessed"] is not False:
            raise ValueError("Matcher selection must come from held-out Validation")
        policy, selection_sha = decision["chosen_matcher"], file_hash(args.selection)
    encoder = Encoder.load(args.weights, args.weights_sha256, args.device)
    rows = select_rows(args.split, args.media_override)
    directory = args.output / "raw" / args.split
    receipt_path = directory / "receipt.json"
    receipt = read_json(receipt_path)
    if (receipt["rows_sha256"] != digest(rows) or policy not in receipt["policies"]
            or receipt["matcher_source_sha256"] != file_hash(__file__)):
        raise ValueError("Selected MELD crops do not match the current executable inputs")
    features = []
    reasons = []
    crop_count = 0
    repeated = None
    last = 0
    for member in receipt["chunks"]:
        path = directory / member["file"]
        if file_hash(path) != member["sha256"]:
            raise ValueError("A crop shard receipt hash differs")
        proof = read_json(path)
        begin, end = proof["begin"], proof["end"]
        if begin != last or not begin < end <= len(rows):
            raise ValueError("Invalid crop chunk coverage")
        last = end
        crop_path = directory / policy / path.with_suffix(".npz").name
        if file_hash(crop_path) != proof["members"][policy]["sha256"]:
            raise ValueError("An observed crop shard hash differs")
        with np.load(crop_path, allow_pickle=False) as data:
            gray, offsets, why = (data[key] for key in ("gray", "offsets", "reasons"))
            target = rows[begin:end]
            if (any(not np.array_equal(data[n], wanted) for n, wanted in key_arrays(target).items())
                    or data["input_sha256"].tolist() != [r["video_sha256"] or "" for r in target]
                    or gray.dtype != np.uint8 or gray.shape != (len(gray), 64, 64) or offsets[0] != 0
                    or offsets[-1] != len(gray) or len(why) != len(target)
                    or not np.array_equal(np.diff(offsets) > 0, why == "")):
                raise ValueError("Malformed DenseFace crop package keys, sources or frame availability")
        pooled = pool_embeddings(encoder, gray, offsets)
        if repeated is None and len(gray):
            other = pool_embeddings(encoder, gray, offsets)
            error = float(np.max(np.abs(other - pooled)))
            if error > 1e-6:
                raise ValueError("Inconsistent DenseFace repeated inference")
            repeated = {"start": begin, "stop": end, "max_absolute_error": error}
        features.append(pooled)
        reasons.extend(why.tolist())
        crop_count += len(gray)
    if last != len(rows) or repeated is None:
        raise ValueError("DenseFace inputs were incomplete or contained no valid crops")
    features = np.concatenate(features)
    reasons = np.asarray(reasons, dtype=str)
    valid = reasons == ""
    if (int(valid.sum()) != receipt["policies"][policy]["accepted"] or np.any(features[~valid] != 0)
            or not np.all(np.any(features[valid] != 0, axis=1))):
        raise ValueError("Visual validity mismatched frozen crops")
    out = args.output / f"{args.split}.npz"
    save_package(out, features=features, valid=valid, missing_reason=reasons, **key_arrays(rows),
                 input_sha256=np.asarray([row["video_sha256"] or "" for row in rows]),
                 label_mask=np.asarray([row["label_mask"] for row in rows]))
    payload = {"dataset": "MELD", "modality": "visual", "split": args.split, "rows": len(rows),
               "shape": list(features.shape), "dtype": str(features.dtype), "valid": int(valid.sum()),
               "missing_reasons": dict(Counter(reasons[~valid].tolist())), "chosen_matcher": policy,
               "selection_sha256": selection_sha, "weight_sha256": args.weights_sha256,
               "feature_sha256": file_hash(out), "raw_receipt_sha256": file_hash(receipt_path),
               "canonical_sha256": CANONICAL_SHA, "code_sha256": file_hash(__file__), "frame_count": crop_count,
               "pooling": "mean across accepted aligned face frames in float64, output float32",
               "device": args.device, "repeat": repeated}
    write_json(out.with_suffix(".json"), payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    roster = tasks.add_parser("blind-roster")
    score = tasks.add_parser("blind-score")
    raw = tasks.add_parser("match")
    encoded = tasks.add_parser("encode")
    for stage in (roster, score, raw, encoded):
        stage.add_argument("--output", type=Path, required=True)
    score.add_argument("--annotations", type=Path, required=True)
    for stage in (raw, encoded):
        stage.add_argument("--split", choices=(*ROLES, "test"), required=True)
        stage.add_argument("--media-override", type=Path)
        stage.add_argument("--freeze", type=Path)
        stage.add_argument("--freeze-sha256")
        stage.add_argument("--validation-receipt", type=Path)
    raw.add_argument("--workers", type=int, default=12)
    raw.add_argument("--policies", nargs="+", choices=tuple(POLICIES))
    encoded.add_argument("--weights", type=Path, required=True)
    encoded.add_argument("--weights-sha256", required=True)
    encoded.add_argument("--device", default="cpu")
    encoded.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.task == "match" and not 1 <= args.workers <= 16:
        parser.error("Use between 1 and 16 reserved raw-media workers")
    if args.task == "encode" and args.split != "test" and not args.media_override and args.selection is None:
        parser.error("Train/Validation encoding requires the matcher selection receipt")
    {"blind-roster": blind_roster, "blind-score": blind_score, "match": match, "encode": encode}[args.task](args)


if __name__ == "__main__":
    main()
