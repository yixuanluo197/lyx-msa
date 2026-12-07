"""Verify the frozen MELD Validation visual baseline and formal edit availability."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

BASE = "c800fb7683876a7c3695ac8a6dc3cd8d2fd38a7c"
SPLIT = "canonical_split/canonical_split_manifest.json"
FEATURES = "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
FORMAL = "reports/formal_modality_interference/DATA_SOURCE_MANIFEST.json"
EVIDENCE = "audio_visual_reconstruction/evidence/meld_visual/"
RAW_CROPS = "features_reconstructed_v2/av_rebuild_20261204/meld_visual/raw/validation"
HISTORICAL_CROPS = "features_reconstructed_v2/full_generation/meld_visual/parity_validation"
ALIGNED = "features_reconstructed_v2/hybrid_text_20261204/aligned/MELD/validation.npz"
FROZEN = "features_reconstructed_v2/full_generation/MELD/visual/validation.npz"
ROSTER = "features_reconstructed/train_validation_input_manifest.jsonl"
LANES = "formal_modality_interference/local/"
TMPL_ROLES = {"Chandler", "Joey", "Monica", "Phoebe", "Rachel", "Ross"}
PRIMARY = {
    "text": ("mild",),
    "audio": ("pitch_p1", "pitch_m1", "timbre_mild"),
    "visual": ("occlusion_20", "blur_sigma2"),
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_key(dia, utt, idx):
    return str(dia), str(utt), int(idx)


def keyed_npz(package, index, fields):
    keys = [row_key(*parts) for parts in zip(package["dialogue_id"], package["utterance_id"],
                                           package[index], strict=True)]
    values = dict(zip(keys, zip(*(package[field].tolist() for field in fields), strict=True),
                      strict=True))
    need(len(keys) == len(values), "Repeated NPZ identity")
    return values


def distinct_valid_edits(index, mode, roster):
    need(index["dataset"] == "MELD" and index["role"] == "validation"
         and index["modality"] == mode, "Unexpected modal lane")
    seen = set()
    counts = {condition: Counter() for condition in PRIMARY[mode]}
    for item in index["records"]:
        condition = item["condition"]
        if condition not in counts or not item["valid"]:
            continue
        key = row_key(*item["key"])
        pair = item["clean_sha256"], item["edited_sha256"]
        edit = condition, key, pair[1]
        need(key in roster and pair[0] != pair[1] and edit not in seen,
             "Lane contains repeated or invalid physical edit")
        seen.add(edit)
        counts[condition][key] += 1
    return counts


def availability(modal):
    return {
        "+".join(combo): len(set.intersection(*(modal[mode] for mode in combo)))
        for size in range(1, len(modal) + 1) for combo in combinations(modal, size)
    } | {"union": len(set.union(*modal.values()))}


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        need(path.read_bytes() == content, f"Audit output already exists with different bytes: {path.name}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def review_baseline(repo, asset_root, output, report):
    sources = {}

    def tracked(path):
        raw = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=repo)
        sources[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def signed(path, expected):
        absolute = asset_root / path
        actual = file_sha(absolute)
        need(actual == expected, f"Source SHA-256 differs: {path}")
        sources[path] = actual
        return absolute

    canonical = tracked(SPLIT)["datasets"]["MELD"]["splits"]["validation"]
    feature = tracked(FEATURES)["shards"]["MELD/visual/validation"]
    role_receipt = tracked(EVIDENCE + "VALIDATION_COVERAGE_BY_ROLE.json")
    formal = tracked(FORMAL)
    need(formal["split"] == "validation" and formal["test_data_accessed"] is False
         and formal["base_sources_sha256"][SPLIT] == sources[SPLIT], "Unexpected formal source")
    hashes = formal["private_artifact_sha256"]
    visual_index = json.loads(signed(LANES + "MELD_visual.json", hashes["MELD_visual.json"]).read_bytes())
    visual_evidence = visual_index["evidence"]
    roster_path = signed(ROSTER, visual_evidence["signed_train_validation_roster_sha256"])
    roster, frozen_lookup = {}, {}
    with roster_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"] != "MELD" or row["split"] != "validation":
                continue
            key = row_key(row["dialogue_id"], row["utterance_id"], row["source_utterance_index"])
            need(key not in roster, "Repeated signed roster identity")
            roster[key] = row
            canonical_key = row_key(row["dialogue_id"], row["utterance_id"], row["utterance_index"])
            frozen_lookup[key] = canonical_key
    need(set(str(row) for row in canonical["dialogue_ids"]) == {key[0] for key in roster}
         and len(roster) == canonical["utterance_count"],
         "Signed roster does not match Canonical Validation")

    need(feature["sha256"] == role_receipt["historical_visual_sha256"]
         == visual_evidence["rebuilt_validation_visual_sha256"], "Frozen visual references disagree")
    with np.load(signed(FROZEN, feature["sha256"]), allow_pickle=False) as package:
        incumbent = keyed_npz(package, "utterance_index", ("valid", "missing_reason", "input_sha256"))
        need(package["features"].shape == (len(roster), 342) and package["features"].dtype == np.float32,
             "Unexpected frozen visual layout")
    with np.load(signed(ALIGNED, role_receipt["official_aligned_sha256"]), allow_pickle=False) as package:
        official = keyed_npz(package, "source_utterance_index", ("visual_valid",))
    need(set(roster) == set(official) and set(frozen_lookup.values()) == set(incumbent),
         "Frozen visual identities differ from signed roster")

    historical_receipt_sha = feature["execution"]["raw_matcher_receipt_sha256"]
    need(historical_receipt_sha == visual_evidence["raw_archive_receipt_sha256"],
         "Original crop references disagree")
    crop = json.loads(signed(HISTORICAL_CROPS + "/raw.json", historical_receipt_sha).read_bytes())
    need(crop["split"] == "validation" and crop["shard_input_count"] == len(roster),
         "Original crop archive differs from Canonical Validation")
    for member in crop["members"]:
        signed(HISTORICAL_CROPS + "/" + member["file"], member["sha256"])

    public_raw = tracked(EVIDENCE + "VALIDATION_RAW_RECEIPT.json")
    need(sources[EVIDENCE + "VALIDATION_RAW_RECEIPT.json"] == role_receipt["raw_receipt_sha256"]
         and public_raw["split"] == "validation", "Rechecked crop references disagree")
    signed(RAW_CROPS + "/receipt.json", role_receipt["raw_receipt_sha256"])
    raw, sync_010 = {}, {}
    for chunk in public_raw["chunks"]:
        path = signed(RAW_CROPS + "/" + chunk["file"], chunk["sha256"])
        members = json.loads(path.read_bytes())["members"]
        for policy, target in (("v2", raw), ("finite_sync_010", sync_010)):
            npz = f"{RAW_CROPS}/{policy}/{path.stem}.npz"
            with np.load(signed(npz, members[policy]["sha256"]), allow_pickle=False) as package:
                indexed = keyed_npz(package, "source_utterance_index", ("reasons",))
                need(not (target.keys() & indexed.keys()), "Crop chunk identities overlap")
                target.update(indexed)
    need(set(raw) == set(sync_010) == set(roster), "Crop recheck lost utterances")

    plan = json.loads(signed(LANES + "MELD_plan.json", hashes["MELD_plan.json"]).read_bytes())
    need(plan["dataset"] == "MELD" and plan["role"] == "validation", "Unexpected joint plan")
    edits = {}
    for mode in PRIMARY:
        name = f"MELD_{mode}"
        index = json.loads(signed(LANES + name + ".json", hashes[name + ".json"]).read_bytes())
        signed(LANES + name + ".npy", hashes[name + ".npy"])
        need(plan["source_index_sha256"][mode] == hashes[name + ".json"]
             and plan["source_feature_sha256"][mode] == hashes[name + ".npy"], "Lane signatures disagree")
        edits.update(distinct_valid_edits(index, mode, roster))

    rows = []
    for key, source in roster.items():
        raw_ok, reason, video_sha = incumbent[frozen_lookup[key]]
        nonzero = bool(official[key][0])
        need(raw_ok == (reason == "") and reason == raw[key][0]
             and video_sha == (source["video_sha256"] or ""), "Original visual availability differs from recheck")
        common = bool(raw_ok and nonzero)
        if common:
            need(source["label"] is not None and source["video_path"], "Unexpected signed supervision or media")
        conditions = {kind: observed[key] for kind, observed in edits.items()}
        need(common == bool(conditions["occlusion_20"]) == bool(conditions["blur_sigma2"]),
             "Frozen downstream visual mask differs from historical formal visual edit coverage")
        rows.append({
            "dialogue_id": source["dialogue_id"], "utterance_id": source["utterance_id"],
            "source_utterance_index": key[2], "speaker": source["speaker"],
            "raw_visual_valid": raw_ok, "downstream_visual_valid": common,
            "official_visual_nonzero": nonzero, "raw_missing_reason": reason,
            "template_covered": source["speaker"] in TMPL_ROLES,
            "raw_video_present": bool(source["video_path"] and source["video_sha256"]),
            "text_valid": bool(conditions["mild"]),
            "audio_valid": any(conditions[kind] for kind in PRIMARY["audio"]),
            "visual_occlusion_20_valid": bool(conditions["occlusion_20"]),
            "visual_blur_sigma2_valid": bool(conditions["blur_sigma2"]),
            "historical_sync_010_technical_valid": sync_010[key][0] == "",
            "primary_condition_valid_versions": conditions,
        })

    anchors = set(edits["mild"]) & set(edits["pitch_p1"]) & set(edits["occlusion_20"])
    need(anchors == {row_key(*values) for values in plan["common_keys"]},
         "Actual historical joint anchor cohort differs from the signed plan")
    reasons = Counter(row["raw_missing_reason"] or "VALID" for row in rows)
    need(reasons == Counter({**public_raw["policies"]["v2"]["missing_reasons"],
                             "VALID": public_raw["policies"]["v2"]["accepted"]}),
         "Recomputed primary reasons differ from the signed raw receipt")
    modalities = {mode: set.union(*(set(edits[kind]) for kind in conditions))
                  for mode, conditions in PRIMARY.items()}
    counts = availability(modalities)
    stats = {
        "canonical_validation_utterances": len(rows),
        "canonical_validation_dialogues": len(canonical["dialogue_ids"]),
        "raw_video_present": sum(row["raw_video_present"] for row in rows),
        "raw_visual_valid": reasons["VALID"],
        "official_visual_nonzero": sum(row["official_visual_nonzero"] for row in rows),
        "downstream_visual_valid": counts["visual"],
        "accepted_raw_lost_to_official_mask": reasons["VALID"] - counts["visual"],
        "technical_primary_condition_counts": {kind: len(values) for kind, values in edits.items()},
        "modality_availability": counts,
        "primary_all_conditions_intersection": len(set.intersection(*(set(keys) for keys in edits.values()))),
        "primary_joint_anchor_intersection": len(anchors),
        "historical_sync_010_technical_valid": sum(row["historical_sync_010_technical_valid"] for row in rows),
        "historical_raw_matcher_counts": public_raw["counts"],
        "historical_raw_matcher_track_decisions": public_raw["policies"]["v2"]["track_decisions"],
        "historical_video_detection_count": public_raw["detected_clips"],
        "raw_visual_reasons": dict(reasons),
    }
    rendered = rejection_csv(rows, stats)
    payload = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode() for row in rows)
    receipt = {
        "dataset": "MELD", "split": "validation", "primary_model": "CMERC",
        "base_commit": BASE, "test_accessed": False,
        "human_review_status": "PENDING_HUMAN_REVIEW", "statistics": stats,
        "source_sha256": sources, "rows_sha256": hashlib.sha256(payload).hexdigest(),
        "rejection_summary_sha256": hashlib.sha256(rendered).hexdigest(),
    }
    write(output / "rows.jsonl", payload)
    write(output / "receipt.json", json_bytes(receipt))
    write(report, rendered)
    return stats


def rejection_csv(rows, stats):
    output = io.StringIO(newline="")
    csv_out = csv.writer(output, lineterminator="\n")
    csv_out.writerow(("grain", "speaker", "status", "count", "denominator", "official_nonzero",
                      "downstream_visual_valid", "interpretation"))
    groups = defaultdict(list)
    speakers = Counter(row["speaker"] for row in rows)
    for row in rows:
        reason = row["raw_missing_reason"] or "VALID"
        groups["all", reason].append(row)
        groups[row["speaker"], reason].append(row)
    for (speaker, status), items in sorted(groups.items()):
        total = len(rows) if speaker == "all" else speakers[speaker]
        csv_out.writerow(("utterance", speaker, status, len(items), total,
                          sum(row["official_visual_nonzero"] for row in items),
                          sum(row["downstream_visual_valid"] for row in items),
                          "Signed raw matcher and historical common mask by utterance"))
    csv_out.writerow(("utterance", "all", "RAW_ACCEPTED_BUT_OFFICIAL_VISUAL_ZERO",
                      stats["accepted_raw_lost_to_official_mask"], stats["raw_visual_valid"], 0, 0,
                      "Downstream common visual mask is reconstructed AND official nonzero"))
    csv_out.writerow(("clip", "all", "YUNET_ANY_DETECTION", stats["historical_video_detection_count"],
                      stats["raw_video_present"], "", "", "At least one detection among original video clips"))
    for reason, count in sorted(stats["historical_raw_matcher_track_decisions"].items()):
        csv_out.writerow(("track", "all", reason, count,
                          sum(stats["historical_raw_matcher_track_decisions"].values()), "", "",
                          "Candidate tracks evaluated with an identity template. Multiple tracks can share one utterance."))
    for name, count in stats["historical_raw_matcher_counts"].items():
        csv_out.writerow(("frontend_counter", "all", name, count, "", "", "",
                          "Historical raw matcher counter"))
    csv_out.writerow(("limitation", "all", "CASE_LEVEL_TRACK_AND_SCORE_CAUSE_UNLOGGED",
                      "", "", "", "", "Signed crops retain utterance disposition. Track details are archived as chunk totals."))
    return output.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review_baseline(args.repo, args.asset_root, args.output, args.report),
                     ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
