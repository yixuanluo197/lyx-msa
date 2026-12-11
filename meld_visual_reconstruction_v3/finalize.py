"""Authenticate a complete V3 run, link anonymous candidates, and export privately.

Worker caches and frozen inference code are read-only. This module performs no
model inference, feature extraction, training, or Test-data loading.
"""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import tempfile
import platform

import numpy as np

from .assets import COUNTS, SPLITS, file_sha, load_assets, require, row_key
from .selection import anonymous_rescue, cosine


METHODS = ("talknet", "light_asd", "combined")
CORE = ("frontend", "selection", "talknet", "light_asd", "run")
PENDING = "PENDING_HUMAN_REVIEW"
DEFAULT_PRIVATE = Path("/data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/meld_visual_reconstruction_v3/final")


def _bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def _case_path(private, row):
    return Path(private) / "cases" / row["split"] / ("_".join(map(str, row_key(row))) + ".npz")


def core_signatures(repo):
    return {name + ".py": file_sha(Path(repo) / "meld_visual_reconstruction_v3" / (name + ".py"))
            for name in CORE}


def collect_records(assets, private, protocol_sha, code_sha, upstream, *, expected_total=11098):
    """Fail closed until all four full shards and every Canonical cache validate."""
    from .run import signature

    private = Path(private)
    require(set(assets["rows"]) == set(SPLITS), "Expected complete Train/Validation rosters")
    require(sum(map(len, assets["rows"].values())) == expected_total, "Canonical total changed")
    receipts, receipt_sha = [], {}
    for shard in range(4):
        path = private / f"full_receipt_shard{shard}.json"
        require(path.is_file(), f"Full run incomplete: missing {path.name}")
        receipt = json.loads(path.read_bytes())
        require(receipt["phase"] == "full" and receipt["limit"] is None
                and receipt["shard_index"] == shard and receipt["num_shards"] == 4,
                "Expected four unlimited full-run shard receipts")
        require(receipt["protocol_sha256"] == protocol_sha and receipt["code_sha256"] == code_sha,
                "Full shard protocol or frozen inference code SHA-256 changed")
        require(type(receipt["completed"]) is int and receipt["completed"] >= 0,
                "Invalid completed shard count")
        receipts.append(receipt)
        receipt_sha[path.name] = file_sha(path)
    require(sum(r["completed"] for r in receipts) == expected_total, "Full shards did not complete every Canonical row")
    records, membership, digest = {}, Counter(), sha256()
    for split in SPLITS:
        rows = assets["rows"][split]
        require([row_key(r) for r in rows] == sorted({row_key(r) for r in rows}),
                "Canonical rows must be unique and ordered")
        records[split] = []
        for i, row in enumerate(rows):
            require(row["split"] == split, "Canonical row split differs")
            path = _case_path(private, row)
            require(path.is_file() and path.with_suffix(".json").is_file(),
                    "Missing Canonical worker output; missing samples cannot be rejected")
            raw = path.with_suffix(".json").read_bytes()
            case = json.loads(raw)
            require(case["split"] == split and row_key(case) == row_key(row)
                    and case["speaker"] == row["speaker"]
                    and case["video_sha256"] == row["video_sha256"], "Worker Canonical identity/media differs")
            require(type(case["original_valid"]) is bool
                    and case["original_valid"] == bool(assets["baseline"][split]["v0_valid"][i]),
                    "Worker original-valid flag differs from frozen V0")
            require(case["input_sha256"] == signature(row, protocol_sha, code_sha, upstream),
                    "Worker row input/code/protocol signature differs")
            archive_sha = file_sha(path)
            require(archive_sha == case["feature_archive_sha256"], "Worker feature NPZ SHA-256 mismatch")
            for method in METHODS:
                item = case.get("methods", {}).get(method, {})
                require(type(item.get("accepted")) is bool and bool(item.get("reason")),
                        "Missing method outcome cannot become a rejection")
            shard = int(sha256(f"{split}/{row_key(row)}".encode()).hexdigest(), 16) % 4
            membership[shard] += 1
            digest.update(_bytes({"json_sha256": sha256(raw).hexdigest(), "npz_sha256": archive_sha}))
            records[split].append(case)
    require(all(membership[i] == receipts[i]["completed"] for i in range(4)),
            "Completed counts differ from actual deterministic shard membership")
    return records, {"full_run_receipts": receipts, "full_run_receipt_sha256": receipt_sha,
                     "canonical_cases": expected_total, "ordered_worker_artifact_digest": digest.hexdigest(),
                     "every_canonical_case_verified": True}


def _identity(value):
    value = np.asarray(value, dtype=np.float64)
    require(value.ndim == 1 and value.size > 0 and np.isfinite(value).all()
            and np.linalg.norm(value) > 0, "Invalid anonymous track identity")
    return value


def normalize_diagnostics(records):
    """Correct a misleading last-shot reason without changing any decisions."""
    result, corrected, failure_reasons = deepcopy(records), Counter(), Counter()
    for split in SPLITS:
        for case in result[split]:
            item = case["methods"]["combined"]
            if not item["accepted"] and item["reason"] == "ASD_ACTIVE_TRACK":
                item["worker_reported_reason"] = item["reason"]
                item["reason"] = "INCOMPLETE_MODEL_CONSENSUS"
                corrected[split] += 1
                for decision in item.get("decisions", []):
                    reason = decision.get("reason", "")
                    if reason and reason != "ASD_ACTIVE_TRACK":
                        failure_reasons[reason] += 1
    return result, {"corrected_counts": dict(corrected),
                    "preserved_decision_failure_reasons": dict(failure_reasons),
                    "rule": "Rejected combined cases whose final worker reason was ASD_ACTIVE_TRACK are labeled INCOMPLETE_MODEL_CONSENSUS; worker_reported_reason and all per-shot/model decisions are preserved",
                    "numerical_acceptance_or_selection_changed": False}


def annotate_shots(records):
    """List every observed shot, including those with no aligned track.

    Reuse worker tracking and ASD decision metadata only. Frontend-wide detector
    or pretracking alignment failures cannot be allocated to individual shots
    when the worker did not record their frame locations. An empty observation
    does not establish target invisibility or audiovisual synchronization failure.
    """
    result = deepcopy(records)
    for split in SPLITS:
        for case in result[split]:
            annotations = {}
            frontends = case.get("frontends", {})
            combined_frontend = "improved" if "improved" in frontends else "standard"
            for name, stats in frontends.items():
                total, cuts = stats["decoded_frames_25fps"], stats["cut_frames"]
                require(type(total) is int and total > 0
                        and all(type(cut) is int and 0 < cut < total for cut in cuts)
                        and cuts == sorted(set(cuts)) and stats["shots"] == len(cuts) + 1,
                        "Invalid observed frontend shot boundaries")
                diagnostics = stats.get("track_diagnostics", [])
                require(all(type(item["shot"]) is int and 0 <= item["shot"] <= len(cuts)
                            for item in diagnostics), "Track diagnostics reference an unknown shot")
                shots = []
                for shot, (start, stop) in enumerate(zip([0, *cuts], [*cuts, total], strict=True)):
                    block = [item for item in diagnostics if item["shot"] == shot]
                    require(all(start <= item["start"] < item["stop"] <= stop for item in block),
                            "Raw track crosses its recorded shot boundary")
                    counts = Counter(item["reason"] for item in block)
                    usable = [item for item in block if "usable_track" in item]
                    decisions = {}
                    for method in METHODS:
                        applies = name == (combined_frontend if method == "combined" else "standard")
                        if not applies:
                            status = ("UNRECORDED_STANDARD_COMBINED_DECISIONS"
                                      if name == "standard" and method == "combined"
                                      else "NOT_APPLIED_TO_THIS_FRONTEND")
                            rows = []
                        else:
                            rows = [deepcopy(row) for row in case.get("methods", {}).get(method, {}).get("decisions", [])
                                    if row.get("shot") == shot]
                            status = "RECORDED" if rows else (
                                "NO_ALIGNED_TRACK_OBSERVED" if not usable else "UNRECORDED_ASD_DECISIONS")
                        decisions[method] = {"status": status, "decisions": rows}
                    shots.append({"shot": shot, "start": start, "stop": stop,
                                  "raw_tracks": len(block),
                                  "short_tracks": counts["SHORT_OR_FRAGMENTED_TRACK"],
                                  "alignment_failed_tracks": counts["CROP_OR_IDENTITY_ALIGNMENT_FAILED"],
                                  "identity_conflict_tracks": counts["IDENTITY_CONFLICT"],
                                  "usable_tracks": len(usable),
                                  "raw_track_indices": [item["raw_track"] for item in block],
                                  "usable_track_indices": [item["usable_track"] for item in usable],
                                  "track_reason_counts": dict(counts),
                                  "reason": "USABLE_TRACK_OBSERVED" if usable else "NO_ALIGNED_TRACK_OBSERVED",
                                  "asd_selection_diagnostics": decisions})
                annotations[name] = {"shots": shots,
                                     "usable_count_includes_identity_conflict_candidates": True,
                                     "detector_or_pretracking_alignment_failures_per_shot": "not_recorded",
                                     "asd_decision_scope": "Recorded worker ASD decisions before legacy retention or anonymous links; missing standard combined decisions are not reconstructed",
                                     "interpretation": "Observed technical diagnostics only; no claim of true target invisibility or sync failure"}
            case["per_frontend_shot_diagnostics"] = annotations
    return result


def apply_anonymous_links(records, protocol):
    """Fix one high-confidence donor per utterance before one rescue pass.

    A donor is the normalized mean of qualifying, mutually compatible selected
    track identities. It remains Dialogue-local and never becomes a named/global
    speaker template. Thus the frozen rescue's two anchors are two utterances.
    """
    require(set(records) == set(SPLITS), "Anonymous links permit only Train/Validation")
    result = deepcopy(records)
    rules = protocol["anonymous_dialogue_link"]
    donors, incompatible = [], Counter()
    for split in SPLITS:
        for case in result[split]:
            tracks, identities = case.get("tracks", []), []
            selected = case.get("selected", {}).get("combined", [])
            require(len(selected) == len(set(selected)), "Duplicate selected track")
            for index in selected:
                require(type(index) is int and 0 <= index < len(tracks), "Invalid selected combined track")
                track = tracks[index]
                scores = track.get("scores", {})
                if track.get("identity_conflict") or not all(name in scores for name in METHODS[:2]):
                    continue
                if all(np.isfinite(scores[name]["mean"])
                       and scores[name]["mean"] >= rules["donor_minimum_mean_logit"]
                       and rules["donor_minimum_active_fraction"] <= scores[name]["active_fraction"] <= 1.
                       for name in METHODS[:2]):
                    identities.append(_identity(track["identity"]))
            if not identities:
                continue
            if any(cosine(a, b) < .5 for i, a in enumerate(identities) for b in identities[i + 1:]):
                incompatible[split] += 1
                continue
            identity = _identity(np.mean(identities, axis=0))
            identity /= np.linalg.norm(identity)
            donors.append({name: case[name] for name in ("split", "dialogue_id", "utterance_id", "speaker")}
                          | {"identity": identity.tolist()})
    # The complete donor list is frozen before any acceptance changes.
    rescued, failures = Counter(), Counter()
    for split in SPLITS:
        for case in result[split]:
            if case["methods"]["combined"]["accepted"]:
                continue
            chosen, reason = anonymous_rescue(case, donors, rules)
            if chosen is None:
                failures[f"{split}/{reason}"] += 1
                continue
            prior = deepcopy(case["methods"]["combined"])
            case["methods"]["combined"].update(accepted=True, reason=reason, route="anonymous_dialogue")
            case.setdefault("selected", {})["combined"] = [chosen]
            case["anonymous_link"] = {"previous_outcome": prior, "chosen_track": chosen,
                                      "fixed_donor_utterances": sum(d["split"] == split
                                          and d["dialogue_id"] == case["dialogue_id"]
                                          and d["speaker"] == case["speaker"]
                                          and d["utterance_id"] != case["utterance_id"] for d in donors)}
            rescued[split] += 1
    return result, {"policy": "One pass; donors frozen before rescue; no recursive bootstrap or named/global templates",
                    "donor_aggregation": "At most one donor per utterance: normalized mean of selected tracks passing both models' fixed donor thresholds, provided every pair has cosine >=0.5; incompatible utterances supply no donor",
                    "donor_counts": dict(Counter(d["split"] for d in donors)),
                    "incompatible_donor_utterances": dict(incompatible), "rescued": dict(rescued),
                    "unrescued_reasons": dict(failures), "fixed_donor_set_sha256": sha256(_bytes(donors)).hexdigest(),
                    "rules": deepcopy(rules)}


def _same_arrays(path, arrays):
    with np.load(path, allow_pickle=False) as current:
        require(set(current.files) == set(arrays), "Existing candidate NPZ field set differs; refusing overwrite")
        for name, wanted in arrays.items():
            got = current[name]
            require(got.dtype == wanted.dtype and got.shape == wanted.shape
                    and got.tobytes() == wanted.tobytes(),
                    f"Existing candidate NPZ {name} differs; refusing overwrite")


def _save_arrays(path, arrays):
    path = Path(path)
    if path.exists():
        _same_arrays(path, arrays)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temp = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        try:
            os.link(temp, path)  # Atomic create, never replace an existing artifact.
        except FileExistsError:
            _same_arrays(path, arrays)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _feature_diagnostics(features, valid, original):
    def quantiles(values):
        names = ("min", "p01", "p50", "p99", "max")
        values = np.quantile(values, (0., .01, .5, .99, 1.)).tolist() if len(values) else [None] * 5
        return dict(zip(names, values, strict=True))

    groups = {}
    for name, mask in (("accepted", valid), ("newly_accepted", valid & ~original),
                       ("retained_original", valid & original)):
        vectors = features[mask].astype(np.float64)
        groups[name] = {"n_vectors": len(vectors), "l2_norm": quantiles(np.linalg.norm(vectors, axis=1)),
                        "vector_mean": quantiles(vectors.mean(axis=1)),
                        "vector_std": quantiles(vectors.std(axis=1))}
    return {"nonfinite_values": int(np.count_nonzero(~np.isfinite(features))),
            "all_invalid_rows_zero": bool(np.all(features[~valid] == 0)),
            "newly_accepted": int(np.count_nonzero(valid & ~original)),
            "retained_original": int(np.count_nonzero(valid & original)),
            "lost_original": int(np.count_nonzero(original & ~valid)),
            "within_vector_std_ddof": 0, "groups": groups,
            "interpretation": "Feature distribution diagnostics only; alignment geometry can change distributions and these statistics do not estimate target-face matching accuracy"}


def export_features(assets, records, private):
    """Export six complete, unapproved candidate archives without changing caches."""
    require(set(records) == set(SPLITS), "Candidate exports require Train/Validation only")
    pending = []
    for split in SPLITS:
        rows, cases = assets["rows"][split], records[split]
        n = len(rows)
        require(len(cases) == n, "Missing records cannot become zero-filled candidate rows")
        old = np.asarray(assets["baseline"][split]["v0_valid"])
        official = np.asarray(assets["baseline"][split]["official_valid"])
        require(old.dtype == official.dtype == np.bool_ and old.shape == official.shape == (n,),
                "Candidate baseline masks are malformed")
        old_features = np.asarray(assets["features"][split])
        require(old_features.dtype == np.float32 and old_features.shape == (n, 342)
                and np.isfinite(old_features).all(), "Frozen original features are malformed")
        matrices = {method: np.zeros((n, 342), np.float32) for method in METHODS}
        masks, reasons, sources = ({method: [] for method in METHODS} for _ in range(3))
        for i, (row, case) in enumerate(zip(rows, cases, strict=True)):
            require(case["split"] == split and row_key(case) == row_key(row), "Candidate Canonical order changed")
            path = _case_path(private, row)
            require(file_sha(path) == case["feature_archive_sha256"], "Worker cache changed before candidate export")
            with np.load(path, allow_pickle=False) as cache:
                require(set(METHODS) <= set(cache.files), "Incomplete worker feature archive cannot become rejected rows")
                for method in METHODS:
                    value = cache[method]
                    require(value.shape == (342,) and value.dtype == np.float32 and np.isfinite(value).all(),
                            "Worker method feature layout or finiteness differs")
                for method in METHODS:
                    outcome = case.get("methods", {}).get(method, {})
                    require(type(outcome.get("accepted")) is bool, "Missing acceptance cannot be interpreted as invalid")
                    accepted = outcome["accepted"]
                    require(method != "combined" or not old[i] or accepted,
                            "Combined must retain every original-valid row")
                    reason, source = "", "invalid_zero_with_mask_false"
                    if accepted and method == "combined" and old[i]:
                        vector, source = old_features[i], "original_frozen_v0_bitexact"
                    elif accepted and method == "combined" and outcome.get("route") == "anonymous_dialogue":
                        ids = case.get("selected", {}).get("combined", [])
                        require(len(ids) == 1 and type(ids[0]) is int, "Anonymous candidate requires one chosen track")
                        require("track_features" in cache.files, "Anonymous candidate lost cached track features")
                        tracks = cache["track_features"]
                        require(tracks.ndim == 2 and tracks.shape == (len(case["tracks"]), 342)
                                and 0 <= ids[0] < len(tracks), "Cached anonymous track layout differs")
                        vector, source = tracks[ids[0]], "cached_anonymous_track"
                    elif accepted:
                        require(method in cache.files, "Accepted candidate lost cached method features")
                        vector, source = cache[method], "cached_method_pool"
                    else:
                        reason = str(outcome.get("reason") or "")
                        require(bool(reason), "Invalid candidate requires an explicit missing reason")
                    if accepted:
                        require(vector.shape == (342,) and vector.dtype == np.float32
                                and np.isfinite(vector).all(), "Accepted candidate has malformed features")
                        require(source == "original_frozen_v0_bitexact" or np.any(vector != 0),
                                "Newly accepted candidate cannot have zero features")
                        matrices[method][i] = vector
                    masks[method].append(accepted)
                    reasons[method].append(reason)
                    sources[method].append(source)
        shared = {name: np.array([r[name] for r in rows], dtype=np.int64)
                  for name in ("dialogue_id", "utterance_id", "source_utterance_index", "utterance_index")}
        media = np.asarray([r["video_sha256"] or "" for r in rows], dtype="U64")
        for method in METHODS:
            valid = np.asarray(masks[method], dtype=bool)
            arrays = {**shared, "features": matrices[method], "valid": valid,
                      "missing_reason": np.asarray(reasons[method], dtype=str),
                      "source_media_sha256": media, "input_sha256": media,
                      "case_input_sha256": np.asarray([c["input_sha256"] for c in cases], dtype="U64"),
                      "original_valid": old, "official_valid": official,
                      "original_common_valid": valid & official,
                      "frozen_original_common_valid": old & official,
                      "human_approved": np.zeros(n, dtype=bool), "candidate": np.ones(n, dtype=bool),
                      "status": np.full(n, "candidate"), "human_review_status": np.full(n, PENDING),
                      "feature_source": np.asarray(sources[method], dtype=str),
                      "dataset": np.full(n, "MELD"), "split": np.full(n, split), "method": np.full(n, method)}
            if method == "combined":
                require(matrices[method][old].tobytes() == old_features[old].tobytes(),
                        "Retained original features changed bits")
            pending.append((Path(private) / "features" / method / (split + ".npz"), arrays))
    inventory = {}
    for path, arrays in pending:
        _save_arrays(path, arrays)
        _same_arrays(path, arrays)
        inventory[str(path.relative_to(private))] = {
            "sha256": file_sha(path), "shape": list(arrays["features"].shape), "dtype": "float32",
            "technical_valid": int(arrays["valid"].sum()), "human_approved": 0,
            "original_common_valid": int(arrays["original_common_valid"].sum()),
            "feature_source_counts": dict(Counter(arrays["feature_source"].tolist())),
            "feature_diagnostics": _feature_diagnostics(arrays["features"], arrays["valid"], arrays["original_valid"]),
            "human_review_status": PENDING, "publicly_uploaded": False}
    return inventory


def _write_immutable(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, "Existing postprocessing artifact differs; refusing overwrite")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def _upstream_provenance(receipts, private):
    talk, light = receipts["talknet"], receipts["light_asd"]
    # Only provenance: no weights, private observations, template arrays or pixels.
    output = {
        "talknet": {"repository": talk["official_repository"], "commit": talk["commit"],
                    "checkpoint_name": talk["checkpoint_name"], "checkpoint_sha256": talk["checkpoint_sha256"],
                    "checkpoint_bytes": talk["checkpoint_bytes"], "download_url": talk["checkpoint_download_url"],
                    "source_sha256": talk["source_file_sha256"], "license": talk["license"],
                    "runtime": talk["runtime"], "input_protocol": talk["input_protocol"],
                    "training_overlap_risk": talk["training_overlap_risk"]},
        "light_asd": {"repository": light["upstream"]["repository"], "commit": light["upstream"]["commit"],
                      "checkpoint_name": light["weights"]["selected"], "checkpoint_sha256": light["weights"]["sha256"],
                      "checkpoint_bytes": light["weights"]["bytes"], "download_url": light["weights"]["download_url"],
                      "source_sha256": light["upstream"]["source_sha256"], "license": light["license"],
                      "runtime": light["environment"], "input_protocol": light["input_contract"],
                      "training_overlap_risk": light["training_overlap_risk"]},
    }
    for name, directory in (("talknet", "talknet"), ("light_asd", "light-asd")):
        output[name] = deepcopy(output[name])
        # Earlier model-acquisition scope flags must not become a blanket access
        # claim for this project, whose two JSON parsing events are disclosed.
        for field in list(output[name]["training_overlap_risk"]):
            if "test" in field.casefold():
                del output[name]["training_overlap_risk"][field]
        output[name]["private_receipt_sha256"] = file_sha(Path(private) / "upstream" / directory / "upstream_receipt.json")
    return output


def _execution_metadata(private, protocol_sha, code_sha):
    private = Path(private)
    snapshot = private / "code_snapshot"
    inventory = {p.name: file_sha(p) for p in sorted(snapshot.iterdir())
                 if p.is_file() and p.suffix in (".py", ".json")}
    require(all(inventory.get(name) == digest for name, digest in code_sha.items())
            and inventory.get("PROTOCOL.json") == protocol_sha,
            "Frozen full-run code snapshot differs from current core/protocol signatures")
    launch = private / "RUNNING_SHARDS.json"
    record = json.loads(launch.read_bytes())
    require(len(record["jobs"]) == 4 and {job["shard"] for job in record["jobs"]} == set(range(4)),
            "Launch record does not cover the four full shards")
    packages = {}
    for name in ("numpy", "torch", "opencv-python", "scipy", "python-speech-features", "imageio-ffmpeg"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"code_snapshot_sha256": inventory,
            "full_launch_record": {"sha256": file_sha(launch), "record": record},
            "finalization_runtime": {"python": platform.python_version(), "packages": packages}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--output", type=Path, default=Path("reports/meld_visual_reconstruction_v3"))
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    from .run import load_protocol, upstream_receipts
    from .analysis import summaries
    from .report import _incident, publish
    from .review import prepare_review
    from .history import annotate_history

    protocol, code_sha = load_protocol(repo), core_signatures(repo)
    require(json.loads((args.private / "LOCKED_PROTOCOL.json").read_bytes()) == protocol,
            "Locked full-run protocol differs")
    protocol_sha = file_sha(repo / "meld_visual_reconstruction_v3/PROTOCOL.json")
    upstream = upstream_receipts(args.private)
    assets = load_assets(args.source_root, repo)
    require({s: len(assets["rows"][s]) for s in SPLITS} == COUNTS, "Canonical split counts changed")
    records, proof = collect_records(assets, args.private, protocol_sha, code_sha, upstream)
    execution = _execution_metadata(args.private, protocol_sha, code_sha)
    records, correction = normalize_diagnostics(records)
    records, links = apply_anonymous_links(records, protocol)
    records, history = annotate_history(assets, records, args.source_root, repo)
    records = annotate_shots(records)
    features = export_features(assets, records, args.private)
    rows_path = args.private / "postprocess/rows.jsonl"
    _write_immutable(rows_path, b"".join(_bytes(c) for s in SPLITS for c in records[s]))
    methods, coverage, recovery, quality = summaries(assets, records, protocol)
    quality["technical_diagnostics"] = {**quality["technical_diagnostics"], "historical_matcher_diagnostics": history}
    quality.update(prepare_review(assets, records, protocol, args.private))
    require(quality["annotations_received"] == quality["reviewers_completed"] == 0,
            "Finalization may not fabricate or silently incorporate human labels")
    manifest = {"schema": "meld_visual_v3_final_candidate_export_v1", "dataset": "MELD",
                "candidate_splits": list(SPLITS), "human_review_status": PENDING,
                "asset_source_sha256": assets["manifest"]["source_sha256"],
                "asset_coverage": assets["manifest"]["coverage"],
                "asset_media_availability": assets["manifest"]["media_availability"],
                "upstream_models": _upstream_provenance(upstream, args.private),
                "protocol_sha256": protocol_sha, "protocol": protocol, "core_code_sha256": code_sha,
                **proof, **execution, "diagnostic_reason_normalization": correction,
                "anonymous_dialogue_link": links, "historical_matcher_diagnostics": history,
                "private_feature_archives": features,
                "postprocess_rows_sha256": file_sha(rows_path), "human_approved_rows": 0,
                "no_model_inference_in_finalization": True,
                "finalization_additional_denseface_extraction": 0,
                "denseface_training_this_round": 0, "asd_training_this_round": 0,
                "new_visual_feature_extraction_this_round": True,
                "cmerc_e1_e2_training_or_fitting": 0,
                "original_media_features_or_code_modified": False, "audio_text_feature_changes": 0,
                "feature_scope": "Private candidate arrays only; valid is independent technical acceptance, original_common_valid = valid & official_valid; no human approval",
                "access_incident": _incident({}),
                "postprocess_code_sha256": {p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    checkpoint = args.private / "postprocess/SUMMARY_CHECKPOINT.json"
    _write_immutable(checkpoint, _bytes({"methods": methods, "coverage": coverage, "recovery": recovery,
                                        "manifest": manifest, "quality": quality}))
    publish(args.output, methods, coverage, recovery, manifest, quality)
    print(json.dumps({"status": "COMPLETED_CANDIDATES_PENDING_HUMAN_REVIEW", "rows": proof["canonical_cases"],
                      "rescued": links["rescued"], "feature_archives": len(features),
                      "summary_checkpoint_sha256": file_sha(checkpoint)}))


if __name__ == "__main__":
    main()
