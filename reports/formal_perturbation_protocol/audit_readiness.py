"""Verify existing Validation artifacts and publish aggregate eligibility only."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess

from text_adjective_masking_pilot.assets import E1_PATH, RAW_PATH, file_sha, open_validation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "8149320ffc9be576b47b284a517028ee39ea6303"
CROSS = "reports/cross_modal_pilot_consolidation"
TEXT_STAGE = ROOT / "text_adjective_masking_pilot/local/degree_guarded"
AUDIO_STAGE = ROOT / "audio_pilot/local/seeded_wave"
VISUAL_STAGE = ROOT / "visual_pilot/local"
SOURCE_PATH = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
COSMIC_PATH = "unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"
FREEZE_PATH = "audio_visual_reconstruction/UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json"
MELD_AUDIO_PATH = "meld_scaler_ablation/MELD_MINMAX_AUDIO_FEATURE_MANIFEST.json"
MELD_VISUAL_PATH = "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
PENDING = "PENDING_HUMAN_REVIEW"
SEEDS = tuple(range(20261203, 20261208))
MODELS = ("m3net", "cmerc")
CONDITIONS = {
    "text": ("mild", "strong"),
    "audio": ("pitch_p1", "pitch_m1", "pitch_p2", "pitch_m2", "pitch_p3", "pitch_m3",
              "timbre_mild", "timbre_strong"),
    "visual": ("occlusion_10", "occlusion_20", "occlusion_30", "blur_sigma1", "blur_sigma2", "blur_sigma3"),
}
HISTORICAL_SOURCES = (
    "reports/text_adjective_masking_pilot/VALIDATION_SOURCE_AND_REPLAY.json",
    "reports/audio_pilot/AUDIO_PAIRED_INFERENCE_AUDIT.json",
    "reports/visual_pilot/VISUAL_PAIRED_INFERENCE_AUDIT.json",
    "reports/visual_pilot/QC_IEMOCAP_VISUAL.json", "reports/visual_pilot/QC_MELD_VISUAL.json",
    "reports/meld_audio_feature_diagnosis/SHA256_MANIFEST.json",
)
PRIMARY = {
    "T": ("mild",),
    "A": ("pitch_p1", "pitch_m1", "timbre_mild"),
    "V": ("occlusion_20", "blur_sigma2"),
}


def registered_source(path):
    return json.loads(pinned(path))


def pinned(path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)


def assert_that(ok, description):
    if not ok:
        raise ValueError(description)


def read_json(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    assert_that(path.is_file() and file_sha(path) == expected, f"Frozen bytes differ for {path.name}")


def match_ids(sets):
    return set.intersection(*(set(x) for x in sets))


def audit_media(groups):
    files = {}
    counts = {}
    fields = {"text": ("text_source", "text_source_sha256"),
              "label": ("label_source", "label_source_sha256"),
              "audio": ("audio_path", "audio_sha256"), "video": ("video_path", "video_sha256")}
    for dataset, data in groups.items():
        present = {}
        rows = data["canonical_rows"]
        for slot, (location, digest) in fields.items():
            observed = [(r[location], r[digest]) for r in rows if r[location]]
            for name, sha in observed:
                p = Path(name)
                assert_that(files.setdefault(p, sha) == sha, "One media path has conflicting signed hashes")
            present[slot] = {"rows_with_signed_path": len(observed), "rows_without_signed_path": len(rows) - len(observed),
                             "unique_files": len(set(name for name, _ in observed))}
        counts[dataset] = present
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: check(*item), files.items()))
    return counts, len(files)


def audit_models(groups, e1):
    files, records = [], {}
    for dataset, data in groups.items():
        records[dataset] = {}
        for m, s in itertools.product(MODELS, SEEDS):
            ref = data["group"]["seeds"][str(s)][m]
            cal = e1["calibrators"][f"{dataset}/{m}/{s}"]
            assert_that(cal["checkpoint_sha256"] == ref["checkpoint_sha256"] and
                        cal["validation_predictions_sha256"] == ref["validation_predictions_sha256"],
                        "Frozen calibrator binds a different model or Validation archive")
            for field in ("checkpoint", "effective_config", "selection"):
                files.append((ROOT / ref[field], ref[f"{field}_sha256"]))
            selection = read_json(ROOT / ref["selection"])
            assert_that(selection["test_labels_read"] is False and
                        selection["selected_epoch"] == ref["selected_epoch"], "Wrong selection protocol")
            records[dataset][f"{m}/{s}"] = {
                key: ref[key] for key in ("checkpoint_sha256", "effective_config_sha256",
                                          "selection_sha256", "validation_predictions_sha256", "selected_epoch")
            }
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: check(*item), files))
    return records


def audit_extractors():
    from audio_visual_reconstruction.iemocap_audio import frozen_tools
    from meld_audio_official_recovery.minimal_apply import frontend

    release, meld_audio, meld_visual = map(registered_source, (FREEZE_PATH, MELD_AUDIO_PATH, MELD_VISUAL_PATH))
    check_specs = {}
    for modality in ("audio", "visual"):
        lane = release["lanes"][f"IEMOCAP/{modality}"]
        for role in ("weights", "source", "validation_receipt"):
            check_specs[f"IEMOCAP_{modality}_{role}"] = lane[role]
    for key in ("scaler", "bi_gru_weights"):
        check_specs[f"MELD_audio_{key}"] = meld_audio[key]
    check_specs["MELD_audio_L2_selector"] = {
        "path": "features_reconstructed_v2/formal/audio/runs_20261201/standard_selector/selector_1611.npz",
        "sha256": registered_source("reports/audio_pilot/QC_MELD_FEATURE_RECEIPT.json")["feature_receipts"]["selector_sha256"],
    }
    for key in ("meld_visual_weights", "meld_visual_config", "meld_visual_encoder_source",
                "meld_matcher_frozen_config", "meld_matcher_templates", "meld_matcher_sface",
                "meld_matcher_yunet", "meld_matcher_source", "meld_matcher_protocol", "meld_matcher_inference"):
        check_specs[key] = meld_visual["assets"][key]
    for item in check_specs.values():
        check(ROOT / item["path"], item["sha256"])
    outputs = {key: item["sha256"] for key, item in check_specs.items()}
    for dataset, load_tools in (("IEMOCAP", frozen_tools), ("MELD", frontend)):
        engine_dir, ffmpeg, proof = load_tools()
        audio_receipt = registered_source(f"reports/audio_pilot/QC_{dataset}_FEATURE_RECEIPT.json")
        thresholds = registered_source(f"reports/audio_pilot/QC_{dataset}_SOURCE_RECEIPT.json")
        paths = {
            "opensmile": (engine_dir / "bin/SMILExtract", audio_receipt["feature_receipts"]["opensmile_sha256"]),
            "ffmpeg": (ffmpeg, audio_receipt["feature_receipts"]["ffmpeg_sha256"]),
        }
        backend, = (ROOT / "audio_pilot/local/deps").glob("parselmouth*.so")
        paths["praat_backend"] = (backend, thresholds["waveform_runtime"]["backend_binary_sha256"])
        for name, (path, digest) in paths.items():
            check(path, digest)
            outputs[f"{dataset}_{name}"] = digest
        outputs[f"{dataset}_verified_tool_tree_file_count"] = len(proof["files"])
    return outputs


def pilot_assets(dataset, reports):
    text_proof = reports["text"]["validation_runs"][dataset]
    audio_proof = reports["audio"]["datasets"][dataset]
    visual_proof = reports["visual"][dataset]
    text_plan, text_archive = [TEXT_STAGE / f"{dataset}_{name}" for name in ("plan.json", "text_features.npz")]
    audio_index_path = AUDIO_STAGE / f"{dataset}_feature_index.json"
    visual_index_path = VISUAL_STAGE / f"{dataset}_visual_index.json"
    artifacts = [
        (text_plan, text_proof["pos_plan_sha256"]),
        (text_archive, text_proof["text_extractor"]["archive_sha256"]),
        (audio_index_path, audio_proof["feature_index_sha256"]),
        (visual_index_path, visual_proof["private_visual_index_sha256"]),
        (VISUAL_STAGE / f"{dataset}_crops.npz", visual_proof["private_crop_archive_sha256"]),
        (VISUAL_STAGE / f"{dataset}_edited_pixels.npz", visual_proof["private_edited_pixels_sha256"]),
        (VISUAL_STAGE / f"{dataset}_visual_features.npz", visual_proof["private_feature_archive_sha256"]),
    ]
    receipts = {}
    for path, sha in artifacts:
        check(path, sha)
        receipts[path.relative_to(ROOT).as_posix()] = sha
    audio_index = read_json(audio_index_path)
    assert_that(audio_index["role"] == "validation" and not audio_index["test_inputs_opened"],
                "Unexpected audio archive role")
    seen = {}
    for i, item in enumerate(audio_index["files"], 1):
        path = AUDIO_STAGE / item["path"]
        assert_that(path.is_relative_to(AUDIO_STAGE / dataset), "Unexpected audio feature path")
        check(path, item["sha256"])
        seen[f"{i:02}"] = item["sha256"]
    assert_that(seen == audio_proof["private_dialogue_feature_sha256"],
                "Audio dialogue feature receipt differs")
    return read_json(text_plan), {"verified_private_files": receipts, "audio_dialogue_archives": len(seen)}


def audit_prediction_archives(clean, sources):
    source_index = {d: {key(r): r["label"] for r in x["canonical_rows"]} for d, x in clean.items()}
    e1 = registered_source(E1_PATH)["calibrators"]
    versions = {}
    counts = {}
    for mode, allowed in CONDITIONS.items():
        record = sources["private_archive_receipts"][mode]
        path = ROOT / record["relative_path"]
        check(path, record["sha256"])
        counts[mode] = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                assert_that(item["split"] == "validation", "Non-Validation prediction row")
                condition = item["condition"]
                if condition not in allowed:
                    continue
                d, m, s = item["dataset"], item["model"], item["seed"]
                k = key(item)
                ref = e1[f"{d}/{m}/{s}"]
                assert_that(item["valid"] and item["label"] is not None and source_index[d][k] == item["label"] and
                            item["checkpoint_sha256"] == ref["checkpoint_sha256"] and
                            item.get("validation_predictions_sha256", item.get("prediction_archive_sha256"))
                            == ref["validation_predictions_sha256"], "Drift in archive keys, label or checkpoint")
                row = versions.setdefault((d, m, s, mode, condition), {}).setdefault(k, set())
                digest_key = {"text": "corrupted_sha256", "audio": "corrupted_pcm_sha256",
                              "visual": "edited_pixels_sha256"}[mode]
                edit = item[digest_key]
                assert_that(edit not in row, "Repeated physical version in one condition")
                row.add(edit)
                counts[mode] += 1
        for d, cond in itertools.product(clean, allowed):
            expected = versions[d, MODELS[0], SEEDS[0], mode, cond]
            for m, s in itertools.product(MODELS, SEEDS):
                assert_that(versions[d, m, s, mode, cond] == expected, "Physical roster differs across models and Seeds")
    assert_that(counts == sources["checks"]["core_condition_records"], "Core prediction count differs")
    return versions, counts


def review_status(dataset):
    review_files = {
        "text": (TEXT_STAGE / f"{dataset}_HUMAN_REVIEW.csv", "reviewer_1_decision", "reviewer_2_decision"),
        "audio": (AUDIO_STAGE / dataset / f"{dataset}_AUDIO_HUMAN_REVIEW.csv",
                  "reviewer_1_label_preserved", "reviewer_2_label_preserved"),
        "visual": (VISUAL_STAGE / f"{dataset}_VISUAL_HUMAN_REVIEW.csv",
                   "reviewer_1_label_preserved", "reviewer_2_label_preserved"),
    }
    out = {}
    for kind, (path, a, b) in review_files.items():
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if kind == "audio":
            rows = [r for r in rows if r["kind"] in {"pitch", "timbre"}]
        if kind == "text":
            rows = [r for r in rows if {"mild", "strong"}.intersection(r["conditions"].split("|"))]
        assert_that(all(r["dataset"] == dataset for r in rows), "Mixed dataset review table")
        both = sum(bool(r[a].strip() and r[b].strip()) for r in rows)
        out[kind] = {"review_table_rows": len(rows),
                     "objective_qc_pass_rows": (sum(r["objective_qc_pass"].lower() == "true" for r in rows)
                                                if kind == "audio" else len(rows)),
                     "rows_with_two_label_decisions": both,
                     "status_pending_rows": sum(r["review_status"] == PENDING for r in rows),
                     "file_sha256": file_sha(path)}
    assert_that(all(r["rows_with_two_label_decisions"] == 0 for r in out.values()),
                "Review status changed. Reconcile human decisions before issuing this snapshot.")
    return out


def key(record):
    return (str(record["dialogue_id"]), str(record["utterance_id"]), int(record["source_utterance_index"]))


def clean_eligible(data, plan):
    assert_that(plan["role"] == "validation", "Unexpected text planning role")
    source = {key(r): r for r in data["canonical_rows"]}
    assert_that(set(source) == {key(r) for r in plan["rows"]}, "Text plan identities differ from Canonical Validation")
    text_k = {}
    for row in plan["rows"]:
        k = key(row)
        assert_that(row["original_text_sha256"] == sha256(source[k]["text"].encode()).hexdigest(),
                    "Text plan source text changed")
        versions = {v["text_sha256"] for v in row["versions"] if "mild" in v["kinds"]}
        strong = {v["text_sha256"] for v in row["versions"] if "strong" in v["kinds"]}
        assert_that(len(versions) == row["counts"]["mild_unique_versions"] and len(strong) == int(bool(versions)),
                    "Planned Mild or Strong text SHA count differs")
        text_k[k] = len(versions)
    masks = {}
    for item in data["items"]:
        ids = zip(item["utterance_ids"], item["utterance_indices"], strict=True)
        for i, (utterance, source_index) in enumerate(ids):
            k = key({"dialogue_id": item["dialogue_id"], "utterance_id": utterance,
                     "source_utterance_index": source_index})
            masks[k] = {mode: bool(arr[i]) for mode, arr in item["valid"].items()}
    assert_that(set(masks) == set(source), "Graph mask identities differ from Canonical Validation")
    known = {k for k, r in source.items() if r["label"] is not None}
    eligible = {
        "T": {k for k in known if text_k[k] and masks[k]["text"]},
        "A": {k for k in known if masks[k]["audio"] and source[k]["audio_path"]},
        "V": {k for k in known if masks[k]["visual"] and source[k]["video_path"]},
    }
    return source, known, text_k, eligible


def k_row(dataset, scope, modality, condition, denom, candidate_n, ks, evidence):
    count = Counter(ks.values())
    positive = {k for k, n in ks.items() if n > 0}
    assert_that(len(positive) <= candidate_n and (not count or max(count) <= 5), "Invalid fixed condition version count")
    return {
        "dataset": dataset, "scope": scope, "modality": modality, "condition": condition,
        "canonical_validation_rows": denom, "eligible_or_attempted_denominator": candidate_n,
        "utterances_with_k_ge_1": len(positive), "dialogues_with_k_ge_1": len({k[0] for k in positive}),
        "component_intersection_utterances": "", "component_intersection_dialogues": "",
        **{f"k{i}_utterances": count[i] if i else candidate_n - len(positive) for i in range(6)},
        "k_ge_2_utterances": sum(n for k, n in count.items() if k >= 2), "distinct_versions": sum(ks.values()),
        "completed_double_review_versions": 0, "status": PENDING, "evidence": evidence,
    }


def overlap_row(dataset, scope, modes, conditions, canonical, keys):
    return {
        "dataset": dataset, "scope": scope, "modality": modes, "condition": "+".join(conditions),
        "canonical_validation_rows": canonical, "eligible_or_attempted_denominator": "",
        "utterances_with_k_ge_1": "", "dialogues_with_k_ge_1": "",
        "component_intersection_utterances": len(keys), "component_intersection_dialogues": len({k[0] for k in keys}),
        **{f"k{i}_utterances": "" for i in range(6)}, "k_ge_2_utterances": "", "distinct_versions": "",
        "completed_double_review_versions": 0, "status": PENDING,
        "evidence": "component_key_intersection_only_no_joint_edit_or_inference",
    }


def coverage(dataset, clean, plan, values):
    source, known, text_k, possible = clean_eligible(clean, plan)
    canonical = len(source)
    results = [
        k_row(dataset, "all_validation_text_plan_known_labels", "T", "mild", canonical, len(known),
              {k: n for k, n in text_k.items() if k in possible["T"]}, "verified_BPE_plan_no_edit_inference_or_human_QC"),
        k_row(dataset, "all_validation_text_plan_known_labels", "T", "strong", canonical, len(known),
              {k: 1 for k in possible["T"]}, "verified_BPE_plan_no_edit_inference_or_human_QC"),
    ]
    rosters = {}
    for letter, kind in (("T", "text"), ("A", "audio"), ("V", "visual")):
        for condition in CONDITIONS[kind]:
            rows = values[dataset, MODELS[0], SEEDS[0], kind, condition]
            assert_that(set(rows) <= possible[letter], "Pilot cohort outside verified current Clean availability")
            ks = {k: len(versions) for k, versions in rows.items()}
            results.append(k_row(dataset, "historical_pilot_technical_qc", letter, condition, canonical, 50, ks,
                                 "signed_archive_exact_roster_for_two_models_and_five_seeds"))
            rosters[condition] = set(ks)
    for modes in ("TA", "TV", "AV", "TAV"):
        for conditions in itertools.product(*(PRIMARY[mode] for mode in modes)):
            results.append(overlap_row(dataset, "historical_pilot_primary_components", modes, conditions,
                                       canonical, match_ids(rosters[cond] for cond in conditions)))
    clean_counts = {mode: len(keys) for mode, keys in possible.items()}
    clean_counts["TAV"] = len(match_ids(possible.values()))
    clean_counts["TAV_dialogues"] = len({k[0] for k in match_ids(possible.values())})
    return results, clean_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-cosmic-sha", metavar="JSON", type=Path,
                        help="Optional read-only COSMIC checkpoint digest evidence, keyed by dataset")
    args = parser.parse_args()
    clean, provenance = open_validation()
    previous = registered_source(f"{CROSS}/DATA_SOURCE_MANIFEST.json")
    values, archive_counts = audit_prediction_archives(clean, previous)
    assets = audit_extractors()
    raw, nfiles = audit_media(clean)
    model_records = audit_models(clean, registered_source(E1_PATH))
    review, rows, group_result, audit_pilot = {}, [], {}, {}
    source_paths = [
        *[f"{CROSS}/{n}" for n in ("FINAL_REPORT.md", "BEHAVIOR_INDICATOR_ANALYSIS.md",
                                  "E2_DESIGN_RECOMMENDATION.md", "CROSS_MODAL_MATCHED.csv",
                                  "CROSS_MODAL_SUMMARY.csv", "DATA_SOURCE_MANIFEST.json", "analyze.py")],
        "canonical_split/canonical_split_manifest.json", E1_PATH, SOURCE_PATH, COSMIC_PATH, FREEZE_PATH,
        MELD_AUDIO_PATH, MELD_VISUAL_PATH, "paired_inference/pipeline.py", "paired_inference/validation_protocol.json",
        "reports/paired_inference_acceptance/ACCEPTANCE_EVIDENCE.json",
        "text_adjective_masking_pilot/protocol.json", "audio_pilot/protocol.json", "visual_pilot/protocol.json",
        "text_adjective_masking_pilot/assets.py", "audio_pilot/signal.py", "audio_pilot/features.py",
        "visual_pilot/pixels.py",
        "reports/audio_pilot/AUDIO_QC.md", "reports/visual_pilot/VISUAL_QC.md",
        "text_adjective_masking_pilot/fairseq_worker.py",
        *[f"reports/audio_pilot/QC_{d}_{kind}_RECEIPT.json" for d in clean for kind in ("FEATURE", "SOURCE")],
        "reports/meld_audio_feature_diagnosis/MELD_LAYER_TRACE.md",
        "reports/text_adjective_masking_pilot/VALIDATION_ADJECTIVE_COVERAGE.csv",
    ]
    reports = {
        "text": registered_source("reports/text_adjective_masking_pilot/VALIDATION_SOURCE_AND_REPLAY.json"),
        "audio": registered_source("reports/audio_pilot/AUDIO_PAIRED_INFERENCE_AUDIT.json"),
        "visual": {d: registered_source(f"reports/visual_pilot/QC_{d}_VISUAL.json") for d in clean},
    }
    for d in clean:
        plan, audit_pilot[d] = pilot_assets(d, reports)
        current_rows, group_result[d] = coverage(d, clean[d], plan, values)
        rows.extend(current_rows)
        review[d] = review_status(d)
    cosmic = {d: value["cosmic_checkpoint_sha256"] for d, value in provenance["datasets"].items()}
    remote = "signed_previous_run_receipt"
    if args.remote_cosmic_sha:
        assert_that(read_json(args.remote_cosmic_sha) == cosmic, "Remote COSMIC checkpoint evidence differs")
        remote = "remote_sha256_read_only_verified"
    with (HERE / "K_COVERAGE_AUDIT.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    source_hashes = {p: sha256(pinned(p)).hexdigest() for p in (*source_paths, *HISTORICAL_SOURCES)}
    manifest = {
        "repository": "yixuanluo197/lyx-msa", "base_branch": "codex/cross-modal-pilot-consolidation", "base_commit": BASE,
        "scope": "Canonical Validation only", "test_assets_opened": False, "new_edits": 0, "new_model_forwards": 0,
        "e2_training_runs": 0, "status": PENDING, "source_sha256": source_hashes,
        "historical_modality_sources": {k: {"branch": v["branch"], "commit": v["commit"]}
                                        for k, v in previous["sources"].items()},
        "verified_private_prediction_archives": {
            k: previous["private_archive_receipts"][k] for k in CONDITIONS
        },
        "verified_original_raw_roster": {"relative_path": RAW_PATH, "sha256": provenance["raw_roster_sha256"],
                                         "unique_files_verified": nfiles, "datasets": raw},
        "verified_pilot_feature_archives": audit_pilot, "verified_audio_visual_extractors": assets,
        "frozen_cosmic_best": {"verification": remote, "sha256": cosmic},
        "original_validation_selected_model_records": model_records,
        "validation_roster": provenance["datasets"], "verified_core_prediction_rows": archive_counts,
        "clean_prerequisite_intersections": group_result, "human_review": review,
        "joint_status": "component_joins_verified; formal_joint_forward_and_double_review_pending",
        "sha256_generated": {path.name: file_sha(path) for path in sorted(HERE.iterdir()) if path.is_file()
                             and path.suffix in {".md", ".csv", ".py"}},
    }
    (HERE / "DATA_SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"media_files": nfiles, "raw_availability": raw, "clean_prerequisite_counts": group_result,
                      "verified_extractors": len(assets), "review": review, "cross_cohort_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
