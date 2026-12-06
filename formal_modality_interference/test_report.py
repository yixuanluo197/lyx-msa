from dataclasses import replace
from hashlib import sha256
import itertools
import json

import numpy as np
import pytest

from formal_modality_interference.report import (
    ANCHORS, CLASS_COUNT, FIELDS, JOINT, MODELS, PENDING, PROTOCOL, Prediction, SEEDS, SINGLE,
    aggregate, calculate_stats, canonical_key, condition_record, content_sha, contrasts, coverage_rows,
    file_sha, frozen_sources, load_phase, paired_single, prediction_metrics,
)


def logits(probabilities):
    return np.log(np.asarray(probabilities, dtype=np.float64)).tolist()


def probabilities(peak, cls=0):
    result = np.full(6, (1.0 - peak) / 5)
    result[cls] = peak
    return result


def prediction(p, q, key=("dialogue", "utt", 0), parts=()):
    p, q = map(np.asarray, (p, q))
    return Prediction(key, 0, "pair", parts, p, q, prediction_metrics(p, q, .55, .6))


def test_metrics_recompute_and_respect_real_k():
    p = probabilities(.8)
    flip = prediction(p, probabilities(.6, 1))
    same = prediction(p, probabilities(.7))
    other = prediction(probabilities(.9), probabilities(.85), key=("dialogue", "utt2", 1))
    r = calculate_stats([flip, same, other])
    assert r["flip_rate"] == pytest.approx(.25)
    assert r["confidence_change"] == pytest.approx(-.1)
    assert r["original_class_probability_drop"] == pytest.approx(.23)
    assert r["mu"] == pytest.approx(.3)
    assert r["delta"] == pytest.approx(.15)
    assert r["n_multi_version_utterances"] == 1
    assert r["k_max"] == 2
    assert calculate_stats([flip])["mu"] is None
    assert calculate_stats([flip])["delta"] is None


def test_exact_anchor_versions_and_clean_consistency():
    p = probabilities(.8)
    components = tuple(sorted((mode, (name, "a" * 64, "b" * 64)) for mode, name in ANCHORS.items()))
    key = canonical_key((1, 2, 3))
    model = "m3net"
    t = prediction(p, p, key, components)
    joint = {}
    for cond, modes in JOINT.items():
        wanted = tuple(x for x in components if x[0] in modes)
        joint[model, cond] = {(key, wanted): replace(t, components=wanted)}
    single = {(model, cond): {(key, ((mode, t.component(mode)),)): replace(t, components=((mode, t.component(mode)),))}
              for mode, cond in ANCHORS.items()}
    assert set(paired_single(single, joint, model)) == set(ANCHORS.values())
    artificial = ((components[0][0], ("pitch_p1", "a" * 64, "x" * 64)), components[1])
    joint[model, "TA"] = {(key, artificial): replace(t, components=artificial)}
    with pytest.raises(ValueError, match="different physical anchors"):
        paired_single(single, joint, model)


def test_softmax_and_frozen_e1_verified_before_publication():
    p = probabilities(.8)
    q = probabilities(.6, 1)
    cal = {"a": -1, "b": 2}
    clean, edited = [1 / (1 + np.exp(-(-1 + 2 * x.max()))) for x in (p, q)]
    record = {
        "dataset": "IEMOCAP", "condition": "mild",
        "dialogue_id": "a", "utterance_id": "b", "source_utterance_index": 0,
        "pair_id": "test", "label": 0,
        "components": {"text": {"condition": "mild", "clean_sha256": "a" * 64, "edited_sha256": "b" * 64}},
        "clean_probs": p.tolist(), "corrupted_probs": q.tolist(),
        "clean_logits": logits(p), "corrupted_logits": logits(q),
        "clean_e1": clean, "corrupted_e1": edited,
    }
    assert condition_record(record, "single", cal).metrics[0] == 1
    with pytest.raises(ValueError, match="Stored E1"):
        condition_record(dict(record, clean_e1=1.0), "single", cal)
    with pytest.raises(ValueError, match="Logit and Softmax"):
        condition_record(dict(record, corrupted_logits=logits(p)), "single", cal)


def test_covered_single_roster_keeps_partial_k_and_failures():
    a, b = ("dialogue", "one", 0), ("dialogue", "two", 1)
    signature = (("audio", ("pitch_p1", "a" * 64, "b" * 64)),)
    empty = {cond: [] for cond in itertools.chain.from_iterable(SINGLE.values())}
    empty["pitch_p1"] = [(a, True, "", True), (a, False, "one_version_failed", True),
                         (b, False, "input_check", True)]
    expected = {c: set() for c in empty}
    expected["pitch_p1"] = {(a, signature)}
    counts = {"canonical_validation_utterances": 8, "accepted_joint_utterances": 1, "anchor_intersection_utterances": 1}
    rows = coverage_rows("IEMOCAP", counts, empty, expected)
    pitch = next(x for x in rows if x["condition"] == "pitch_p1" and x["cohort"] == "all_valid")
    assert pitch["accepted_fraction_of_validation"] == .125
    assert pitch["attempted_utterances"] == 2
    assert pitch["failed_attempted_utterances"] == 1
    assert json.loads(pitch["k_distribution"]) == {"0": 7, "1": 1}
    assert json.loads(pitch["exclusion_reason_counts"]) == {"input_check": 1, "one_version_failed": 1}


def test_group_comparison_uses_paired_seed_standard_deviation():
    rows = []
    for i, seed in enumerate(SEEDS):
        for dataset, model, cond in itertools.product(CLASS_COUNT, MODELS, (*ANCHORS.values(), *JOINT)):
            value = 0.01 * i + (0.10 if cond == "TAV" else 0.0)
            rows.append({
                "dataset": dataset, "model": model, "seed": seed, "condition": cond,
                "cohort": "common_anchor", "condition_role": "primary", "label_status": "PENDING_HUMAN_REVIEW",
                "n_utterances": 3, "n_physical_pairs": 3, "n_dialogues": 1,
                "n_multi_version_utterances": 0, "k_max": 1, "mu": None, "delta": None,
                **{field: value for field in FIELDS},
            })
    t = next(x for x in aggregate(rows) if x["condition"] == "TAV")
    assert t["js_divergence_mean"] == pytest.approx(.12)
    assert t["js_divergence_seed_sd"] > 0
    r = next(x for x in contrasts(rows) if x["condition"] == "TAV")
    assert r["js_divergence_delta_mean"] == pytest.approx(.1)
    assert r["js_divergence_delta_seed_sd"] == pytest.approx(0, abs=1e-10)
    with pytest.raises(ValueError, match="Missing fixed Seed"):
        aggregate(rows[:-1])


def test_frozen_commit_for_both_dataset_sources():
    canonical, e1, hashes = frozen_sources()
    assert all(canonical[d]["utterance_count"] > 500 for d in CLASS_COUNT)
    assert len(e1) == 2 * len(MODELS) * len(SEEDS)
    assert len(hashes) > 4


def test_report_bundle_uses_pass_receipts_and_only_aggregates(tmp_path):
    from formal_modality_interference.report import run

    canonical, e1, _ = frozen_sources()
    stage, output = tmp_path / "stage", tmp_path / "output"
    stage.mkdir()
    for dataset, classes in CLASS_COUNT.items():
        dialogue = canonical[dataset]["dialogue_ids"][0]
        source = [dialogue, "fixture", 0]
        recipes = {}
        lanes = {}
        for mode, names in SINGLE.items():
            records = []
            for name in names:
                component = {"condition": name, "clean_sha256": "0" * 64,
                             "edited_sha256": sha256(name.encode()).hexdigest()}
                records.append({"key": source, "valid": True, "reason": "", **component})
                recipes[name] = {mode: component}
            path = stage / f"{dataset}_{mode}.json"
            np.save(path.with_suffix(".npy"), np.ones((1, 1), dtype=np.float32))
            path.write_text(json.dumps({
                "dataset": dataset, "role": "validation", "modality": mode, "records": records,
                "feature_sha256": file_sha(path.with_suffix(".npy")),
            }))
            lanes[mode] = (file_sha(path), file_sha(path.with_suffix(".npy")))
        plan = stage / f"{dataset}_plan.json"
        plan.write_text(json.dumps({
            "common_keys": [source], "smoke_keys": [source],
            "source_index_sha256": {mode: h[0] for mode, h in lanes.items()},
            "source_feature_sha256": {mode: h[1] for mode, h in lanes.items()},
        }))
        (stage / f"{dataset}_assembly.json").write_text("{}")
        if dataset == "MELD":
            for stage_name in ("smoke", "full"):
                path = stage / f"MELD_audio_joint_{stage_name}.json"
                np.save(path.with_suffix(".npy"), np.ones((1, 1), dtype=np.float32))
                path.write_text(json.dumps({
                    "dataset": dataset, "role": "validation", "phase": stage_name, "modality": "audio",
                    "keys_sha256": file_sha(plan), "features_sha256": file_sha(path.with_suffix(".npy")),
                    "records": [{"key": source, "audio_proof": {
                        "joint_stage_bigru_forward_verified": True, "joint_stage_context_steps": 33,
                    }}],
                    "receipt": {"joint_stage_full_dialogue_replays": 1,
                                "joint_stage_max_abs_error_vs_signed_single": 0.0},
                }))

        p = [0.80] + [0.20 / (classes - 1)] * (classes - 1)
        q = [0.75] + [0.25 / (classes - 1)] * (classes - 1)
        for seed, phase in [*(itertools.product(SEEDS, ("single", "joint"))), (SEEDS[0], "smoke")]:
            records = []
            conditions = recipes if phase == "single" else {
                cond: {mode: recipes[ANCHORS[mode]][mode] for mode in modes} for cond, modes in JOINT.items()
            }
            for model in MODELS:
                cal = e1[f"{dataset}/{model}/{seed}"]

                def map_e1(value):
                    return 1 / (1 + np.exp(-(cal["a"] + cal["b"] * max(value))))

                for cond, components in conditions.items():
                    components = {mode: dict(value) for mode, value in components.items()}
                    for mode, component in components.items():
                        index_sha, feature_sha = lanes[mode]
                        if dataset == "MELD" and mode == "audio" and phase != "single":
                            suffix = "smoke" if phase == "smoke" else "full"
                            path = stage / f"MELD_audio_joint_{suffix}.json"
                            index_sha, feature_sha = file_sha(path), file_sha(path.with_suffix(".npy"))
                        component.update(editor_index_sha256=index_sha, feature_source_sha256=feature_sha)
                    if dataset == "MELD" and "audio" in components:
                        components["audio"].update(feature_input_rows=2, audio_proof={
                            "whole_dialogue_bigru_recomputed": True, "peer_raw_descriptors_bitwise_equal": True,
                            "frozen_validity_preserved": True, "context_rows": 2,
                            "joint_stage_bigru_forward_verified": True, "joint_stage_context_steps": 33,
                        })
                    clean = {mode: "0" * 64 for mode in SINGLE}
                    changed = {mode: components.get(mode, {}).get("edited_sha256", clean[mode]) for mode in SINGLE}
                    physical = content_sha([dataset, canonical_key(source), clean, changed])
                    records.append({
                        "dataset": dataset, "split": "validation", "seed": seed, "model": model, "condition": cond,
                        "dialogue_id": source[0], "utterance_id": source[1], "source_utterance_index": source[2],
                        "label": 0, "label_status": "PROVISIONAL", "human_review": PENDING,
                        "pair_id": content_sha([dataset, cond, canonical_key(source), physical]),
                        "component_set_sha256": physical, "components": components,
                        "clean_input_sha256": clean, "corrupted_input_sha256": changed,
                        "feature_fingerprints": {
                            mode: {"clean_features_sha256": clean[mode], "corrupted_features_sha256": changed[mode],
                                   "changed_rows": [0] if mode in components else []} for mode in SINGLE
                        },
                        "clean_probs": p, "corrupted_probs": q, "clean_logits": logits(p), "corrupted_logits": logits(q),
                        "clean_e1": map_e1(p), "corrupted_e1": map_e1(q),
                    })
            count = len(records)
            path = stage / f"{dataset}_{seed}_{phase}.jsonl"
            encoded = "".join(json.dumps(x) + "\n" for x in records).encode()
            path.write_bytes(encoded)
            metrics = {"pairs": count // 2, "clean_top1_matches": True, "non_target_bitwise": True,
                       "original_validation_batch": True, "clean_probability_max_error": 0.0,
                       "clean_log_probability_max_error": 0.0, "conditions": dict.fromkeys(conditions, 1)}
            path.with_suffix(".json").write_text(json.dumps({
                "dataset": dataset, "seed": seed, "phase": phase, "status": "PASS",
                "pairs": count, "models": {m: metrics for m in MODELS}, "role": "validation",
                "protocol_sha256": file_sha(PROTOCOL), "joint_selection_sha256": file_sha(plan),
                "prediction_sha256": sha256(encoded).hexdigest(), "torch": "1.13.1+cu117",
                "human_review": PENDING,
            }))
    run(stage, output)
    published = json.loads((output / "DATA_SOURCE_MANIFEST.json").read_bytes())
    assert published["technical_status"] == "PASS"
    assert published["supervised_training_admitted"] == 0
    for ds in CLASS_COUNT:
        assert published["cohort_counts"][ds]["accepted_joint_utterances"] == 1
    table = (output / "SINGLE_MODALITY_SUMMARY.csv").read_text()
    assert "seed_count" in table and "fixture" not in table
    assert "clean_probs" not in table
    assert (output / "RESPONSE_COMPARISON.svg").stat().st_size > 500
    sample = stage / "IEMOCAP_20261203_smoke.jsonl"
    bad = json.loads(sample.with_suffix(".json").read_bytes())
    bad["prediction_sha256"] = "0" * 64
    sample.with_suffix(".json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="digest mismatch"):
        load_phase(stage, "IEMOCAP", 20261203, "smoke", e1, {})
