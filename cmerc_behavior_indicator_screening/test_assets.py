from hashlib import sha256
import json

import numpy as np
import pytest

from formal_modality_interference.report import content_sha

from cmerc_behavior_indicator_screening.assets import PENDING, _collect_phase, _metric_row


def test_metrics_preserve_signed_drop_and_original_label_correctness():
    clean = np.array([0.60, 0.25, 0.15])
    other = np.array([0.10, 0.65, 0.25])
    same_class_higher = np.array([0.65, 0.15, 0.20])
    changed = _metric_row(clean, other, 1)
    assert changed["drop"] == pytest.approx(0.50)
    assert changed["js"] > 0 and changed["flip"] and changed["correct"] == 1
    assert _metric_row(clean, clean, 1)["js"] == pytest.approx(0.0)
    assert _metric_row(clean, same_class_higher, 1)["drop"] == pytest.approx(-0.05)


def test_signed_scope_weights_and_skips_decoding_other_model(tmp_path):
    phase, dataset, seed, checkpoint = "single", "IEMOCAP", 20261203, "c" * 64
    prefix = tmp_path / f"{dataset}_{seed}_{phase}"
    archive, seal = prefix.with_suffix(".jsonl"), prefix.with_suffix(".json")
    key = ("dialogue", "utterance", 0)
    clean_vector = [0.45, 0.33, 0.05, 0.05, 0.07, 0.05]
    corrupt_vector = [0.25, 0.53, 0.05, 0.05, 0.07, 0.05]
    lanes = {"text": ("a" * 64, "b" * 64)}
    inputs = dict.fromkeys(("text", "audio", "visual"), "0" * 64)

    def row(token):
        edited = dict(inputs, text=token * 64)
        physical = content_sha([dataset, key, inputs, edited])
        return {
            "dataset": dataset, "split": "validation", "model": "cmerc", "seed": seed,
            "dialogue_id": key[0], "utterance_id": key[1], "source_utterance_index": key[2],
            "label": 1, "label_status": "PROVISIONAL", "human_review": PENDING,
            "condition": "mild", "checkpoint_sha256": checkpoint, "component_set_sha256": physical,
            "pair_id": content_sha([dataset, "mild", key, physical]),
            "components": {"text": {"condition": "mild", "clean_sha256": inputs["text"],
                                    "edited_sha256": edited["text"], "editor_index_sha256": lanes["text"][0],
                                    "feature_source_sha256": lanes["text"][1]}},
            "clean_input_sha256": inputs, "corrupted_input_sha256": edited,
            "feature_fingerprints": {
                mode: {"clean_features_sha256": inputs[mode], "corrupted_features_sha256": edited[mode],
                       "changed_rows": [0] if mode == "text" else []} for mode in inputs
            },
            "clean_probs": clean_vector, "corrupted_probs": corrupt_vector,
            "clean_logits": np.log(clean_vector).tolist(), "corrupted_logits": np.log(corrupt_vector).tolist(),
        }

    excluded = b'{"dataset":"IEMOCAP","split":"validation","model":"m3net","seed":20261203,bad payload\n'
    archive.write_bytes(excluded + b"".join(
        json.dumps(row(token), separators=(",", ":")).encode() + b"\n" for token in "12"
    ))
    digest = sha256(archive.read_bytes()).hexdigest()
    seal.write_text(json.dumps({
        "dataset": dataset, "seed": seed, "status": "PASS", "phase": phase, "role": "validation",
        "protocol_sha256": "protocol", "human_review": PENDING, "prediction_sha256": digest, "pairs": 3,
        "models": {"cmerc": {"checkpoint_sha256": checkpoint, "clean_probability_max_error": 0.0,
                             "clean_log_probability_max_error": 0.0, "clean_top1_matches": True,
                             "non_target_bitwise": True, "original_validation_batch": True,
                             "pairs": 2, "conditions": {"mild": 2}}},
    }))
    protocol = {"single": {"text": ["mild"]}, "absolute_tolerance": {
        "probabilities": 1e-4, "log_probabilities": 5e-4,
    }}
    signed = {archive.name: digest, seal.name: sha256(seal.read_bytes()).hexdigest()}

    def collect(label):
        return _collect_phase(tmp_path, dataset, seed, phase, checkpoint, protocol, "protocol",
                              signed, {}, {key: label}, lanes, "plan")

    rows, _, _ = collect(1)
    assert len(rows) == 2 and all(r["correct"] == 1 and r["k"] == 2 for r in rows)
    assert sum(row["weight"] for row in rows) == 1
    with pytest.raises(ValueError, match="unaligned original supervision"):
        collect(0)
    archive.write_bytes(archive.read_bytes().replace(b"bad payload", b"new payload"))
    with pytest.raises(ValueError, match="prediction SHA-256"):
        collect(1)
