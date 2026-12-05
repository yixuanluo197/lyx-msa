"""Extract authorized Validation audio pairs with the frozen IS10 and MELD pipelines."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path

import numpy as np

from audio_visual_reconstruction import iemocap_audio as is10
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json
from meld_audio_official_recovery import minimal, minimal_apply
from meld_minmax_final import audio as locked_audio
from meld_scaler_ablation import candidate
from paired_inference.audio import (
    IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA, MINMAX_RELEASE_SHA, check_release, image_or_audio_overrides,
)
from text_adjective_masking_pilot.assets import RAW_PATH, RAW_SHA, read_jsonl

from .assets import (
    AUDIO_CLEAN_TOLERANCE, DATASETS, KEYS, LOCAL, REPORTS, columns, row_key, safe_stage, save_npz, verify_parent,
)


class FrozenValidationLane:
    """The existing paired audio primitives under the narrower Validation gate."""

    def __init__(self, dataset, workers):
        self.dataset = dataset
        self.workers = workers
        if dataset == "IEMOCAP":
            lane = check_release(IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA)["lanes"]["IEMOCAP/audio"]
            for name in ("source", "weights", "validation_receipt"):
                locked_audio.locked_asset(lane[name])
            fit = read_json(REPO / lane["validation_receipt"]["path"])
            if fit["fit_role"] != "train" or fit["normalizer_sha256"] != lane["weights"]["sha256"]:
                raise ValueError("IEMOCAP audio preparation changed the original Train Z-score")
            self.release, self.ffmpeg, _ = is10.frozen_tools()
            self.profile, self.fields = "is10", is10.STANDARD_FIELDS_SHA
            self.parameters = is10.read_parameters(REPO / lane["weights"]["path"], lane["weights"]["sha256"])
            self.proof = {"profile": "IS10", "dimensions": [1582],
                          "zscore_sha256": lane["weights"]["sha256"], "fit_role": "train"}
        else:
            register = check_release(locked_audio.AUDIO_MANIFEST, MINMAX_RELEASE_SHA)
            scaler = locked_audio.locked_asset(register["scaler"], locked_audio.SCALER_SHA)
            encoder = locked_audio.locked_asset(register["bi_gru_weights"], locked_audio.B_ENCODER_SHA)
            for name in ("candidate_source", "unchanged_baseline_architecture", "unchanged_baseline_raw_frontend"):
                locked_audio.locked_asset(register[name])
            for name in ("scaler.json", "encoder.json"):
                locked_audio.locked_asset(register["artifacts"][name])
            if any(os.environ.get(key) != value for key, value in locked_audio.ENVIRONMENT.items()):
                raise ValueError("MELD requires the frozen CPU-only TensorFlow runtime settings")
            self.release, self.ffmpeg, _ = minimal_apply.frontend()
            self.profile, self.fields = "compare", minimal.FIELDS_SHA
            self.parameters = candidate.load_scaler(scaler, minimal.SELECTOR)
            self.models, _ = candidate.load_models(encoder, locked_audio.B_ENCODER_SHA, scaler, minimal_apply.tensorflow())
            self.proof = {"profile": "IS13 ComParE", "dimensions": [6373, 1611, 300], "fixed_context_steps": 33,
                          "selector_sha256": minimal.SELECTOR_SHA, "scaler_sha256": locked_audio.SCALER_SHA,
                          "encoder_sha256": locked_audio.B_ENCODER_SHA, "fit_role": "train"}
        self.proof.update(field_order_sha256=self.fields, ffmpeg_sha256=sha256(self.ffmpeg),
                          opensmile_sha256=sha256(self.release / "bin/SMILExtract"))

    def describe(self, rows):
        if not rows or any(row["split"] != "validation" or row["dataset"] != self.dataset for row in rows):
            raise ValueError("This worker only accepts the signed Validation role")
        return minimal_apply.collect(rows, self.release, self.ffmpeg, self.profile, self.fields,
                                     min(self.workers, len(rows)))

    def encode(self, raw, rows):
        values, valid, reason = raw
        if self.dataset == "IEMOCAP":
            return is10.transform(values, valid, self.parameters, "zscore"), valid, reason
        return candidate.checked_infer(values, valid, reason, rows, self.parameters, self.models)[:3]


    def encode_contexts(self, contexts, rows):
        """Batch independent versions of one complete dialogue, keeping each 33-step sequence isolated."""
        if self.dataset == "IEMOCAP":
            return [self.encode(context, rows) for context in contexts]
        # The frozen packer separates batches by this temporary slot ID, then sorts each complete
        # dialogue by its original numeric Utterance ID. No temporary key enters a published feature row.
        packing_rows = [{**row, "dialogue_id": batch_slot}
                        for batch_slot in range(len(contexts)) for row in rows]
        merged = tuple(np.concatenate(lanes) for lanes in zip(*contexts, strict=True))
        encoded = self.encode(merged, packing_rows)
        size = len(rows)
        return [tuple(array[slot * size:(slot + 1) * size] for array in encoded)
                for slot in range(len(contexts))]


def verify_bound_sources(dataset, manifest):
    if (manifest["dataset"] != dataset or manifest["role"] != "validation"
            or manifest["test_inputs_opened"] is not False):
        raise ValueError("Pilot inputs are not bound to Canonical Validation")
    path = REPO / RAW_PATH
    if sha256(path) != RAW_SHA:
        raise ValueError("Train/Validation raw input roster differs from the audited freeze")
    source_rows = manifest["source_rows"]
    dialogue_ids = {target["dialogue_id"] for target in manifest["targets"]}
    known = [row for row in read_jsonl(path) if row["dataset"] == dataset and row["split"] == "validation"
             and row["dialogue_id"] in dialogue_ids]
    if len(source_rows) != len(known):
        raise ValueError("A selected dialogue is incomplete")
    for original, staged in zip(known, source_rows, strict=True):
        if original["split"] != "validation" or any(original[field] != value for field, value in staged.items()):
            raise ValueError("The staged graph/audio roster differs from signed original order")
    allowed_keys = {row_key(row) for row in known}
    keys = [row_key(row) for row in manifest["targets"]]
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= allowed_keys:
        raise ValueError("A Pilot target is missing, duplicated or outside these Validation dialogues")


def asset(stage, relative):
    if not relative:
        raise ValueError("Expected local pilot media for a passing QC version")
    path = (stage / relative).resolve()
    if stage not in path.parents:
        raise ValueError("Pilot media path escapes the private waveform stage")
    return path


def digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def exact(a, b):
    return all(np.array_equal(left, right) for left, right in zip(a, b, strict=True))


def take(raw, indices):
    return tuple(array[indices] for array in raw)


def load_expected(manifest, stage, rows):
    spec = manifest["expected_validation_audio"]
    path = asset(stage, spec["path"])
    if sha256(path) != spec["sha256"]:
        raise ValueError("Reference registered Validation audio snapshot changed")
    with np.load(path, allow_pickle=False) as bank:
        if any(bank[field].tolist() != [row[field] for row in rows] for field in KEYS):
            raise ValueError("Registered audio features use a different Validation order")
        return tuple(bank[field] for field in ("features", "valid", "missing_reason"))


def prepare_audio_edits(manifest, stage, rows, lane, clean_raw):
    lookup = {row_key(row): index for index, row in enumerate(rows)}
    clean_rows = []
    corrupt_rows = []
    corruption_edits = []
    for target in manifest["targets"]:
        index = lookup[row_key(target)]
        original = rows[index]
        clean_rows.append(image_or_audio_overrides([original], {0: (
            asset(stage, target["clean_path"]), target["clean_sha256"])}, "audio")[0])
        for edit in target["variants"]:
            if edit["valid"]:
                changed = image_or_audio_overrides([original], {0: (
                    asset(stage, edit["path"]), edit["edited_sha256"])}, "audio")[0]
                corrupt_rows.append(changed)
                corruption_edits.append((target, edit, index))
    equivalent = lane.describe(clean_rows)
    selected = [lookup[row_key(target)] for target in manifest["targets"]]
    if not exact(equivalent, take(clean_raw, selected)):
        raise ValueError("Clean canonical WAV does not reproduce the signed original source functionals")
    if not corrupt_rows:
        raise ValueError("No signal passed the objective audio quality checks")
    print(f"{lane.dataset}: re-extract {len(corrupt_rows)} modified targets exactly once each", flush=True)
    alternate_descriptors = lane.describe(corrupt_rows)
    return list(zip(corruption_edits, zip(*alternate_descriptors, strict=True), strict=True))


def export(dataset, stage, reports, workers):
    path = stage / f"{dataset}_audio_inputs.json"
    manifest = read_json(path)
    verify_bound_sources(dataset, manifest)
    lane = FrozenValidationLane(dataset, workers)
    rows = manifest["source_rows"]
    expected = load_expected(manifest, stage, rows)
    print(f"{dataset}: replay {len(rows)} original rows of complete selected Validation dialogues", flush=True)
    clean_raw = lane.describe(rows)
    clean_encoded = lane.encode(clean_raw, rows)
    if not exact(clean_encoded[1:], expected[1:]):
        raise ValueError("Clean re-extraction changed the registered audio availability mask")
    clean_error = float(np.max(np.abs(clean_encoded[0] - expected[0])))
    if clean_error > AUDIO_CLEAN_TOLERANCE:
        raise ValueError("Clean re-extraction did not reproduce the archived Validation audio features")
    edits = prepare_audio_edits(manifest, stage, rows, lane, clean_raw)
    targets_per_dialogue = defaultdict(list)
    for (target, edit, index), descriptors in edits:
        targets_per_dialogue[target["dialogue_id"]].append((target, edit, index, descriptors))
    dialogue_indices = defaultdict(list)
    for index, row in enumerate(rows):
        dialogue_indices[row["dialogue_id"]].append(index)
    pass_counts, fail_counts = Counter(), Counter()
    non_target_effects, non_target_tolerated_effects = [], []
    files = []
    archive_dir = stage / dataset / "features"
    archive_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    repeat_verified = False
    audit_unbatched = {}
    for number, (dialogue, variants) in enumerate(targets_per_dialogue.items(), 1):
        indexes = dialogue_indices[dialogue]
        source = [rows[index] for index in indexes]
        index_map = {index: local for local, index in enumerate(indexes)}
        baseline_raw = take(clean_raw, indexes)
        prepared = []
        for target, edit, index, vectors in variants:
            local_index = index_map[index]
            if not vectors[1] or not baseline_raw[1][local_index]:
                edit.update(valid=False, reason="frozen_raw_frontend_invalid_for_edit")
                fail_counts[edit["reason"]] += 1
                continue
            alternative = tuple(array.copy() for array in baseline_raw)
            for store, value in zip(alternative, vectors, strict=True):
                store[local_index] = value
            others = [local for local in range(len(indexes)) if local != local_index]
            if not exact(take(alternative, others), take(baseline_raw, others)):
                raise ValueError("An edit changed a non-target raw descriptor")
            prepared.append((target, edit, local_index, others, alternative))
        if not prepared:
            continue
        contexts = [baseline_raw, *(item[-1] for item in prepared)]
        batch = lane.encode_contexts(contexts, source)
        baseline = batch[0]
        baseline_reference = take(clean_encoded, indexes)
        if not exact(baseline[1:], baseline_reference[1:]) or float(np.max(np.abs(
                baseline[0] - baseline_reference[0]))) > AUDIO_CLEAN_TOLERANCE:
            raise ValueError("Packed clean BiGRU diverged from the registered full clean pass")
        records, features = [], []
        for (target, edit, local_index, others, alternative), encoded in zip(prepared, batch[1:], strict=True):
            if not exact(baseline[1:], encoded[1:]):
                raise ValueError("A rebuilt audio context changed its modality availability")
            change = np.max(np.abs(encoded[0] - baseline[0]), axis=-1)
            peer_changed = int(np.count_nonzero(change[others]))
            peer_above_epsilon = int(np.count_nonzero(change[others] > 1e-6))
            if dataset == "IEMOCAP" and peer_changed:
                raise ValueError("Independent IS10 unexpectedly changed a peer utterance")
            if not change[local_index] > 0:
                edit.update(valid=False, reason="frozen_target_audio_features_unchanged")
                fail_counts[edit["reason"]] += 1
                continue
            if not repeat_verified:
                repeated = lane.encode_contexts(contexts, source)
                if not all(exact(a, b) for a, b in zip(batch, repeated, strict=True)):
                    raise ValueError("Independent repeated batch audio features are not bitwise deterministic")
                repeat_verified = True
            if edit["kind"] not in audit_unbatched:
                independent = lane.encode(alternative, source)
                separate_delta = float(np.max(np.abs(encoded[0] - independent[0])))
                if not exact(encoded[1:], independent[1:]) or separate_delta > AUDIO_CLEAN_TOLERANCE:
                    raise ValueError("Packed perturbation disagrees with the independent per-dialogue forward")
                audit_unbatched[edit["kind"]] = {"variant_id": edit["variant_id"], "max_abs_delta": separate_delta}
            edit["feature_proof"] = {
                "context_rows_encoded": len(indexes),
                "raw_indices_reextracted_for_corrupted": [source[local_index]["source_utterance_index"]],
                "raw_untouched_reused": len(others), "peer_raw_descriptors_bitwise_equal": True,
                "non_target_rows_with_changed_output": peer_changed,
                "non_target_rows_with_change_above_1e_6": peer_above_epsilon,
                "clean_features_sha256": digest_array(baseline[0]), "edited_features_sha256": digest_array(encoded[0]),
            }
            non_target_effects.append(peer_changed)
            non_target_tolerated_effects.append(peer_above_epsilon)
            pass_counts[edit["variant_id"]] += 1
            records.append((target["case_id"], edit["variant_id"]))
            features.append(encoded[0])
        if records:
            case_ids, variant_ids = zip(*records, strict=True)
            output = archive_dir / f"dialogue_{number:03d}.npz"
            save_npz(output, **columns(source), clean=baseline[0], valid=baseline[1], missing_reason=baseline[2],
                     edited=np.stack(features), case_id=np.asarray(case_ids), variant_id=np.asarray(variant_ids))
            files.append({"dialogue_id": dialogue, "path": output.relative_to(stage).as_posix(),
                          "sha256": sha256(output), "context_rows": len(source), "edits": len(records)})
    if not files or not repeat_verified:
        raise ValueError("No audio variants passed the frozen feature preflight")
    totals = Counter(edit["variant_id"] for target in manifest["targets"] for edit in target["variants"])
    proof = {"dataset": dataset, "role": "validation", "test_inputs_opened": False,
             "source_manifest_sha256": sha256(path), "signed_validation_audio_sha256":
                 manifest["source_evidence"]["signed_audio_validation_sha256"],
             "feature_receipts": lane.proof, "target_utterances": len(manifest["targets"]),
             "passed_frontend_variants": dict(pass_counts), "attempted_variants": dict(totals),
             "frontend_exclusions_after_passing_signal_qc": dict(fail_counts),
             "maximum_clean_audio_feature_error": clean_error,
             "clean_canonical_wav_equals_original_source_descriptors_bitwise": True,
             "repeat_feature_run_bitwise": repeat_verified, "variant_context_files": len(files),
             "independent_unbatched_replays": audit_unbatched,
             "modified_context_pairs": sum(non_target_effects), "maximum_context_peers_changed": max(non_target_effects),
             "variants_with_changed_context_peers": sum(n > 0 for n in non_target_effects),
             "peer_context_pairs_with_change_above_1e_6": sum(non_target_tolerated_effects),
             "variants_with_peer_change_above_1e_6": sum(n > 0 for n in non_target_tolerated_effects),
             "raw_target_only_reextraction": True,
             "full_dialogue_bidirectional_context": dataset == "MELD"}
    index = stage / f"{dataset}_feature_index.json"
    write_json(index, {"dataset": dataset, "role": "validation", "test_inputs_opened": False,
                       "dimensions": lane.proof["dimensions"], "targets": manifest["targets"], "files": files,
                       "provenance": proof})
    proof["private_feature_index_sha256"] = sha256(index)
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / f"QC_{dataset}_FEATURE_RECEIPT.json", proof)
    print(f"{dataset}: verified {sum(pass_counts.values())} valid feature pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    verify_parent()
    stage = safe_stage(args.stage)
    if (stage / f"{args.dataset}_feature_index.json").exists():
        raise FileExistsError("Use a new stage to preserve the signed feature index")
    export(args.dataset, stage, args.reports, args.workers)


if __name__ == "__main__":
    main()
