"""Recover official IEMOCAP feature lanes in published traversal order."""
import argparse
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from canonical_split.verify_split import (
    check_partition, ordered_split_sha256, read_pickle_slots, read_verified_source,
)
from downstream_v2.data import _source_targets
from downstream_v2.run import FEATURES, REPO
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, ROLE, open_gate, read_json, sha256, write_json,
)
from extractor_reconstruction_v2.full_generation.training_inputs import SUPERVISION_INDEX, _labels
from iemocap_denseface_reproduction.data import check_transcript


DATASET = "IEMOCAP"
ALIGNED = REPO / "features_reconstructed_v2/official_iemocap_20261203/aligned"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
ALIGNMENT_RECEIPT = "ALIGNMENT_RECEIPT.json"
ALIGNMENT_SEAL = "ALIGNMENT_RECEIPT.sha256"
RAW = "IEMOCAP_features.pkl"
ROBERTA = "iemocap_features_roberta.pkl"
LABEL_POLICIES = ("cache", "masked")
MODALITIES = ("text", "audio", "visual")
DIMS = {"text": (4, 1024), "audio": (1582,), "visual": (342,)}
DTYPES = {"text": np.dtype("float32"), "audio": np.dtype("float32"), "visual": np.dtype("float64")}


def _spec():
    if sha256(CANONICAL) != CANONICAL_SHA:
        raise ValueError("Frozen Canonical manifest SHA-256 changed")
    return read_json(CANONICAL)["datasets"][DATASET]


def _source(directory, spec, filename, slots):
    return read_verified_source(
        directory / filename, spec["source_files"][filename],
        lambda stream: read_pickle_slots(stream, slots),
    )


def _published(directory, spec):
    raw, proof = _source(directory, spec, RAW, (0, 1, 2, 4, 5, 6, 7, 8))
    roberta, text_proof = _source(directory, spec, ROBERTA, tuple(range(10)))
    ids, speakers, _, audio, visual, sentences, train, test = raw
    roles = dict(zip(ROLE, (roberta[7], roberta[9], roberta[8])))
    universe = set(ids)
    partition = check_partition(roles, universe, DATASET)
    if (any(not isinstance(values, list) or values != spec["splits"][role]["dialogue_ids"]
            for role, values in roles.items())
            or ordered_split_sha256(roles) != spec["ordered_split_sha256"]
            or len(train) != 120 or len(test) != 31 or set(train) != set(roles["train"]) | set(roles["validation"])
            or set(test) != set(roles["test"])
            or any(set(values) != universe for values in (speakers, audio, visual, sentences, *roberta[:7]))):
        raise ValueError("Published ordered role lists, source dialogue keys, or raw train/test membership drift")
    selected_train = set(roles["train"])
    order = {"train": [key for key in train if key in selected_train],
             "validation": roles["validation"], "test": test}
    proof["slots"] = {"utterance_id": 0, "speaker": 1, "labels_tv_only": 2,
                      "audio": 4, "visual": 5, "sentence": 6, "train_pool": 7, "test": 8}
    text_proof["slots"] = {"speaker": 0, "labels_tv_only": 1, "layers": [2, 3, 4, 5],
                           "sentence": 6, "train": 7, "validation": 9, "test": 8}
    return raw, roberta, order, {RAW: proof, ROBERTA: text_proof}, partition


def _role_array(role, source_order, signed_rows, raw, roberta, signed_targets):
    ids, speakers, labels, audio, visual, sentences, _, _ = raw
    line_by_dialogue = {key: list(group) for key, group in groupby(signed_rows, key=lambda row: row["dialogue_id"])}
    if len(line_by_dialogue) != len(source_order) or set(source_order) != set(line_by_dialogue):
        raise ValueError(f"Published traversal differs from Canonical role membership: {role}")
    per_modality = {key: [] for key in MODALITIES}
    keys, source_positions, canonical_positions, talkers, timestamps, digests = [], [], [], [], [], []
    released_targets, raw_targets = [], []
    reordered_dialogues = moved_rows = nonchronological = duplicate_text_speaker_rows = 0
    for dialogue in source_order:
        rows = line_by_dialogue[dialogue]
        utterances = list(ids[dialogue])
        keyed = {row["utterance_id"]: row for row in rows}
        if len(set(utterances)) != len(rows) or set(utterances) != set(keyed):
            raise ValueError(f"Published raw utterance identity mismatch for {dialogue}")
        ordered = [keyed[utterance] for utterance in utterances]
        if [row["source_utterance_index"] for row in ordered] != list(range(len(ordered))):
            raise ValueError(f"Published source index differs from signed index: {dialogue}")
        raw_speakers, raw_sentences = list(speakers[dialogue]), list(sentences[dialogue])
        if (raw_speakers != [row["speaker"] for row in ordered]
                or raw_speakers != list(roberta[0][dialogue])
                or raw_sentences != list(roberta[6][dialogue])
                or len(raw_sentences) != len(ordered)):
            raise ValueError(f"Published raw and RoBERTa row-order metadata differs for {dialogue}")
        transcript_sha = check_transcript(dialogue, rows, utterances)
        pairs = list(zip(raw_speakers, raw_sentences))
        duplicate_text_speaker_rows += len(pairs) - len(set(pairs))
        local_targets = None
        if signed_targets is not None:
            # Only Train/Validation IDs enter either archive label namespace before authorization.
            local_targets = list(labels[dialogue])
            raw_role_targets = [signed_targets[dialogue, utterance] for utterance in utterances]
            if (local_targets != list(roberta[1][dialogue]) or len(local_targets) != len(ordered)
                    or any(type(value) is not int or value not in range(6) for value in local_targets)
                    or any(cache != (0 if target == -1 else target)
                           for cache, target in zip(local_targets, raw_role_targets))):
                raise ValueError(f"Released/raw target comparison failed for {dialogue}")
            released_targets.extend(local_targets)
            raw_targets.extend(raw_role_targets)
        features = {
            "text": np.stack([np.stack(roberta[slot][dialogue]) for slot in range(2, 6)], axis=1),
            "audio": np.asarray(audio[dialogue]),
            "visual": np.stack(visual[dialogue]),
        }
        for key, value in features.items():
            if value.dtype != DTYPES[key] or value.shape != (len(ordered), *DIMS[key]) or not np.isfinite(value).all():
                raise ValueError(f"Unexpected published {key} dtype/shape/value for {dialogue}")
            if value.dtype != np.float32 and not np.array_equal(value, value.astype(np.float32)):
                raise ValueError("Published FloatTensor cast would change official numeric values")
            per_modality[key].append(value)
        pairs = [(row["utterance_start_seconds"], row["utterance_end_seconds"]) for row in ordered]
        nonchronological += sum(next_row[0] < prev_row[0] for prev_row, next_row in zip(pairs, pairs[1:]))
        moves = sum(i != row["utterance_index"] for i, row in enumerate(ordered))
        reordered_dialogues += bool(moves)
        moved_rows += moves
        keys.extend(zip([dialogue] * len(utterances), utterances))
        source_positions.extend(range(len(utterances)))
        canonical_positions.extend(row["utterance_index"] for row in ordered)
        talkers.extend(0 if speaker == "M" else 1 for speaker in raw_speakers)
        timestamps.extend(pairs)
        digests.extend([transcript_sha] * len(utterances))
    features = {key: np.concatenate(blocks, axis=0) for key, blocks in per_modality.items()}
    result = {"dialogue_id": np.array([a for a, _ in keys]), "utterance_id": np.array([b for _, b in keys]),
              "source_utterance_index": np.array(source_positions), "canonical_utterance_index": np.array(canonical_positions),
              "speaker_index": np.array(talkers, dtype=np.int8), "timestamps": np.array(timestamps),
              "transcript_sha256": np.array(digests), **features}
    result["visual_valid"] = (features["visual"] != 0).any(axis=-1)
    zero = {key: int((value.reshape(len(keys), -1) == 0).all(axis=1).sum()) for key, value in features.items()}
    if zero["text"] or zero["audio"]:
        raise ValueError("Unexpected all-zero text/audio observation in the released archive")
    if signed_targets is not None:
        result.update(cache_labels=np.array(released_targets, dtype=np.int8), masked_labels=np.array(raw_targets, dtype=np.int8))
    sizes = [len(ids[dialogue]) for dialogue in source_order]
    batches = [sizes[i:i + 16] for i in range(0, len(sizes), 16)]
    stats = {
        "dialogues": len(source_order), "utterances": len(keys), "dialogue_ids": source_order,
        "official_identity_row_checks": len(keys), "roberta_raw_speaker_sentence_order_matches": len(keys),
        "duplicate_roberta_speaker_sentence_occurrences_beyond_first": duplicate_text_speaker_rows,
        "raw_label_known": sum(target >= 0 for target in raw_targets) if signed_targets is not None else None,
        "cache_label_known": len(released_targets) if signed_targets is not None else None,
        "visual_zero": zero["visual"], "all_zero_by_modality": zero,
        "released_dtypes": {key: value.dtype.name for key, value in features.items()},
        "native_shapes": {key: list(value.shape) for key, value in features.items()},
        "official_float32_cast_preserves_all_numeric_values": True,
        "different_dialogue_positions_vs_canonical": sum(
            left != right for left, right in zip(source_order, line_by_dialogue)),
        "source_order_different_dialogues": reordered_dialogues, "source_order_moved_rows": moved_rows,
        "official_sequence_negative_timestamp_steps": nonchronological,
        "batches": [{"dialogues": len(group), "utterances": sum(group), "padded_utterances": len(group)*max(group)-sum(group)}
                    for group in batches],
    }
    return result, stats


def recover(feature_dir, output, runtime=FEATURES):
    """Verify, project and seal native source arrays. Test shards contain only inputs."""
    feature_dir, output = Path(feature_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Official features already aligned: {output}")
    spec = _spec()
    gate, groups = open_gate(runtime)
    raw, roberta, order, sources, partition = _published(feature_dir, spec)
    receipt = {"schema": "official_iemocap_three_modality_v1", "dataset": DATASET,
               "canonical_sha256": CANONICAL_SHA, "feature_manifest_sha256": None,
               "inference_input_sha256": gate["inference_input_sha256"],
               "supervision_source_sha256": gate["train_validation_supervision_source_sha256"],
               "recovery_source_sha256": sha256(__file__), "sources": sources, "partition": partition,
               "ordered_release_splits_sha256": spec["ordered_split_sha256"],
               "traversal_order_sha256": ordered_split_sha256(order),
               "release_split_lists_exactly_equal_canonical": True,
               "test_target_fields_indexed": False, "roles": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="official_utterance_alignment_", dir=output.parent) as temporary:
        staged = Path(temporary) / "aligned"
        staged.mkdir()
        for role in ROLE:
            group = groups[DATASET, role]
            signed_targets = None
            if role != "test":
                targets = _labels(SUPERVISION_INDEX, DATASET, role, group, gate["train_validation_supervision_source_sha256"])
                signed_targets = {(row["dialogue_id"], row["utterance_id"]): int(target) for row, target in zip(group, targets)}
            arrays, stats = _role_array(role, order[role], group, raw, roberta, signed_targets)
            path = staged / f"{role}.npz"
            np.savez(path, **arrays)
            with np.load(path, allow_pickle=False) as check:
                for key in MODALITIES:
                    value = arrays[key]
                    restored = check[key]
                    if restored.dtype != value.dtype or not np.array_equal(restored.view(np.uint8), value.view(np.uint8)):
                        raise ValueError(f"Native source values changed on storage: {role}/{key}")
            stats["official_storage_roundtrip_bitwise_equal"] = True
            receipt["roles"][role] = {**stats, "sha256": sha256(path)}
        target = staged / ALIGNMENT_RECEIPT
        write_json(target, receipt)
        (staged / ALIGNMENT_SEAL).write_text(sha256(target) + "\n", encoding="ascii")
        staged.rename(output)
    return receipt


def read_alignment(aligned=ALIGNED):
    path = Path(aligned) / ALIGNMENT_RECEIPT
    if sha256(path) != (path.parent / ALIGNMENT_SEAL).read_text(encoding="ascii").strip():
        raise ValueError("Official feature alignment receipt SHA-256 changed")
    record = read_json(path)
    if (record["schema"] != "official_iemocap_three_modality_v1" or record["dataset"] != DATASET
            or record["canonical_sha256"] != CANONICAL_SHA or record["test_target_fields_indexed"] is not False
            or set(record["roles"]) != set(ROLE)):
        raise ValueError("Official feature alignment provenance differs")
    return record


def _read_arrays(role, aligned, receipt):
    path = Path(aligned) / f"{role}.npz"
    if sha256(path) != receipt["roles"][role]["sha256"]:
        raise ValueError(f"Official aligned shard SHA-256 changed: {role}")
    with np.load(path, allow_pickle=False) as stream:
        data = {key: stream[key] for key in stream.files}
    if role == "test" and {"cache_labels", "masked_labels"}.intersection(data):
        raise ValueError("Test feature shard must be label-free")
    return data


def prepare(role, labels, *, aligned=ALIGNED, validation_common=True):
    """Materialize source-order V2 collate-compatible inputs for one label policy."""
    if role not in ROLE or labels not in LABEL_POLICIES:
        raise ValueError("Unknown IEMOCAP role or label policy")
    record = read_alignment(aligned)
    data = _read_arrays(role, aligned, record)
    if role == "test":
        targets = None
    elif role == "validation" and validation_common:
        targets = data["masked_labels"]
    else:
        targets = data[f"{labels}_labels"]
    lengths = [len(list(group)) for _, group in groupby(data["dialogue_id"])]
    if list(dict.fromkeys(data["dialogue_id"])) != record["roles"][role]["dialogue_ids"]:
        raise ValueError(f"Unexpected official traversal order: {role}")
    results, offset = [], 0
    for length in lengths:
        current = slice(offset, offset + length)
        valid = {key: np.ones(length, dtype=np.bool_) for key in MODALITIES}
        valid["visual"] = data["visual_valid"][current].copy()
        observations = {key: torch.from_numpy(data[key][current].astype(np.float32)) for key in MODALITIES}
        source = {key: np.full(length, record["sources"][ROBERTA if key == "text" else RAW]["actual_sha256"], dtype="U64")
                  for key in MODALITIES}
        missing = {key: np.full(length, "", dtype="U24") for key in MODALITIES}
        missing["visual"][~valid["visual"]] = "released_all_zero_vector"
        item = {"dataset": DATASET, "split": role, "dialogue_id": str(data["dialogue_id"][offset]),
                "utterance_ids": data["utterance_id"][current].tolist(),
                "utterance_indices": data["source_utterance_index"][current],
                "canonical_utterance_indices": data["canonical_utterance_index"][current],
                "utterance_time_seconds": data["timestamps"][current],
                "speakers": torch.from_numpy(np.eye(2, dtype=np.float32)[data["speaker_index"][current]]),
                "features": observations, "valid": {key: torch.from_numpy(value) for key, value in valid.items()},
                "missing_reason": missing, "input_sha256": source,
                "label_mask": torch.zeros(length, dtype=torch.bool)}
        if targets is not None:
            item["labels"] = torch.from_numpy(targets[current].astype(np.int64))
            item["label_mask"] = item["labels"] >= 0
        results.append(item)
        offset += length
    if len(results) != record["roles"][role]["dialogues"] or offset != record["roles"][role]["utterances"]:
        raise ValueError(f"Prepared role differs from the signed denominator: {role}")
    return results


def test_targets(feature_dir, *, aligned=ALIGNED, verify_lock, runtime=FEATURES):
    """Read local official and raw Test targets only after the caller verifies the final lock."""
    if verify_lock() is False:
        raise ValueError("Final Checkpoint lock is invalid")
    record = read_alignment(aligned)
    data = _read_arrays("test", aligned, record)
    _, groups = open_gate(runtime)
    canonical = groups[DATASET, "test"]
    keys = list(zip(data["dialogue_id"].tolist(), data["utterance_id"].tolist(),
                    data["source_utterance_index"].tolist()))
    by_key = {(row["dialogue_id"], row["utterance_id"]): row for row in canonical}
    ordered = [by_key[dialogue, utterance] for dialogue, utterance, _ in keys]
    if len(ordered) != len(by_key) or len(set(keys)) != len(ordered):
        raise ValueError("Final Test utterance membership differs from the signed index")
    (ids, published), _ = _source(Path(feature_dir), _spec(), RAW, (0, 2))
    cache = [published[d][i] for d, u, i in keys if ids[d][i] == u]
    if len(cache) != len(keys) or any(type(value) is not int or value not in range(6) for value in cache):
        raise ValueError("Authorized official Test labels do not match the released identities")
    masked, annotation_sha256 = _source_targets(ordered, DATASET)
    if any(target >= 0 and stored != target for target, stored in zip(masked, cache)):
        raise ValueError("Authorized Test cache labels disagree with known source targets")
    return {"utterance_keys": keys, "cache": cache, "masked": masked, "annotation_sha256": annotation_sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path, default=ALIGNED)
    parser.add_argument("--runtime", type=Path, default=FEATURES)
    args = parser.parse_args()
    receipt = recover(args.feature_dir, args.output, args.runtime)
    for role, row in receipt["roles"].items():
        print(role, row["dialogues"], row["utterances"], row["visual_zero"], row["sha256"], flush=True)
    print(sha256(args.output / ALIGNMENT_RECEIPT), flush=True)


if __name__ == "__main__":
    main()
