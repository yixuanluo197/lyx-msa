"""Align LYX and published text to the same signed official audio/visual rows."""

import argparse
from collections import Counter
from hashlib import sha256 as value_digest
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from canonical_split.verify_split import (
    EXPECTED_COUNTS, FEATURES, check_partition, ordered_split_sha256,
    read_pickle_slots, read_verified_source,
)
from downstream_v2.data import _source_targets
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, REPO, ROLE, open_gate, read_json, sha256, write_json,
)
from extractor_reconstruction_v2.full_generation.training_inputs import (
    CLASS_COUNT, SPEAKER_WIDTH, SUPERVISION_INDEX, _labels,
)
from iemocap_denseface_reproduction.data import check_transcript
from unified_raw_feature_reconstruction.cosmic_stage1.export import process_text


RUNTIME = REPO / "features_reconstructed_v2/hybrid_text_20261204"
ALIGNED = RUNTIME / "aligned"
SOURCE_RUNTIME = REPO / "features_reconstructed_v2/full_generation"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"
COSMIC_MANIFEST = REPO / "unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"
COSMIC_MANIFEST_SHA = "0dfb4b8c3335cb8616a7be0445755691961b88f710a7ef63cf06e7092addba41"
ALIGNMENT_RECEIPT = "HYBRID_FEATURE_MANIFEST.json"
ALIGNMENT_SEAL = "HYBRID_FEATURE_MANIFEST.sha256"
ALIGNMENT_SCHEMA = "lyx_hybrid_text_official_av_v1"
ARMS = ("A", "B")
MODALITIES = ("text", "audio", "visual")
AUDIO_WIDTH = {"IEMOCAP": 1582, "MELD": 300}
TEXT_KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
RAW_SLOTS = (0, 1, 2, 4, 5, 6, 7, 8)


def hashed_text(text):
    return value_digest(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source(directory, spec, filename, slots):
    return read_verified_source(
        directory / filename, spec["source_files"][filename],
        lambda stream: read_pickle_slots(stream, slots),
    )


def canonical_specs():
    require(sha256(CANONICAL) == CANONICAL_SHA, "Frozen Canonical manifest changed")
    return read_json(CANONICAL)["datasets"]


def publish_arrays(dataset, directory, spec):
    raw_name, text_name, role_slots = FEATURES[dataset]
    first_layer = 2 if dataset == "IEMOCAP" else 3
    layers = tuple(range(first_layer, first_layer + 4))
    texts = first_layer + 4
    raw, raw_proof = source(directory, spec, raw_name, RAW_SLOTS)
    reference, text_proof = source(
        directory, spec, text_name, (0, 1, *layers, texts, *role_slots)
    )
    ids, speaker, _, audio, visual, sentences, pool, test = raw
    roberta_speakers, _, *rest = reference
    roles = dict(zip(ROLE, rest[-3:]))
    universe = set(ids)
    partition = check_partition(roles, universe, dataset)
    require(all(values == spec["splits"][role]["dialogue_ids"] for role, values in roles.items())
            and ordered_split_sha256(roles) == spec["ordered_split_sha256"]
            and set(pool) == set(roles["train"]) | set(roles["validation"])
            and set(test) == set(roles["test"])
            and all(set(values) == universe for values in (speaker, audio, visual, sentences, roberta_speakers, *rest[:-3])),
            f"{dataset}: official field coverage or role IDs drifted")
    picked = set(roles["train"])
    traversal = {"train": [key for key in pool if key in picked], "validation": roles["validation"], "test": list(test)}
    raw_proof["slots"] = dict(zip(
        ("utterance_ids", "speaker", "labels_tv_only", "audio", "visual", "sentence", "train_pool", "test"),
        RAW_SLOTS,
    ))
    text_proof["slots"] = {"speaker": 0, "labels_tv_only": 1, "layers": list(layers),
                           "sentence": texts, "roles": dict(zip(ROLE, role_slots))}
    return raw, reference, traversal, {raw_name: raw_proof, text_name: text_proof}, partition


def text_provenance(directory):
    require(sha256(COSMIC_MANIFEST) == COSMIC_MANIFEST_SHA, "Stage 1 text manifest does not match 7a87f7b")
    published = read_json(COSMIC_MANIFEST)
    accepted_path = directory.parent / "VERIFIED_TEXT_EXPORTS.json"
    require(sha256(accepted_path) == published["full_text_verification"]["sha256"],
            "Transferred Stage 1 evidence differs from 7a87f7b")
    accepted = read_json(accepted_path)
    require(accepted["test_labels_used"] is False and published["test_labels_used"] is False
            and accepted["canonical_manifest"]["sha256"] == CANONICAL_SHA, "Unapproved Stage 1 text provenance")
    for dataset in FEATURES:
        entry = published["datasets"][dataset]
        proof = accepted["datasets"][dataset]
        receipt_path = directory / dataset / "BOS_EXPORT_RECEIPT.json"
        digest = sha256(receipt_path)
        require(digest == proof["receipt"]["sha256"] == entry["text_export"]["receipt"]["sha256"],
                f"{dataset}: BOS receipt changed")
        receipt = read_json(receipt_path)
        require(receipt["dataset"] == dataset and receipt["canonical_sha256"] == CANONICAL_SHA
                and receipt["checkpoint_best_sha256"] == entry["checkpoints"]["best"]["sha256"]
                and receipt["execution"]["layers"] == [-1, -2, -3, -4] and receipt["test_labels_used"] is False,
                f"{dataset}: unexpected frozen text recipe")
    return published


def load_text(path, expected, rows):
    digest = sha256(path)
    require(digest == expected["sha256"], f"Stage 1 text shard SHA-256 changed: {path}")
    with np.load(path, allow_pickle=False) as stream:
        names = {*TEXT_KEYS, "utterance_index", "features", "valid", "missing_reason", "label_mask",
                 "text_source_sha256", "raw_text_sha256", "processed_text_sha256"}
        require(set(stream.files) == names, f"Unexpected fields in Stage 1 text: {path}")
        arrays = {name: stream[name] for name in names}
    features = arrays["features"]
    require(features.shape == (len(rows), 4, 1024) and features.dtype == np.float32 and np.isfinite(features).all()
            and arrays["valid"].dtype == np.bool_ and arrays["valid"].all()
            and arrays["label_mask"].dtype == np.bool_ and not np.any(arrays["missing_reason"] != ""),
            f"Invalid Stage 1 text values or masks: {path}")
    for name in (*TEXT_KEYS, "utterance_index", "label_mask", "text_source_sha256"):
        require(arrays[name].tolist() == [row[name] for row in rows], f"{path}: {name} drifted")
    dataset = rows[0]["dataset"]
    require(arrays["raw_text_sha256"].tolist() == [hashed_text(row["text"]) for row in rows]
            and arrays["processed_text_sha256"].tolist() == [hashed_text(process_text(dataset, row["text"])) for row in rows],
            f"{path}: Stage 1 features refer to different raw/processed text")
    keys = list(zip(*(arrays[field].tolist() for field in TEXT_KEYS)))
    require(len(set(keys)) == len(rows), f"{path}: duplicate Stage 1 text key")
    return arrays, {key: i for i, key in enumerate(keys)}


def checked_speakers(dataset, dialogue, ordered, raw, reference):
    released = list(raw)
    require(np.array_equal(np.asarray(released), np.asarray(reference)),
            f"{dataset}/{dialogue}: official raw and RoBERTa speaker rows differ")
    width = SPEAKER_WIDTH[dataset]
    tensor = (np.eye(width, dtype=np.float32)[[0 if value == "M" else 1 for value in released]]
              if dataset == "IEMOCAP" else np.asarray(released, dtype=np.float32))
    require(tensor.shape == (len(ordered), width) and np.isin(tensor, (0, 1)).all()
            and np.array_equal(tensor.sum(axis=1), np.ones(len(ordered)))
            and tensor.argmax(axis=1).tolist() == [row["speaker_index"] for row in ordered]
            and (dataset != "IEMOCAP" or released == [row["speaker"] for row in ordered]),
            f"{dataset}/{dialogue}: signed speaker identity disagrees with official cache")
    return tensor


def checked_features(dataset, dialogue, n, audio, visual, reference):
    result = {"audio": np.asarray(audio), "visual": np.stack(visual),
              "official_text": np.stack([np.stack(layer) for layer in reference], axis=1)}
    for name, shape in (("audio", (n, AUDIO_WIDTH[dataset])), ("visual", (n, 342)), ("official_text", (n, 4, 1024))):
        value = result[name]
        allowed_dtypes = (np.float32, np.float64) if name == "visual" else (np.float32,)
        require(value.shape == shape and value.dtype in allowed_dtypes and np.isfinite(value).all()
                and np.array_equal(value, value.astype(np.float32, copy=False)),
                f"{dataset}/{dialogue}: unapproved {name} shape, dtype or release-loader cast")
    return result


def align_role(dataset, role, rows, order, raw, reference, text, text_keys, expected_targets):
    ids, speakers, labels, audio, visual, sentences, _, _ = raw
    ref_speakers, ref_labels, *rest = reference
    layers, ref_sentence = rest[:4], rest[4]
    dialogues = {key: list(group) for key, group in groupby(rows, key=lambda row: row["dialogue_id"])}
    require(set(dialogues) == set(order), f"{dataset}/{role}: source traversal has different dialogues")
    columns = {name: [] for name in ("speakers", "audio", "visual", "official_text")}
    keys, ordered_rows = [], []
    canonical_labels, cache_labels = [], []
    duplicate_sentence_roles = nonchronological = moved_dialogues = moved_rows = exact_signed_text = 0
    for dialogue in order:
        signed = dialogues[dialogue]
        utterances = list(ids[dialogue])
        keyed = {row["utterance_id"]: row for row in signed}
        require(len(utterances) == len(set(utterances)) == len(keyed) and set(utterances) == set(keyed),
                f"{dataset}/{dialogue}: cache and signed utterance IDs differ")
        ordered = [keyed[utterance] for utterance in utterances]
        n = len(ordered)
        require([row["source_utterance_index"] for row in ordered] == list(range(n)),
                f"{dataset}/{dialogue}: cache and signed Source Utterance Index differ")
        columns["speakers"].append(checked_speakers(dataset, dialogue, ordered, speakers[dialogue], ref_speakers[dialogue]))
        release_text = list(sentences[dialogue])
        require(len(release_text) == n and release_text == list(ref_sentence[dialogue]),
                f"{dataset}/{dialogue}: cache and official RoBERTa sentence order differ")
        values = checked_features(dataset, dialogue, n, audio[dialogue], visual[dialogue],
                                  [lane[dialogue] for lane in layers])
        for name, value in values.items():
            columns[name].append(value)
        if dataset == "IEMOCAP":
            check_transcript(dialogue, signed, utterances)
        if expected_targets is not None:
            cache = np.asarray(labels[dialogue]).tolist()
            truth = [expected_targets[dialogue, utterance] for utterance in utterances]
            require(len(cache) == n and cache == np.asarray(ref_labels[dialogue]).tolist()
                    and all(type(label) is int and 0 <= label < CLASS_COUNT[dataset] for label in cache)
                    and all(label == (0 if target < 0 else target) for target, label in zip(truth, cache)),
                    f"{dataset}/{dialogue}: label/signed cache order differs")
            cache_labels.extend(cache)
            canonical_labels.extend(truth)
        keys.extend((dialogue, utterance, i) for i, utterance in enumerate(utterances))
        ordered_rows.extend(ordered)
        changed = sum(i != row["utterance_index"] for i, row in enumerate(ordered))
        moved_rows += changed
        moved_dialogues += int(changed > 0)
        exact_signed_text += sum(row["text"] == sentence for row, sentence in zip(ordered, release_text))
        pairs = list(zip([row["speaker_index"] for row in ordered], release_text))
        duplicate_sentence_roles += len(pairs) - len(set(pairs))
        starts = [row["utterance_start_seconds"] for row in ordered]
        nonchronological += sum(left > right for left, right in zip(starts, starts[1:]))
    require(set(keys) == set(text_keys) and len(keys) == len(set(keys)), f"{dataset}/{role}: five-field join differs")
    indices = np.asarray([text_keys[key] for key in keys], dtype=np.int64)
    source_visual_dtypes = Counter(value.dtype.name for value in columns["visual"])
    features = {name: np.concatenate(blocks) for name, blocks in columns.items()}
    features["lyx_text"] = text["features"][indices]
    require(np.array_equal(features["lyx_text"][np.argsort(indices)].view(np.uint8), text["features"].view(np.uint8)),
            f"{dataset}/{role}: alignment did not preserve LYX text bytes")
    arrays = {
        **features,
        **{field: np.asarray([row[field] for row in ordered_rows]) for field in TEXT_KEYS},
        "canonical_utterance_index": np.asarray([row["utterance_index"] for row in ordered_rows], dtype=np.int64),
        "timestamps": np.asarray([[row["utterance_start_seconds"], row["utterance_end_seconds"]] for row in ordered_rows]),
        "text_source_sha256": text["text_source_sha256"][indices],
        "raw_text_sha256": text["raw_text_sha256"][indices],
        "processed_text_sha256": text["processed_text_sha256"][indices],
    }
    all_zero = {}
    for name in ("audio", "visual", "official_text", "lyx_text"):
        zero = (features[name].reshape(len(keys), -1) == 0).all(axis=1)
        arrays[f"{name}_valid"] = ~zero
        all_zero[name] = int(zero.sum())
    if expected_targets is not None:
        arrays["cache_labels"] = np.asarray(cache_labels, dtype=np.int64)
        arrays["masked_labels"] = np.asarray(canonical_labels, dtype=np.int64)
    stats = {
        "dialogues": len(order), "utterances": len(keys), "dialogue_ids": order,
        "key_columns": ["dataset", "split", *TEXT_KEYS],
        "keys_and_speakers_verified": len(keys), "published_raw_roberta_sentence_order_checks": len(keys),
        "published_sentence_exactly_equal_to_signed_raw": exact_signed_text,
        "duplicate_published_text_speaker_occurrences_beyond_first": duplicate_sentence_roles,
        "ordered_identity_sha256": ordered_split_sha256([[dataset, role, *key] for key in keys]),
        "different_dialogue_positions_vs_canonical": sum(left != right for left, right in zip(order, dialogues)),
        "source_order_different_dialogues": moved_dialogues, "source_order_moved_rows": moved_rows,
        "row_positions_moved_from_lyx_shard": int(np.count_nonzero(indices != np.arange(len(keys)))),
        "nonmonotonic_source_time_steps": nonchronological, "all_zero_vectors": all_zero,
        "shapes": {key: list(value.shape) for key, value in features.items()},
        "dtypes": {key: value.dtype.name for key, value in features.items()},
        "official_visual_source_dtype_by_dialogue_count": dict(source_visual_dtypes),
        "cache_supervised_rows": len(cache_labels) if expected_targets is not None else None,
        "raw_supervised_rows": sum(label >= 0 for label in canonical_labels) if expected_targets is not None else None,
        "test_target_values_indexed": False, "numeric_values_preserved": True,
    }
    return arrays, stats


def recover(feature_dir, text_dir, output, runtime=SOURCE_RUNTIME):
    """Materialize both feature-source arms with one copy of all shared fields."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Aligned outputs already exist: {output}")
    specs = canonical_specs()
    preflight, groups = open_gate(runtime)
    manifest = text_provenance(text_dir)
    require(manifest["datasets"]["IEMOCAP"]["text_export"]["input_sha256"]["V2/inference_inputs.jsonl"]
            == preflight["inference_input_sha256"], "Stage 1 and downstream signed text indexes differ")
    receipt = {
        "schema": ALIGNMENT_SCHEMA, "canonical_sha256": CANONICAL_SHA,
        "text_origin_commit": "7a87f7b", "official_protocol_commit": "901e1dd",
        "builder_sha256": sha256(__file__), "cosmic_checkpoint_manifest_sha256": COSMIC_MANIFEST_SHA,
        "inference_input_sha256": preflight["inference_input_sha256"],
        "supervision_source_sha256": preflight["train_validation_supervision_source_sha256"],
        "test_labels_indexed": False, "datasets": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="hybrid_alignment_", dir=output.parent) as temporary:
        staged = Path(temporary) / "aligned"
        staged.mkdir()
        for dataset, spec in specs.items():
            raw, reference, traversal, sources, partition = publish_arrays(dataset, feature_dir, spec)
            directory = staged / dataset
            directory.mkdir()
            text_evidence = manifest["datasets"][dataset]
            entry = {"sources": sources, "partition": partition, "roles": {},
                     "text_checkpoint_sha256": text_evidence["checkpoints"]["best"]["sha256"],
                     "text_export_receipt_sha256": text_evidence["text_export"]["receipt"]["sha256"],
                     "canonical_ordered_split_sha256": spec["ordered_split_sha256"],
                     "official_traversal_sha256": ordered_split_sha256(traversal)}
            receipt["datasets"][dataset] = entry
            for role in ROLE:
                rows = groups[dataset, role]
                text_proof = text_evidence["text_export"]["roles"][role]
                text, identities = load_text(text_dir / dataset / f"{role}.npz", text_proof, rows)
                target = None
                if role != "test":
                    labels = _labels(SUPERVISION_INDEX, dataset, role, rows, receipt["supervision_source_sha256"])
                    target = {(row["dialogue_id"], row["utterance_id"]): int(label) for row, label in zip(rows, labels)}
                arrays, stats = align_role(dataset, role, rows, traversal[role], raw, reference, text, identities, target)
                require((stats["dialogues"], stats["utterances"]) == EXPECTED_COUNTS[dataset][role],
                        f"{dataset}/{role}: canonical counts drifted")
                target_path = directory / f"{role}.npz"
                np.savez(target_path, **arrays)
                with np.load(target_path, allow_pickle=False) as saved:
                    require(set(saved.files) == set(arrays) and all(
                        saved[key].dtype == value.dtype and np.array_equal(saved[key], value)
                        for key, value in arrays.items()), f"{dataset}/{role}: NPZ roundtrip changed values")
                entry["roles"][role] = {"path": target_path.relative_to(staged).as_posix(), "sha256": sha256(target_path),
                                        "text_source_shard_sha256": text_proof["sha256"], **stats}
                print(f"{dataset}/{role}: {stats['utterances']} rows checked ({stats['row_positions_moved_from_lyx_shard']} reindexed)",
                      flush=True)
        manifest_path = staged / ALIGNMENT_RECEIPT
        write_json(manifest_path, receipt)
        (staged / ALIGNMENT_SEAL).write_text(sha256(manifest_path) + "\n", encoding="ascii")
        staged.rename(output)
    return receipt


def read_alignment(aligned=ALIGNED):
    path = Path(aligned) / ALIGNMENT_RECEIPT
    digest = sha256(path)
    require(digest == (path.parent / ALIGNMENT_SEAL).read_text(encoding="ascii").strip(),
            "Hybrid feature manifest SHA-256 changed")
    published = Path(__file__).with_name(ALIGNMENT_RECEIPT)
    if published.exists():
        require(digest == sha256(published), "Hybrid feature manifest differs from the registered repository copy")
    record = read_json(path)
    require(record["schema"] == ALIGNMENT_SCHEMA and record["canonical_sha256"] == CANONICAL_SHA
            and record["cosmic_checkpoint_manifest_sha256"] == COSMIC_MANIFEST_SHA and record["test_labels_indexed"] is False
            and set(record["datasets"]) == set(FEATURES)
            and all(set(dataset["roles"]) == set(ROLE) for dataset in record["datasets"].values()),
            "Hybrid feature manifest has unexpected provenance")
    return record


def load_arrays(dataset, role, aligned, record, columns=None):
    evidence = record["datasets"][dataset]["roles"][role]
    path = Path(aligned) / evidence["path"]
    require(sha256(path) == evidence["sha256"], f"{dataset}/{role}: aligned shard SHA-256 changed")
    with np.load(path, allow_pickle=False) as stream:
        require(role != "test" or not {"cache_labels", "masked_labels"}.intersection(stream.files),
                "A Test label unexpectedly entered the feature shard")
        result = {name: stream[name] for name in (stream.files if columns is None else columns)}
    return result


def prepare(role, arm, dataset, *, aligned=ALIGNED, validation_common=False):
    """Load either text source without reordering the official audiovisual inputs."""
    require(role in ROLE and arm in ARMS and dataset in FEATURES, "Unregistered hybrid feature-source arm")
    record = read_alignment(aligned)
    evidence = record["datasets"][dataset]
    text_key = "official_text" if arm == "A" else "lyx_text"
    names = {*TEXT_KEYS, "canonical_utterance_index", "timestamps", "speakers",
             text_key, f"{text_key}_valid", "audio", "audio_valid", "visual", "visual_valid", "text_source_sha256"}
    label_key = "masked_labels" if role == "validation" and validation_common else "cache_labels"
    if role != "test":
        names.add(label_key)
    data = load_arrays(dataset, role, aligned, record, columns=names)
    expected = evidence["roles"][role]
    features = {"text": text_key, "audio": "audio", "visual": "visual"}
    raw_name, text_name, _ = FEATURES[dataset]
    source_hashes = {"audio": evidence["sources"][raw_name]["actual_sha256"],
                     "visual": evidence["sources"][raw_name]["actual_sha256"],
                     "text": (evidence["sources"][text_name]["actual_sha256"] if arm == "A"
                              else expected["text_source_shard_sha256"])}
    output = []
    count = 0
    for dialogue, rows in groupby(data["dialogue_id"].tolist()):
        size = sum(1 for _ in rows)
        current = slice(count, count + size)
        require(np.array_equal(data["source_utterance_index"][current], np.arange(size)),
                f"{dataset}/{role}/{dialogue}: non-contiguous release row indices")
        tensors = {mode: torch.from_numpy(data[key][current].astype(np.float32, copy=False)) for mode, key in features.items()}
        valid = {mode: torch.from_numpy(data[f"{key}_valid"][current]) for mode, key in features.items()}
        missing = {mode: np.where(values.numpy(), "", "released_all_zero_vector") for mode, values in valid.items()}
        item = {
            "dataset": dataset, "split": role, "dialogue_id": dialogue,
            "utterance_ids": data["utterance_id"][current].tolist(),
            "utterance_indices": data["source_utterance_index"][current],
            "canonical_utterance_indices": data["canonical_utterance_index"][current],
            "utterance_time_seconds": data["timestamps"][current],
            "speakers": torch.from_numpy(data["speakers"][current]),
            "features": tensors, "valid": valid, "missing_reason": missing,
            "input_sha256": {mode: np.full(size, digest, dtype="U64") for mode, digest in source_hashes.items()},
            "label_mask": torch.zeros(size, dtype=torch.bool),
        }
        if role != "test":
            item["labels"] = torch.from_numpy(data[label_key][current])
            item["label_mask"] = item["labels"] >= 0
        output.append(item)
        count += size
    require([item["dialogue_id"] for item in output] == expected["dialogue_ids"] and count == expected["utterances"],
            f"{dataset}/{role}: official release traversal or row count changed")
    return output


def test_targets(dataset, feature_dir, *, aligned=ALIGNED, verify_lock, runtime=SOURCE_RUNTIME):
    """Load Test targets after the task's completed checkpoint-selection lock is verified."""
    require(verify_lock() is True, "A complete experiment selection lock is required before Test targets")
    record = read_alignment(aligned)
    data = load_arrays(dataset, "test", aligned, record, columns=TEXT_KEYS)
    _, groups = open_gate(runtime)
    by_key = {tuple(row[key] for key in TEXT_KEYS): row for row in groups[dataset, "test"]}
    keys = list(zip(*(data[key].tolist() for key in TEXT_KEYS)))
    require(set(keys) == set(by_key) and len(keys) == len(by_key),
            f"{dataset}: locked Test keys differ from signed canonical membership")
    raw_name, text_name, _ = FEATURES[dataset]
    spec = canonical_specs()[dataset]
    (ids, published), raw_proof = source(Path(feature_dir), spec, raw_name, (0, 2))
    (roberta_targets,), text_proof = source(Path(feature_dir), spec, text_name, (1,))
    cache = [published[dialogue][index] for dialogue, utterance, index in keys if ids[dialogue][index] == utterance]
    require(len(cache) == len(keys) and all(
        type(value) is int and 0 <= value < CLASS_COUNT[dataset]
        and value == roberta_targets[dialogue][index]
        for (dialogue, _, index), value in zip(keys, cache)), f"{dataset}: official Test cache labels or rows differ")
    raw, annotations = _source_targets([by_key[key] for key in keys], dataset)
    require(all((0 if target < 0 else target) == label for target, label in zip(raw, cache)),
            f"{dataset}: Test cache and raw known labels disagree")
    return {"utterance_keys": keys, "cache": cache, "masked": raw,
            "annotation_sha256": annotations, "official_target_archive_sha256":
            {raw_name: raw_proof["actual_sha256"], text_name: text_proof["actual_sha256"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--text-dir", type=Path, default=RUNTIME / "text")
    parser.add_argument("--output", type=Path, default=ALIGNED)
    parser.add_argument("--publish-manifest", type=Path)
    args = parser.parse_args()
    recover(args.feature_dir, args.text_dir, args.output)
    if args.publish_manifest:
        with args.publish_manifest.open("xb") as stream:
            stream.write((args.output / ALIGNMENT_RECEIPT).read_bytes())
    print(args.output / ALIGNMENT_RECEIPT, sha256(args.output / ALIGNMENT_RECEIPT), flush=True)


if __name__ == "__main__":
    main()
