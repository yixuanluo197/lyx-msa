"""Verify the frozen LYX dialogue splits without starting an experiment."""

import argparse
import csv
import hashlib
import io
import json
import pickle
from itertools import combinations
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
MANIFEST_FILE = DIRECTORY / "canonical_split_manifest.json"
VERIFICATION_FILE = DIRECTORY / "split_verification.json"
DEFAULT_FEATURE_DIR = DIRECTORY.parent / "data"
PROTOCOL_ID = "lyx-canonical-dialogue-split-v1"
ROLES = ("train", "validation", "test")
EXPECTED_COUNTS = {
    "IEMOCAP": {"train": (108, 5163), "validation": (12, 647), "test": (31, 1623)},
    "MELD": {"train": (1038, 9989), "validation": (114, 1109), "test": (280, 2610)},
}
FEATURES = {
    "IEMOCAP": ("IEMOCAP_features.pkl", "iemocap_features_roberta.pkl", (7, 9, 8)),
    "MELD": ("MELD_features_raw1.pkl", "meld_features_roberta.pkl", (8, 10, 9)),
}
MELD_CSV = {
    "train": ("train", 0),
    "validation": ("dev", 1039),
    "test": ("test", 1153),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordered_split_sha256(role_ids):
    encoded = json.dumps(role_ids, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def check_partition(role_ids, universe, dataset):
    role_sets = {role: set(role_ids[role]) for role in ROLES}
    duplicates = {
        role: len(role_ids[role]) - len(role_sets[role])
        for role in ROLES
    }
    overlaps = {
        f"{left}_{right}": len(role_sets[left] & role_sets[right])
        for left, right in combinations(ROLES, 2)
    }
    members = set().union(*role_sets.values())
    missing = universe - members
    unexpected = members - universe
    require(not any(duplicates.values()), f"{dataset}: duplicate dialogue IDs {duplicates}")
    require(not any(overlaps.values()), f"{dataset}: overlapping dialogue IDs {overlaps}")
    require(not missing and not unexpected,
            f"{dataset}: coverage mismatch ({len(missing)} missing, {len(unexpected)} unexpected)")
    return {
        "duplicate_dialogue_id_counts": duplicates,
        "pairwise_intersection_counts": overlaps,
        "coverage": {
            "union_dialogue_count": len(members),
            "source_dialogue_count": len(universe),
            "missing_dialogue_ids": [],
            "unexpected_dialogue_ids": [],
        },
    }


def read_verified_source(path, expected, read):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        size = 0
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
        actual = digest.hexdigest()
        require(actual == expected["sha256"] and size == expected["bytes"],
                f"{path}: source SHA-256 or file size mismatch")
        handle.seek(0)
        return read(handle), {"expected_sha256": expected["sha256"], "actual_sha256": actual,
                              "bytes": size, "matches": True}


def read_pickle_slots(handle, slots):
    # Called only after the exact released file has passed the digest check.
    payload = pickle.load(handle, encoding="latin1")
    return tuple(payload[slot] for slot in slots)


def read_csv_ids(handle):
    records = {}
    with io.TextIOWrapper(handle, encoding="utf-8-sig", newline="") as text:
        for row in csv.DictReader(text):
            dialogue_id = int(row["Dialogue_ID"])
            utterance_id = int(row["Utterance_ID"])
            records.setdefault(dialogue_id, []).append(utterance_id)
    return records


def reconstruct_split(dataset, feature_dir, meld_csv_dir, sources):
    """Build ordered roles and verification evidence directly from the frozen sources."""
    raw_file, roberta_file, role_slots = FEATURES[dataset]
    if dataset == "MELD":
        require(meld_csv_dir is not None, "MELD requires a directory with the pinned official CSVs")
    source_checks = {}

    def read_source(directory, name, reader):
        content, source_checks[name] = read_verified_source(directory / name, sources[name], reader)
        return content

    utterance_ids, raw_train, raw_test = read_source(
        feature_dir, raw_file, lambda handle: read_pickle_slots(handle, (0, 7, 8))
    )
    speakers, *ordered_roles = read_source(
        feature_dir, roberta_file, lambda handle: read_pickle_slots(handle, (0, *role_slots))
    )
    require(all(isinstance(ids, list) for ids in ordered_roles),
            f"{dataset}: expected ordered lists in the RoBERTa feature file")
    feature_ids = dict(zip(ROLES, ordered_roles))
    report = check_partition(feature_ids, set(utterance_ids), dataset)
    require(set(speakers) == set(utterance_ids)
            and all(len(speakers[vid]) == len(ids) for vid, ids in utterance_ids.items()),
            f"{dataset}: raw and RoBERTa dialogue/utterance dimensions differ")
    require(set(raw_train) == set(feature_ids["train"]) | set(feature_ids["validation"])
            and set(raw_test) == set(feature_ids["test"]),
            f"{dataset}: RoBERTa roles disagree with the raw train pool or test IDs")
    del speakers

    splits = {}
    for role, ids in feature_ids.items():
        utterances = sum(len(utterance_ids[vid]) for vid in ids)
        expected = EXPECTED_COUNTS[dataset][role]
        require((len(ids), utterances) == expected,
                f"{dataset} {role}: got {(len(ids), utterances)}, expected {expected}")
        splits[role] = {
            "dialogue_ids": ids,
            "dialogue_count": len(ids),
            "utterance_count": utterances,
        }

    if dataset == "MELD":
        for role, (namespace, offset) in MELD_CSV.items():
            csv_file = f"{namespace}_sent_emo.csv"
            records = read_source(meld_csv_dir, csv_file, read_csv_ids)
            raw_ids = list(records)
            require([vid + offset for vid in raw_ids] == feature_ids[role],
                    f"MELD {role}: CSV IDs or order disagree with the RoBERTa list")
            require(all(len(rows) == len(set(rows)) and rows == list(utterance_ids[vid + offset])
                        for vid, rows in records.items()),
                    f"MELD {role}: duplicate or mismatched CSV Dialogue–Utterance IDs")
            splits[role].update(raw_csv_namespace=namespace, raw_csv_dialogue_ids=raw_ids,
                                feature_id_offset=offset)
        gaps = sorted(set(range(1039)) - set(splits["train"]["raw_csv_dialogue_ids"]))
        require(gaps == [60], f"MELD: expected raw train ID 60 to be the only gap, got {gaps}")
        report.update(csv_roberta_ids_match_in_order=True, csv_raw_utterance_ids_match=True,
                      raw_train_id_gaps=gaps)

    report.update(
        source_files=source_checks,
        raw_and_roberta_coverage_match=True,
        raw_train_pool_and_test_membership_match=True,
        counts={
            role: {"dialogues": split["dialogue_count"], "utterances": split["utterance_count"]}
            for role, split in splits.items()
        },
        ordered_split_sha256=ordered_split_sha256(feature_ids),
    )
    return splits, report


def verify_frozen(datasets, feature_dir, meld_csv_dir):
    payload = MANIFEST_FILE.read_bytes()
    manifest_sha256 = hashlib.sha256(payload).hexdigest()
    frozen_record = json.loads(VERIFICATION_FILE.read_bytes())
    require(frozen_record["protocol_id"] == PROTOCOL_ID and frozen_record["status"] == "passed",
            "Frozen verification record does not identify a validated LYX protocol")
    require(manifest_sha256 == frozen_record["manifest_sha256"], "Frozen manifest SHA-256 mismatch")
    manifest = json.loads(payload)
    require(manifest["schema_version"] == 1 and manifest["protocol_id"] == PROTOCOL_ID,
            "Unsupported canonical split manifest")
    report = {}
    for dataset in datasets:
        frozen = manifest["datasets"][dataset]
        splits, evidence = reconstruct_split(
            dataset, Path(feature_dir), Path(meld_csv_dir) if meld_csv_dir is not None else None,
            frozen["source_files"],
        )
        require(splits == frozen["splits"], f"{dataset}: rebuilt roles disagree with the frozen manifest")
        require(evidence["ordered_split_sha256"] == frozen["ordered_split_sha256"],
                f"{dataset}: ordered split SHA-256 mismatch")
        require(evidence == frozen_record["datasets"][dataset],
                f"{dataset}: rebuilt verification evidence disagrees with the recorded checks")
        report[dataset] = evidence
    return manifest, {
        "status": "passed", "protocol_id": PROTOCOL_ID, "manifest_sha256": manifest_sha256,
        "datasets": report,
    }


def load_verified_split(dataset, feature_dir=DEFAULT_FEATURE_DIR, meld_csv_dir=None):
    """Return ordered dialogue IDs for a formal run after the input checks pass."""
    manifest, _ = verify_frozen((dataset,), feature_dir, meld_csv_dir)
    splits = manifest["datasets"][dataset]["splits"]
    return {role: splits[role]["dialogue_ids"] for role in ROLES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *EXPECTED_COUNTS), default="all")
    parser.add_argument("--feature-dir", type=Path, default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--meld-csv-dir", type=Path,
                        help="Directory containing the three pinned official MELD CSVs")
    args = parser.parse_args()
    datasets = tuple(EXPECTED_COUNTS) if args.dataset == "all" else (args.dataset,)
    if "MELD" in datasets and args.meld_csv_dir is None:
        parser.error("MELD requires --meld-csv-dir with the pinned official CSVs")
    try:
        _, result = verify_frozen(datasets, args.feature_dir, args.meld_csv_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Split verification failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
