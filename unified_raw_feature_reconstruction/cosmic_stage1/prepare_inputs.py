"""Rebuild Train/Validation-only Fairseq binaries with official COSMIC BPE."""

import argparse
from collections import Counter, defaultdict
import csv
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from canonical_split.verify_split import FEATURES, read_pickle_slots, require, verify_frozen  # noqa: E402
from extractor_reconstruction.prepare_inputs import (  # noqa: E402
    ANNOTATION, IEM_LABELS, MELD_LABELS, TRANSCRIPT, text_file, timestamp,
)
from extractor_reconstruction.text.run import (  # noqa: E402
    CANONICAL_SHA256, file_sha256, process_text, write_json,
)

COSMIC_COMMIT = "6128ca20e9c736605cce7e99d5d95db0356c35f5"
SOURCE = {
    "IEMOCAP": ("85f15be1fbd8678e0dd443a11ac609615f0e990cc0ca1551fdf86f98b9e6067f",
                "c59402f0282665da34793dfca41cc24e4908fea1b3eede7bf27549eebe5021f7", IEM_LABELS),
    "MELD": ("3713dab8c0b1d3ae4bb40251599fc6aff687cad1c2468e2f4b50554705a260f8",
             "df5cadbf97dfb9447413f7f92038a2530c80d6bc9fe5bdaf862d369b3717c673", MELD_LABELS),
}
RAW_MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
ASSET_MANIFEST_SHA256 = "335149dd1a078ef4808faac3819754781fa99a85b597d15628570a37bff0df90"
ROLES = {"train": "train", "validation": "valid"}
COUNTS = {
    "IEMOCAP": {"train": (5112, 51), "validation": (646, 1)},
    "MELD": {"train": (9989, 0), "validation": (1109, 0)},
}
KEYS = ("dataset", "split", "dialogue_id", "utterance_id", "utterance_index",
        "source_utterance_index", "text", "text_source", "text_source_sha256")


def verify_hash(path, expected):
    actual = file_sha256(path)
    require(actual == expected, f"{path}: unexpected SHA-256 {actual}")
    return actual


def source_rows(manifest, dataset):
    verify_hash(manifest, RAW_MANIFEST_SHA256)
    result = defaultdict(lambda: defaultdict(list))
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            require(row["split"] in ROLES, "Supervised input manifest carries a non-Train/Validation role")
            if row["dataset"] == dataset:
                result[row["split"]][row["dialogue_id"]].append(row)
    return result


def check_raw(dialogue_rows, dataset, *, csv_rows=None):
    if dataset == "IEMOCAP":
        first = dialogue_rows[0]
        texts = Path(first["text_source"])
        labels = Path(first["label_source"])
        verify_hash(texts, first["text_source_sha256"])
        verify_hash(labels, first["label_source_sha256"])
        wanted = {row["utterance_id"] for row in dialogue_rows}
        original_text = text_file(texts, TRANSCRIPT, 1, lambda m: (m[4], float(m[2])), wanted)
        original_emotion = text_file(labels, ANNOTATION, 3, lambda m: m[4], wanted)
    for row in dialogue_rows:
        utt = row["utterance_id"]
        if dataset == "IEMOCAP":
            text, start = original_text[utt]
            emotion = original_emotion[utt]
        else:
            source = csv_rows[(row["raw_dialogue_id"], utt)]
            text, start, emotion = source["Utterance"], timestamp(source["StartTime"]), source["Emotion"]
        require((text, start, emotion) == (row["text"], row["utterance_start_seconds"], row["source_emotion"]),
                f"Raw text, time or annotation mismatch for {row['dialogue_id']}/{utt}")


def export_role(args, role, rows_by_dialogue, split, raw_ids, sentences, labels):
    dataset = args.dataset
    dialogue_ids = split["dialogue_ids"]
    require(list(rows_by_dialogue) == dialogue_ids, f"{dataset}/{role}: Dialogue order mismatch")
    names = SOURCE[dataset][2]
    csv_rows = None
    if dataset == "MELD":
        namespace = split["raw_csv_namespace"]
        with (args.meld_csv_dir / f"{namespace}_sent_emo.csv").open(encoding="utf-8-sig", newline="") as handle:
            csv_rows = {(int(row["Dialogue_ID"]), int(row["Utterance_ID"])): row for row in csv.DictReader(handle)}
    count = Counter()
    reconciled = []
    prefix = args.output / ROLES[role]
    with (prefix.with_suffix(".input0").open("x", encoding="utf-8") as text_file,
          prefix.with_suffix(".label").open("x", encoding="utf-8") as label_file,
          prefix.with_suffix(".inference.jsonl").open("x", encoding="utf-8") as sidecar):
        for dialog, rows in rows_by_dialogue.items():
            check_raw(rows, dataset, csv_rows=csv_rows)
            require(len(rows) == len(raw_ids[dialog]) == len(sentences[dialog]) == len(labels[dialog]),
                    f"Source shape mismatch for {dialog}")
            times = [(row["utterance_start_seconds"], row["source_utterance_index"]) for row in rows]
            require(times == sorted(times), f"{dialog}: non-chronological utterances")
            require(len({row["source_utterance_index"] for row in rows}) == len(rows),
                    f"{dialog}: repeated source utterance positions")
            for index, row in enumerate(rows):
                source_index = row["source_utterance_index"]
                utt = row["utterance_id"]
                require(row["utterance_index"] == index and 0 <= source_index < len(rows)
                        and raw_ids[dialog][source_index] == utt, f"Utterance key mismatch for {dialog}/{utt}")
                original = row["text"]
                clean = process_text(dataset, original)
                cached = sentences[dialog][source_index]
                historical_label = labels[dialog][source_index]
                known = row["label"] is not None
                count["canonical"] += 1
                count["order_moved"] += index != source_index
                count["raw_text_matches_cosmic"] += original == cached
                match = clean == process_text(dataset, cached)
                count["normalized_text_matches_cosmic"] += match
                if not match:
                    reconciled.append({"dialogue_id": dialog, "utterance_id": utt,
                                       "source_utterance_index": source_index})
                record = {key: row[key] for key in KEYS}
                record.update(label_mask=known, fairseq_row=count["supervised"] if known else None)
                sidecar.write(json.dumps(record, ensure_ascii=False) + "\n")
                if known:
                    require(row["source_emotion"] == names[row["label"]] and row["label"] == historical_label,
                            f"Supervision mismatch for {dialog}/{utt}")
                    text_file.write(clean + "\n")
                    label_file.write(str(row["label"]) + "\n")
                    count["supervised"] += 1
                else:
                    require(dataset == "IEMOCAP" and row["source_emotion"] == "xxx" and historical_label == 0,
                            f"Unexpected unsupervised utterance {dialog}/{utt}")
                    count["unknown_excluded"] += 1
    require(count["canonical"] == split["utterance_count"]
            and (count["supervised"], count["unknown_excluded"]) == COUNTS[dataset][role],
            f"{dataset}/{role}: unexpected utterance/supervision counts")
    count.setdefault("unknown_excluded", 0)
    return {"dialogues": len(rows_by_dialogue), **count,
            "mismatched_normalized_text_keys_with_official_raw_used": reconciled}


def binarize(args):
    asset_root = args.assets / "cosmic"
    commands = []

    def run(argv):
        command = [sys.executable, *map(str, argv)]
        commands.append(command)
        subprocess.run(command, check=True, cwd=args.output)

    for prefix in ROLES.values():
        run([asset_root / "multiprocessing_bpe_encoder.py", "--encoder-json", asset_root / "encoder.json",
             "--vocab-bpe", asset_root / "vocab.bpe", "--inputs", f"{prefix}.input0",
             "--outputs", f"{prefix}.input0.bpe", "--keep-empty", "--workers", args.workers])
    for name, suffix in (("input0", "input0.bpe"), ("label", "label")):
        options = ["-m", "fairseq_cli.preprocess", "--only-source", "--trainpref", f"train.{suffix}",
                   "--validpref", f"valid.{suffix}", "--destdir", f"data-bin/{name}",
                   "--workers", args.workers]
        if name == "input0":
            options.extend(("--srcdict", asset_root / "dict.txt"))
        run(options)
    return commands


def check_bins(args, counts, names):
    from fairseq.data import data_utils, Dictionary
    import torch

    bins = args.output / "data-bin"
    input_dict = Dictionary.load(str(bins / "input0" / "dict.txt"))
    label_dict = Dictionary.load(str(bins / "label" / "dict.txt"))
    mapping = {label_dict.index(str(label)) - label_dict.nspecial:
               {"canonical_label_id": label, "emotion": name} for label, name in enumerate(names)}
    require(set(mapping) == set(range(len(names))), "Class head label vocabulary mismatch")
    for folder in ("input0", "label"):
        unexpected = [path.name for path in (bins / folder).iterdir()
                      if path.name not in {"dict.txt", "preprocess.log", "train.bin", "train.idx", "valid.bin", "valid.idx"}]
        require(not unexpected, f"Unexpected Fairseq subset in {folder}: {unexpected}")
    for role, prefix in ROLES.items():
        for folder, suffix, dictionary in (("input0", "input0.bpe", input_dict),
                                            ("label", "label", label_dict)):
            original = args.output / f"{prefix}.{suffix}"
            data = data_utils.load_indexed_dataset(str(bins / folder / prefix), dictionary, dataset_impl="mmap")
            require(data is not None and len(data) == counts[role]["supervised"],
                    f"Unexpected bin .idx number for {role}/{folder}")
            with original.open(encoding="utf-8") as source:
                for index, line in enumerate(itertools.zip_longest(source, range(len(data)))):
                    text, position = line
                    require(text is not None and position is not None
                            and torch.equal(dictionary.encode_line(text, add_if_not_exist=False).long(), data[index]),
                            f"Encoded token/label mismatch at {role}/{folder}/{index}")
            counts[role][f"verified_{folder}_bin_rows"] = len(data)
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SOURCE)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--meld-csv-dir", type=Path)
    parser.add_argument("--cosmic", type=Path, required=True, help="Pinned COSMIC feature-extraction source directory")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.assets = args.assets.resolve()
    cwd = args.output.resolve()
    args.output = cwd
    dataset = args.dataset
    name = dataset.lower()
    archive_hash, preprocess_hash, names = SOURCE[dataset]
    require(version("fairseq") == "0.12.2", "Fairseq 0.12.2 is required for reproducible preprocessing")
    canonical, verification = verify_frozen((dataset,), args.feature_dir, args.meld_csv_dir)
    require(verification["manifest_sha256"] == CANONICAL_SHA256, "Unexpected canonical manifest digest")
    spec = canonical["datasets"][dataset]
    raw_name = FEATURES[dataset][0]
    verify_hash(args.feature_dir / raw_name, spec["source_files"][raw_name]["sha256"])
    with (args.feature_dir / raw_name).open("rb") as handle:
        raw_ids, = read_pickle_slots(handle, (0,))
    archive = args.cosmic / name / f"{name}.pkl"
    verify_hash(archive, archive_hash)
    with archive.open("rb") as handle:
        slot = 2 if dataset == "IEMOCAP" else 3
        labels, sentences, train_ids, test_ids, valid_ids = read_pickle_slots(handle, (1, slot, slot+1, slot+2, slot+3))
    for role, ids in (("train", train_ids), ("validation", valid_ids), ("test", test_ids)):
        split = spec["splits"][role]
        require(ids == split["dialogue_ids"]
                and sum(len(raw_ids[key]) for key in ids) == split["utterance_count"],
                f"{dataset}/{role}: official role IDs, order or utterance counts mismatch")
    official_preprocess = args.cosmic / f"roberta_preprocess_{name}.sh"
    verify_hash(official_preprocess, preprocess_hash)
    asset_manifest = args.assets / "asset_manifest.json"
    verify_hash(asset_manifest, ASSET_MANIFEST_SHA256)
    asset_hashes = {entry["path"]: verify_hash(args.assets / entry["path"], entry["sha256"])
                    for entry in json.loads(asset_manifest.read_bytes())["files"]
                    if entry["path"] in {"cosmic/dict.txt", "cosmic/encoder.json",
                                         "cosmic/vocab.bpe", "cosmic/multiprocessing_bpe_encoder.py"}}
    require(len(asset_hashes) == 4, "Incomplete BPE assets")
    rows = source_rows(args.raw_manifest, dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {role: export_role(args, role, rows[role], spec["splits"][role], raw_ids, sentences, labels)
              for role in ROLES}
    counts["test"] = {"dialogues": len(test_ids), "canonical": spec["splits"]["test"]["utterance_count"],
                      "scope": "split IDs and utterance counts only"}
    commands = binarize(args)
    mapping = check_bins(args, counts, names)
    receipt = args.output / "PREPARATION_RECEIPT.json"
    write_json(receipt, {
        "dataset": dataset, "canonical_sha256": CANONICAL_SHA256,
        "canonical_ordered_split_sha256": spec["ordered_split_sha256"],
        "cosmic_commit": COSMIC_COMMIT, "cosmic_source_pickle_sha256": archive_hash,
        "cosmic_preprocess_script_sha256": preprocess_hash, "official_ordered_roles_verified": True,
        "raw_manifest_sha256": RAW_MANIFEST_SHA256, "source_hash_verification": verification["datasets"][dataset],
        "test_labels_accessed": False, "test_binaries_created": False,
        "counts": counts, "class_head_index_mapping": mapping, "commands": commands,
        "assets_sha256": asset_hashes, "preparation_code_sha256": file_sha256(Path(__file__)),
        "runtime": {"python": platform.python_version(), "fairseq": version("fairseq"), "torch": version("torch")},
        "prepared_file_sha256": {path.relative_to(args.output).as_posix(): file_sha256(path)
                                 for path in sorted(args.output.rglob("*")) if path.is_file()},
    })
    (args.output / "PREPARATION_RECEIPT.sha256").write_text(file_sha256(receipt) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
