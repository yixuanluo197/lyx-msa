"""Index and fingerprint the canonical raw utterances for all three extractors."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import pickle
import re
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from canonical_split.verify_split import ROLES, verify_frozen  # noqa: E402


IEM_LABELS = ("hap", "sad", "neu", "ang", "exc", "fru")
MELD_LABELS = ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")
TRANSCRIPT = re.compile(r"^(\S+)\s+\[([0-9.]+)-([0-9.]+)\]:\s(.*)$")
ANNOTATION = re.compile(r"^\[\s*([0-9.]+)\s*-\s*([0-9.]+)\s*\]\s+(\S+)\s+(\S+)")
MELD_MEDIA = {
    "train": "train_splits",
    "validation": "dev_splits_complete",
    "test": "output_repeated_splits_test",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_file(path, pattern, key, parse, wanted):
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match and match[key] in wanted:
            identity = match[key]
            if identity in items:
                raise ValueError(f"{path}: duplicate utterance {identity}")
            items[identity] = parse(match)
    return items


def timestamp(value):
    hour, minute, seconds = value.split(":")
    return int(hour) * 3600 + int(minute) * 60 + float(seconds.replace(",", "."))


def verified_path(path, inventory, *, optional=False, deferred=False):
    if optional and not path.is_file():
        return None, None
    resolved = str(path.resolve())
    if resolved not in inventory and not deferred:
        inventory[resolved] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return resolved, inventory.get(resolved, {}).get("sha256")


def iter_iemocap(spec, feature_dir, raw_root, inventory):
    with (feature_dir / "IEMOCAP_features.pkl").open("rb") as handle:
        utterance_ids = pickle.load(handle, encoding="latin1")[0]
    for role in ROLES:
        for dialogue in spec["splits"][role]["dialogue_ids"]:
            wanted = set(utterance_ids[dialogue])
            session = raw_root / f"Session{int(dialogue[4:5])}"
            transcript = session / "dialog/transcriptions" / f"{dialogue}.txt"
            text_path, text_sha = verified_path(transcript, inventory)
            spans = text_file(transcript, TRANSCRIPT, 1, lambda m: (float(m[2]), float(m[3]), m[4]), wanted)
            if role != "test":
                annotation = session / "dialog/EmoEvaluation" / f"{dialogue}.txt"
                label_path, label_sha = verified_path(annotation, inventory)
                annotations = text_file(annotation, ANNOTATION, 3, lambda m: m[4], wanted)
            video, video_sha = verified_path(
                session / "dialog/avi/DivX" / f"{dialogue}.avi", inventory, optional=True, deferred=True
            )
            for index, utt in enumerate(utterance_ids[dialogue]):
                start, end, text = spans[utt]
                audio, audio_sha = verified_path(
                    session / "sentences/wav" / dialogue / f"{utt}.wav", inventory, optional=True, deferred=True
                )
                speaker = utt.rsplit("_", 1)[-1][0]
                row = {
                    "dataset": "IEMOCAP", "split": role, "dialogue_id": dialogue,
                    "utterance_id": utt, "utterance_index": index, "text": text, "speaker": speaker,
                    "speaker_index": {"M": 0, "F": 1}[speaker],
                    "text_source": text_path, "text_source_sha256": text_sha,
                    "audio_path": audio, "audio_sha256": audio_sha,
                    "video_path": video, "video_sha256": video_sha,
                    "media_start_seconds": start, "media_end_seconds": end,
                    "utterance_start_seconds": start, "utterance_end_seconds": end,
                }
                if role != "test":
                    name = annotations[utt]
                    row.update(label=IEM_LABELS.index(name) if name in IEM_LABELS else None,
                               source_emotion=name, label_source=label_path, label_source_sha256=label_sha)
                yield row


def iter_meld(spec, csv_dir, media_root, inventory):
    for role in ROLES:
        split = spec["splits"][role]
        namespace = split["raw_csv_namespace"]
        csv_path = csv_dir / f"{namespace}_sent_emo.csv"
        source, digest = verified_path(csv_path, inventory)
        by_dialogue = defaultdict(list)
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                projected = {key: row[key] for key in ("Utterance_ID", "Utterance", "Speaker", "StartTime", "EndTime")}
                if role != "test":
                    projected["Emotion"] = row["Emotion"]
                by_dialogue[int(row["Dialogue_ID"])].append(projected)
        if list(by_dialogue) != split["raw_csv_dialogue_ids"]:
            raise ValueError(f"MELD {role}: canonical CSV Dialogue membership or order changed")
        for raw_id, dialogue in zip(split["raw_csv_dialogue_ids"], split["dialogue_ids"]):
            speakers = {}
            for index, item in enumerate(by_dialogue[raw_id]):
                utt = int(item["Utterance_ID"])
                speaker = item["Speaker"]
                speaker_index = speakers.setdefault(speaker, len(speakers))
                if speaker_index >= 9:
                    raise ValueError(f"MELD {role}: more than nine speaker slots in {raw_id}")
                media, media_sha = verified_path(
                    media_root / MELD_MEDIA[role] / f"dia{raw_id}_utt{utt}.mp4",
                    inventory, optional=True, deferred=True
                )
                row = {
                    "dataset": "MELD", "split": role, "dialogue_id": dialogue, "raw_dialogue_id": raw_id,
                    "utterance_id": utt, "utterance_index": index, "text": item["Utterance"], "speaker": speaker,
                    "speaker_index": speaker_index,
                    "text_source": source, "text_source_sha256": digest,
                    "audio_path": media, "audio_sha256": media_sha,
                    "video_path": media, "video_sha256": media_sha,
                    "media_start_seconds": None, "media_end_seconds": None,
                    "utterance_start_seconds": timestamp(item["StartTime"]),
                    "utterance_end_seconds": timestamp(item["EndTime"]),
                }
                if role != "test":
                    name = item["Emotion"]
                    row.update(label=MELD_LABELS.index(name), source_emotion=name,
                               label_source=source, label_source_sha256=digest)
                yield row


def write_jsonl(path, records):
    scratch = path.with_suffix(".jsonl.tmp")
    with scratch.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    scratch.replace(path)


def chronological_rows(source_rows):
    def dialogue(row):
        return row["dataset"], row["split"], row["dialogue_id"]

    for _, group in groupby(source_rows, key=dialogue):
        ordered = sorted(group, key=lambda row: (row["utterance_start_seconds"], row["utterance_index"]))
        for index, row in enumerate(ordered):
            row["source_utterance_index"] = row["utterance_index"]
            row["utterance_index"] = index
            yield row


def fingerprint_media(rows, inventory):
    for row in rows:
        for modality in ("audio", "video"):
            path = row[f"{modality}_path"]
            if path is not None:
                _, row[f"{modality}_sha256"] = verified_path(Path(path), inventory)


def prepare(args):
    canonical, verified = verify_frozen(("IEMOCAP", "MELD"), args.feature_dir, args.meld_csv_dir)
    inventory = {}
    datasets = canonical["datasets"]
    all_rows = list(chronological_rows(iter_iemocap(datasets["IEMOCAP"], args.feature_dir, args.iemocap_root, inventory)))
    all_rows.extend(chronological_rows(iter_meld(datasets["MELD"], args.meld_csv_dir, args.meld_media_root, inventory)))
    keys = {(r["dataset"], r["dialogue_id"], r["utterance_id"]) for r in all_rows}
    if len(keys) != len(all_rows):
        raise ValueError("duplicate utterance identity in raw manifest")
    counts = {}
    smoke = []
    non_test = []
    for dataset, specification in datasets.items():
        counts[dataset] = {}
        for role, expected in specification["splits"].items():
            rows = [r for r in all_rows if r["dataset"] == dataset and r["split"] == role]
            actual_dialogues = list(dict.fromkeys(r["dialogue_id"] for r in rows))
            if actual_dialogues != expected["dialogue_ids"] or len(rows) != expected["utterance_count"]:
                raise ValueError(f"{dataset}/{role}: raw input ordering or coverage mismatch")
            for row in rows:
                row["raw_media_missing"] = [
                    modality for modality in ("audio", "video") if row[f"{modality}_path"] is None
                ]
                if row["media_start_seconds"] is not None and row["media_end_seconds"] <= row["media_start_seconds"]:
                    raise ValueError(f"{dataset}/{role}: invalid temporal crop for {row['utterance_id']}")
            if role == "test":
                if any("label" in row or "label_source" in row for row in rows):
                    raise ValueError("test label leaked into the input manifest")
            else:
                non_test.extend(rows)
                smoke.extend(row for row in rows if row["dialogue_id"] in actual_dialogues[:2])
            counts[dataset][role] = {
                "dialogues": len(actual_dialogues), "utterances": len(rows),
                "missing_audio": sum(r["audio_path"] is None for r in rows),
                "missing_video": sum(r["video_path"] is None for r in rows),
                "supervised_label_count": None if role == "test" else sum(r["label"] is not None for r in rows),
                "chronological_index_differs_from_published_index": sum(
                    r["utterance_index"] != r["source_utterance_index"] for r in rows
                ),
                "missing_keys": [[r["dialogue_id"], r["utterance_id"], r["raw_media_missing"]]
                                 for r in rows if r["raw_media_missing"]],
            }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}

    def publish(filename, records):
        output = args.output_dir / filename
        write_jsonl(output, records)
        manifests[filename] = {"rows": len(records), "sha256": sha256_file(output)}

    text_only_keys = ("dataset", "split", "dialogue_id", "utterance_id", "utterance_index",
                      "source_utterance_index", "text", "text_source", "text_source_sha256",
                      "label", "label_source", "label_source_sha256")
    publish("text_train_validation_input_manifest.jsonl",
            [{key: row[key] for key in text_only_keys} for row in non_test])
    fingerprint_media(smoke, inventory)
    publish("clean_smoke_input_manifest.jsonl", smoke)
    fingerprint_media(non_test, inventory)
    publish("train_validation_input_manifest.jsonl", non_test)
    fingerprint_media(all_rows, inventory)
    publish("raw_input_manifest.jsonl", all_rows)
    receipt = {
        "canonical_manifest_sha256": verified["manifest_sha256"], "manifests": manifests,
        "label_names": {"IEMOCAP": IEM_LABELS, "MELD": MELD_LABELS},
        "scope": counts, "hashed_input_files": len(inventory),
        "input_file_fingerprints": inventory,
        "smoke_rows_per_role": {f"{ds}/{role}": count for (ds, role), count in
                                Counter((r["dataset"], r["split"]) for r in smoke).items()},
    }
    (args.output_dir / "input_verification.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "input_file_fingerprints"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iemocap-root", required=True, type=Path)
    parser.add_argument("--meld-csv-dir", required=True, type=Path)
    parser.add_argument("--meld-media-root", required=True, type=Path)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output-dir", type=Path, default=REPO / "features_reconstructed")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
