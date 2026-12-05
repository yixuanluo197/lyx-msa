"""Authenticate the frozen Validation inputs and export spaCy POS annotations locally."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
BASE = "9eec3c17906459dc623189dde2042afef4fba46e"
CANONICAL_SHA = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
RAW_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
SOURCE_SHA = "cb4cf568759644fda5dc7e8d7cacf743b5106f35c16be5b1be4ef5f3be2654a6"
E1_SHA = "0d6b134cd392852a04c6e64ea2f5ba53d3eae3cf46b7e5fffbd908c9dc262e39"
COSMIC_SHA = "0dfb4b8c3335cb8616a7be0445755691961b88f710a7ef63cf06e7092addba41"
SOURCE_ROSTER = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
E1_PATH = "confidence_calibration/clean_e1/E1_PARAMETERS.json"
COSMIC_PATH = "unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"
RAW_PATH = "features_reconstructed/train_validation_input_manifest.jsonl"
PREPARED = "features_reconstructed_v2/cosmic_official_20261204/prepared"
TEXT_EXPORT = "features_reconstructed_v2/hybrid_text_20261204/text"
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
ARMS = {"IEMOCAP": "iemocap_d", "MELD": "meld_minmax_b"}
RELEASES = {
    "IEMOCAP": "82cc74aa8f7533fbb91e77319f9c1e9064a7e9af",
    "MELD": "d38b868d3ac9d16fc3c52089da3bfe3f187d49e3",
}
VALIDATION_COUNTS = {"IEMOCAP": (12, 647, 646), "MELD": (114, 1109, 1109)}
TOKEN_FIELDS = ("idx", "text", "pos_", "dep_", "lemma_", "is_space", "is_punct", "is_stop", "tag_")
POS_MODEL = "en_core_web_sm"
POS_RUNTIME = ("3.7.2", "3.7.1")


def require(ok, subject):
    if not ok:
        raise ValueError(subject)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def checked(path, digest):
    require(file_sha(path) == digest, f"Expected frozen digest for {Path(path).name}")
    return path


def read_json(path):
    return json.loads(Path(path).read_bytes())


def text_hash(s):
    return sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def row_key(row):
    return tuple(row[field] for field in KEYS)


def _verify_original(dataset, rows, split):
    from extractor_reconstruction.prepare_inputs import (ANNOTATION, IEM_LABELS, MELD_LABELS, TRANSCRIPT,
                                                          text_file, timestamp)

    proof = {}
    dialogues = {}
    for row in rows:
        dialogues.setdefault(row["dialogue_id"], []).append(row)
    require(list(dialogues) == split["dialogue_ids"], f"{dataset}: Validation dialogue order or coverage differs")
    if dataset == "MELD":
        text_paths = {row["text_source"] for row in rows}
        require(len(text_paths) == 1, "MELD requires one signed Dev transcript")
        (source,) = map(Path, text_paths)
        require(source.name == "dev_sent_emo.csv", "MELD Validation source must be the Dev CSV")
        checked(source, rows[0]["text_source_sha256"])
        with source.open(encoding="utf-8-sig", newline="") as stream:
            raw = list(csv.DictReader(stream))
        raw_by_dialogue = {}
        for original in raw:
            raw_by_dialogue.setdefault(int(original["Dialogue_ID"]), []).append(original)
        require(list(raw_by_dialogue) == split["raw_csv_dialogue_ids"] and len(raw) == len(rows),
                "MELD Dev membership differs from the frozen Validation split")
        mapping = dict(zip(split["dialogue_ids"], split["raw_csv_dialogue_ids"], strict=True))
        for dialogue, records in dialogues.items():
            original_rows = raw_by_dialogue[mapping[dialogue]]
            require(len(records) == len(original_rows), "MELD source dialogue length differs")
            speaker_slots = {}
            for original in original_rows:
                speaker_slots.setdefault(original["Speaker"], len(speaker_slots))
            for row in records:
                original = original_rows[row["source_utterance_index"]]
                actual = (int(original["Utterance_ID"]), original["Utterance"], original["Speaker"], original["Emotion"],
                          MELD_LABELS.index(original["Emotion"]), speaker_slots[original["Speaker"]],
                          timestamp(original["StartTime"]), timestamp(original["EndTime"]))
                want = (row["utterance_id"], row["text"], row["speaker"], row["source_emotion"], row["label"],
                        row["speaker_index"], row["utterance_start_seconds"], row["utterance_end_seconds"])
                require(actual == want and row["raw_dialogue_id"] == mapping[dialogue],
                        "MELD Dev transcript, labels, timestamps or speaker order differs")
                require(row["label_source"] == row["text_source"] == str(source)
                        and row["label_source_sha256"] == row["text_source_sha256"] == rows[0]["text_source_sha256"],
                        "MELD Dev label/transcript source receipt differs")
        return {"transcript_files": 1, "annotation_files": 1, "raw_source_sha256": rows[0]["text_source_sha256"]}
    for dialogue, records in dialogues.items():
        one = records[0]
        transcript, annotation = Path(one["text_source"]), Path(one["label_source"])
        require(transcript.name == annotation.name == f"{dialogue}.txt" and transcript.parent.name == "transcriptions"
                and annotation.parent.name == "EmoEvaluation",
                "IEMOCAP original transcript or annotation does not point to the Validation dialogue")
        checked(transcript, one["text_source_sha256"])
        checked(annotation, one["label_source_sha256"])
        wanted = {row["utterance_id"] for row in records}
        texts = text_file(transcript, TRANSCRIPT, 1, lambda m: (m[4], float(m[2]), float(m[3])), wanted)
        labels = text_file(annotation, ANNOTATION, 3, lambda m: m[4], wanted)
        require(set(texts) == set(labels) == wanted, "IEMOCAP original Validation keys differ")
        for row in records:
            utterance = row["utterance_id"]
            speaker = utterance.rsplit("_", 1)[-1][0]
            label = labels[utterance]
            require(texts[utterance] == (row["text"], row["utterance_start_seconds"], row["utterance_end_seconds"])
                    and (speaker, {"M": 0, "F": 1}[speaker], label, IEM_LABELS.index(label) if label in IEM_LABELS else None)
                    == (row["speaker"], row["speaker_index"], row["source_emotion"], row["label"]),
                    "IEMOCAP raw text, speaker, time or label differs")
            require((row["text_source"], row["text_source_sha256"], row["label_source"], row["label_source_sha256"])
                    == (str(transcript), one["text_source_sha256"], str(annotation), one["label_source_sha256"]),
                    "IEMOCAP source digest binding drifted within a dialogue")
        proof[dialogue] = [one["text_source_sha256"], one["label_source_sha256"]]
    return {"transcript_files": len(proof), "annotation_files": len(proof),
            "raw_source_sha256": text_hash(json.dumps(proof, sort_keys=True, separators=(",", ":")))}


def _verify_cosmic(dataset, rows, spec):
    import numpy as np

    prepared = REPO / PREPARED / dataset
    sidecar_sha = spec["text_export"]["input_sha256"]["valid.inference.jsonl"]
    sidecar = list(read_jsonl(checked(prepared / "valid.inference.jsonl", sidecar_sha)))
    require(len(sidecar) == len(rows), f"{dataset}: Validation COSMIC sidecar length differs")
    for archived, row in zip(sidecar, rows, strict=True):
        require(all(row[k] == archived[k] for k in (*KEYS, "dataset", "split", "utterance_index",
                                                  "text", "text_source", "text_source_sha256"))
                and archived["label_mask"] == (row["label"] is not None),
                f"{dataset}: original and frozen Validation text sidecar differ")
    export_sha = spec["text_export"]["roles"]["validation"]["sha256"]
    path = checked(REPO / TEXT_EXPORT / dataset / "validation.npz", export_sha)
    with np.load(path, allow_pickle=False) as stream:
        require(list(zip(*(stream[k].tolist() for k in KEYS), strict=True)) == [row_key(row) for row in rows]
                and stream["raw_text_sha256"].tolist() == [text_hash(row["text"]) for row in rows]
                and stream["text_source_sha256"].tolist() == [row["text_source_sha256"] for row in rows]
                and stream["label_mask"].tolist() == [row["label"] is not None for row in rows],
                f"{dataset}: raw text hashes, keys or masks differ from frozen COSMIC Validation features")
        frozen_features = stream["features"]
    return frozen_features, {"cosmic_prepared_validation_sha256": sidecar_sha, "cosmic_text_validation_sha256": export_sha,
                             "cosmic_checkpoint_sha256": spec["checkpoints"]["best"]["sha256"]}


def _verify_graph(dataset, items, rows, frozen_features):
    import numpy as np
    from hybrid_feature_reproduction.evaluate import ordered_keys

    keys = ordered_keys(items)
    row_by_key = {row_key(row): row for row in rows}
    require(len(keys) == len(set(keys)) == len(rows) == len(row_by_key) and set(keys) == set(row_by_key),
            f"{dataset}: graph input keys do not bijectively match the Validation Transcript")
    positions = {row_key(row): i for i, row in enumerate(rows)}
    ordered = [row_by_key[k] for k in keys]
    labels = [row["label"] if row["label"] is not None else -1 for row in ordered]
    expected_speakers = [row["speaker_index"] for row in ordered]
    require([item["dialogue_id"] for item in items] == list(dict.fromkeys(row["dialogue_id"] for row in rows)),
            f"{dataset}: graph dialogue order differs from Canonical Validation")
    require(np.concatenate([item["labels"].numpy() for item in items]).tolist() == labels
            and np.concatenate([item["label_mask"].numpy() for item in items]).tolist() == [label >= 0 for label in labels]
            and np.concatenate([item["speakers"].numpy().argmax(1) for item in items]).tolist() == expected_speakers
            and np.concatenate([item["canonical_utterance_indices"] for item in items]).tolist()
            == [row["utterance_index"] for row in ordered]
            and np.array_equal(np.concatenate([item["features"]["text"].numpy() for item in items]),
                               frozen_features[[positions[key] for key in keys]]),
            f"{dataset}: frozen graph features, canonical positions, speaker vectors or labels differ from the source")
    return ordered


def _verify_validation_predictions(dataset, group, rows, calibration):
    import numpy as np
    from reports.baseline_metrics_tables.generate_tables import keys_of, keys_sha

    all_keys = [row_key(row) for row in rows]
    known = [row["label"] is not None for row in rows]
    expected_keys = keys_sha([key for key, include in zip(all_keys, known, strict=True) if include])
    records = {}
    for seed in range(20261203, 20261208):
        for model in ("m3net", "cmerc"):
            record = group["seeds"][str(seed)][model]
            fit = calibration["calibrators"][f"{dataset}/{model}/{seed}"]
            path = Path(group["root"]) / "pretest" / group["arm"] / f"{model}_{dataset}_{seed}" / "validation_predictions.npz"
            checked(path, record["validation_predictions_sha256"])
            with np.load(path, allow_pickle=False) as archive:
                require(keys_of(archive) == all_keys and archive["known"].tolist() == known,
                        f"{dataset}/{model}/{seed}: Validation prediction identity or supervision mask differs")
            require(fit["fit_status"] == "success"
                    and fit["checkpoint_sha256"] == record["checkpoint_sha256"]
                    and fit["validation_predictions_sha256"] == record["validation_predictions_sha256"]
                    and fit["validation_row_keys_sha256"] == expected_keys,
                    f"{dataset}/{model}/{seed}: frozen E1 does not bind the original Validation predictions")
            records[f"{model}/{seed}"] = {k: record[k] for k in ("checkpoint_sha256", "selection_sha256",
                "effective_config_sha256", "validation_predictions_sha256", "selected_epoch")}
    return records


def open_validation():
    """Return graph-ordered, original-text rows and signed provenance without any Test file access."""
    from audio_visual_reconstruction import downstream_data as graph

    canonical = read_json(checked(REPO / "canonical_split/canonical_split_manifest.json", CANONICAL_SHA))
    source = read_json(checked(REPO / SOURCE_ROSTER, SOURCE_SHA))
    cosmic = read_json(checked(REPO / COSMIC_PATH, COSMIC_SHA))
    calibration = read_json(checked(REPO / E1_PATH, E1_SHA))
    require(calibration["fit_split"] == "validation" and calibration["original_checkpoints_only"] is True,
            "Expected Clean Validation-only E1 parameters")
    # The signed supervised roster contains Train/Validation only. Open only Validation original files.
    raw = {dataset: [] for dataset in ARMS}
    for row in read_jsonl(checked(REPO / RAW_PATH, RAW_SHA)):
        require(row["split"] in {"train", "validation"}, "Unexpected non-selection role in signed roster")
        if row["split"] == "validation":
            raw[row["dataset"]].append(row)
    provenance = {"base_revision": BASE, "canonical_split_sha256": CANONICAL_SHA, "raw_roster_sha256": RAW_SHA,
                  "frozen_source_roster_sha256": SOURCE_SHA, "cosmic_manifest_sha256": COSMIC_SHA,
                  "e1_parameters_sha256": E1_SHA, "datasets": {}, "test_inputs_opened": False}
    groups = {}
    for dataset, arm in ARMS.items():
        spec = canonical["datasets"][dataset]["splits"]["validation"]
        rows = raw[dataset]
        require((len(spec["dialogue_ids"]), len(rows), sum(x["label"] is not None for x in rows))
                == VALIDATION_COUNTS[dataset] and len(rows) == spec["utterance_count"], "Validation roster count differs")
        proof = _verify_original(dataset, rows, spec)
        features, text_proof = _verify_cosmic(dataset, rows, cosmic["datasets"][dataset])
        group = source["datasets"][arm]
        require(group["dataset"] == dataset and {r["commit"] for r in group["sources"]}.issuperset({RELEASES[dataset]}),
                "Wrong release group in frozen Validation source roster")
        aligned = Path(group["aligned"])
        checked(aligned / graph.MANIFEST, group["tv_alignment"]["sha256"])
        items = graph.prepare("validation", "D", dataset, aligned=aligned, validation_common=True)
        ordered = _verify_graph(dataset, items, rows, features)
        runs = _verify_validation_predictions(dataset, group, ordered, calibration)
        groups[dataset] = {"group": group, "items": items, "rows": ordered, "canonical_rows": rows}
        provenance["datasets"][dataset] = {
            **proof, **text_proof, "tv_alignment_sha256": group["tv_alignment"]["sha256"],
            "release_revision": RELEASES[dataset], "original_validation_predictions": runs,
            "dialogues": len(items), "utterances": len(rows),
            "known_labels": sum(row["label"] is not None for row in rows),
            "unmatched_rows": 0, "empty_raw_text_rows": sum(not row["text"].strip() for row in rows),
            "reordered_rows_by_original_source_index": sum(row["source_utterance_index"] != row["utterance_index"] for row in ordered),
        }
    return groups, provenance


def export_inputs(output, receipt):
    groups, provenance = open_validation()
    rows = []
    for group in groups.values():
        rows.extend({field: row[field] for field in (*KEYS, "dataset", "split", "text")} for row in group["rows"])
    write_jsonl(output, rows)
    write_json(receipt, {**provenance, "private_pos_input_sha256": file_sha(output)})


def export_pos(input_file, output, receipt):
    import en_core_web_sm
    import spacy

    require((spacy.__version__, en_core_web_sm.__version__) == POS_RUNTIME,
            "Expected the existing pinned spaCy/en_core_web_sm runtime")
    nlp = spacy.load(POS_MODEL)
    tokenizer_sha = sha256(nlp.tokenizer.to_bytes(exclude=("vocab",))).hexdigest()
    rows = list(read_jsonl(input_file))
    require(rows and all(r["split"] == "validation" and r["dataset"] in ARMS for r in rows)
            and len({(r["dataset"], *row_key(r)) for r in rows}) == len(rows),
            "POS input must contain unique Validation-only keys")
    with Path(output).open("x", encoding="utf-8") as out:
        for row, doc in zip(rows, nlp.pipe((r["text"] for r in rows), batch_size=64), strict=True):
            require(doc.text == row["text"], "spaCy changed the source transcript characters")
            result = {k: row[k] for k in (*KEYS, "dataset", "split")}
            result.update(text_sha256=text_hash(row["text"]),
                          tokens=[{name: getattr(token, name) for name in TOKEN_FIELDS} for token in doc])
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    model_files = {file.relative_to(nlp.path).as_posix(): file_sha(file) for file in sorted(nlp.path.rglob("*"))
                   if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc"}
    write_json(receipt, {"schema": "lyx_validation_spacy_pos_v1", "rows": len(rows),
                         "versions": {"python": platform.python_version(), "spacy": spacy.__version__,
                                      POS_MODEL: en_core_web_sm.__version__},
                         "model_files_sha256": model_files, "tokenizer_sha256": tokenizer_sha,
                         "pipeline": nlp.pipe_names, "input_sha256": file_sha(input_file),
                         "output_sha256": file_sha(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inputs", "pos"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    opts = parser.parse_args()
    if opts.phase == "pos":
        if opts.input is None:
            parser.error("--input required for POS")
        export_pos(opts.input, opts.output, opts.receipt)
    else:
        export_inputs(opts.output, opts.receipt)


if __name__ == "__main__":
    main()
