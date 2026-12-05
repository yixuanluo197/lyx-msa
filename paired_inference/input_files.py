"""Bind the raw smoke media, actual perturbations and worker NPZs to each pair."""
import argparse
from functools import lru_cache
from os.path import commonpath
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import REPO, input_hash, open_job, read_json, sha256, write_json

from .manifest import MODALITIES, file_spec, validate_manifest
from .pipeline import PROTOCOL, ROOT, from_worker
from .text import edit_text


def work_files(stage, dataset, visual_fixture):
    av = stage / "av" / dataset
    visual = av / visual_fixture if visual_fixture else av
    return {"text": stage / "text" / f"{dataset}.npz", "audio": av / "audio.npz", "visual": visual / "visual.npz"}


def root_for(entries):
    return Path(commonpath([str(x.parent) for x in entries if x is not None]))


def source_paths(stage, dataset, case):
    media = REPO / "features_reconstructed_v2/full_generation"
    rows = [r for r in open_job(media, dataset, "text", "validation") if r["dialogue_id"] == case["dialogue_id"]]
    rows.sort(key=lambda r: r["source_utterance_index"])
    if len(rows) != case["rows"]:
        raise ValueError("The signed Validation dialogue changed")
    target = case["target_source_index"]
    opts = read_json(stage / "text" / f"{dataset}_request.json")
    if (opts["dataset"], opts["split"], opts["dialogue_id"], opts["target_source_utterance_index"]) != (
            dataset, "validation", case["dialogue_id"], target):
        raise ValueError("Text worker was requested on a different utterance")
    text_root = stage / "text_inputs" / dataset
    text_root.mkdir(parents=True, exist_ok=True)
    texts = []
    for i, row in enumerate(rows):
        path = text_root / f"row_{i:03d}.txt"
        content = row["text"].encode("utf-8")
        if path.exists() and path.read_bytes() != content:
            raise ValueError("The original raw text file changed")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
        texts.append(path)
    edited_text = text_root / "edited.txt"
    content = edit_text(rows[target]["text"], opts).encode("utf-8")
    if edited_text.exists() and edited_text.read_bytes() != content:
        raise ValueError("The edited raw text file changed")
    if not edited_text.exists():
        with edited_text.open("xb") as stream:
            stream.write(content)
    clips = {mode: [Path(row[field]) if row[field] else None for row in rows]
             for mode, field in (("audio", "audio_path"), ("visual", "video_path"))}
    return rows, {**clips, "text": texts}, edited_text, opts


def build(stage, dataset, visual_fixture=None):
    protocol = read_json(PROTOCOL)
    case = protocol["cases"][dataset]
    target = case["target_source_index"]
    rows, clean, edited_text, text_options = source_paths(stage, dataset, case)
    keys = [(row["dialogue_id"], row["utterance_id"], row["source_utterance_index"]) for row in rows]
    workers = work_files(stage, dataset, visual_fixture)
    lanes = {mode: from_worker(file, keys, dataset, mode) for mode, file in workers.items()}
    details = {mode: read_json(workers[mode].with_suffix(".json")) for mode in ("audio", "visual")}
    edited = {mode: workers[mode].parent / row["corrupted_media_name"] for mode, row in details.items()}
    edited["text"] = edited_text
    edits = {mode: {"type": row["transform"], "parameters": row["parameters"]} for mode, row in details.items()}
    edits["text"] = {"type": text_options["perturbation"], "parameters": {}}
    if any(details[mode]["corrupted_source_sha256"] != sha256(edited[mode]) or
           details[mode]["clean_source_sha256"] != input_hash(rows[target], mode) or
           details[mode]["feature_archive_sha256"] != sha256(workers[mode])
           for mode in ("audio", "visual")):
        raise ValueError("An A/V worker output or edited source differs from its receipt")
    with np.load(workers["text"], allow_pickle=False) as text:
        if (text["clean_text_sha256"].tolist() != [input_hash(row, "text") for row in rows]
                or text["corrupted_text_sha256"][target] != sha256(edited_text)
                or any(text["clean_text_sha256"][i] != text["corrupted_text_sha256"][i]
                       for i in range(len(rows)) if i != target)):
            raise ValueError("Text worker output does not bind the on-disk UTF-8 inputs")
    if visual_fixture is not None:
        fixture = read_json(ROOT / "visual_positive_control.json")
        if (dataset, case["dialogue_id"], target, visual_fixture) != (fixture["dataset"], fixture["dialogue_id"],
                fixture["source_utterance_index"], fixture["local_artifacts_relative_to_av_dataset"]):
            raise ValueError("The independent positive control is not registered")
    roots = {mode: {"clean": root_for(clean[mode]), "corrupted": edited[mode].parent} for mode in MODALITIES}
    spec_once = lru_cache(maxsize=None)(file_spec)
    index_map = {mode: [spec_once(roots[mode]["clean"], path) if path else None for path in clean[mode]]
                 for mode in MODALITIES}
    for mode in MODALITIES:
        if [spec["sha256"] if spec else "" for spec in index_map[mode]] != [input_hash(row, mode) for row in rows]:
            raise ValueError(f"{mode}: local originals differ from the signed input list")
    dest = stage / "manifests" / dataset
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "local_data_roots.json", {mode: {side: str(path) for side, path in value.items()}
                                               for mode, value in roots.items()})
    for condition, changed_modes in protocol["conditions"].items():
        inputs = []
        for i, key in enumerate(keys):
            for mode in MODALITIES:
                first, changed = lanes[mode]
                changed_source = i == target and mode in changed_modes
                initial = index_map[mode][i]
                final = spec_once(roots[mode]["corrupted"], edited[mode]) if changed_source else initial
                observation = changed if changed_source else first
                inputs.append({"source_utterance_index": key[2], "utterance_id": key[1], "modality": mode,
                               "clean": initial, "corrupted": final,
                               "perturbation": edits[mode] if changed_source else None,
                               "input_qc": {"clean": "verified" if initial else "missing",
                                            "corrupted": "verified" if final else "missing"},
                               "feature_availability": {"clean": {"valid": bool(first.valid[i]),
                                                                  "missing_reason": str(first.reasons[i])},
                                                        "corrupted": {"valid": bool(observation.valid[i]),
                                                                      "missing_reason": str(observation.reasons[i])}}})
        manifest = {"schema": "lyx_raw_input_pair_v1", "role": "validation", "dataset": dataset, "dialogue_id": keys[0][0],
                    "condition": condition, "condition_modalities": changed_modes, "rows": inputs}
        validate_manifest(manifest)
        write_json(dest / f"{condition}.json", manifest)
    print(f"Verified {len(keys)} utterances and wrote four portable raw input pair manifests for {dataset}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
    parser.add_argument("--stage", type=Path, default=ROOT / "local")
    parser.add_argument("--visual-fixture", choices=("visual_brightness",))
    options = parser.parse_args()
    build(options.stage.resolve(), options.dataset, options.visual_fixture)


if __name__ == "__main__":
    main()
