"""Verify fixed inputs, score audio alone, and summarize fresh downstream Validation runs."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from audio_visual_reconstruction import downstream as av, downstream_data as data
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json
from scripts.evaluate_checkpoint import classification_metrics, dataset_config


RECIPES = {"C": "official_audio_cache", "D": "minimal_l2_raw_audio"}
METRICS = ("accuracy", "weighted_f1", "macro_f1")
FIELDS = ("dataset", "role", "path", "model", "cohort", "aggregate", "status", "seed", "n_seeds",
          "rows", "chosen_epoch", "checkpoint_sha256", "reference_path", *METRICS,
          *(f"{key}_sd" for key in METRICS))


def load_inputs(arms):
    manifests = {arm: data.read_manifest(args.aligned)[1] for arm, args in arms.items()}
    if any(m["purpose"] != "bridge" or m["eligible"] != ["MELD"] or m["test_labels_read"] or m["test_features_read"]
           for m in manifests.values()):
        raise ValueError("This comparison requires isolated MELD Train/Validation manifests")
    c, d = manifests["C"], manifests["D"]
    if c["reference"] != d["reference"] or c["sources"]["MELD/visual"] == "official":
        raise ValueError("Both arms must use the pinned COSMIC text and reconstructed DenseFace")
    cohorts, coverage = {arm: {} for arm in arms}, {}
    for role in data.SELECTION_ROLES:
        if (c["sources"]["MELD/visual"][role] != d["sources"]["MELD/visual"][role]
                or c["coverage"][f"MELD/{role}"]["audio"] != d["coverage"][f"MELD/{role}"]["audio"]):
            raise ValueError(f"Visual input or common audio cohort changed for {role}")
        pairs = [data.prepare(role, arm, "MELD", aligned=args.aligned, validation_common=True) for arm, args in arms.items()]
        for left, right in zip(*pairs, strict=True):
            if any(not np.array_equal(left[k], right[k]) for k in (
                    "dialogue_id", "utterance_ids", "utterance_indices", "canonical_utterance_indices", "labels", "label_mask", "speakers")):
                raise ValueError(f"Labels, speakers or Canonical keys changed for {role}")
            if any(not np.array_equal(left["features"][m], right["features"][m]) for m in ("text", "visual")):
                raise ValueError(f"Text or visual values changed for {role}")
            if any(not np.array_equal(left["valid"][m], right["valid"][m]) for m in ("text", "visual", "audio")):
                raise ValueError(f"The matched availability mask changed for {role}")
        for arm, items in zip(arms, pairs, strict=True):
            x = np.concatenate([row["features"]["audio"].numpy() for row in items])
            y = np.concatenate([row["labels"].numpy() for row in items])
            keep = np.concatenate([row["valid"]["audio"].numpy() for row in items]) & (y >= 0)
            cohorts[arm][role] = x[keep], y[keep]
        count = len(cohorts["C"][role][1])
        coverage[role] = {"dialogues": len(pairs[0]), "all_rows": sum(len(i["utterance_ids"]) for i in pairs[0]),
                          "audio_only_rows": count, **c["coverage"][f"MELD/{role}"]}
    proof = {"canonical_sha256": CANONICAL_SHA, "train_and_validation_inputs": coverage,
             "reference": c["reference"], "visual_inputs": {role: c["sources"]["MELD/visual"][role]
                                                                for role in data.SELECTION_ROLES},
             "minimum_audio_inputs": {role: d["sources"]["MELD/audio"][role] for role in data.SELECTION_ROLES},
             "both_share_text_visual_speaker_label_and_availability": True, "test_data_used": False}
    return cohorts, proof


def audio_only(cohorts):
    values = {}
    names = dataset_config("MELD").class_names
    for arm, roles in cohorts.items():
        train, y = roles["train"]
        valid, yv = roles["validation"]
        scaler = StandardScaler().fit(train)
        classifier = RidgeClassifier(alpha=1.0, solver="lsqr").fit(scaler.transform(train), y)
        prediction = classifier.predict(scaler.transform(valid))
        values[arm] = classification_metrics(yv, prediction, names)
    return values


def verified_models(arms):
    classifications, records = {}, {}
    for arm, model, seed in product(arms, av.MODELS, av.SEEDS):
        args = arms[arm]
        if ((args.root / av.LOCK_NAME).exists() or (args.root / av.LABEL_NAME).exists()
                or not (args.root / "VALIDATION_COMPLETED_AT").is_file()):
            raise ValueError("Missing completed Validation-only run registry")
        key = (arm, model, seed)
        records[key] = av.checkpoint_record(args, arm, "MELD", model, seed)
        checkpoint, selection = av.selected(args, arm, "MELD", model, seed)
        if selection["epochs_completed"] != 40 or selection["test_labels_read"]:
            raise ValueError(f"Invalid Train/Validation run budget or Test state: {key}")
        path = av.run_dir(args, "pretest", arm, "MELD", model, seed) / "validation_metrics.json"
        value = read_json(path)
        records[key].update({"checkpoint": str(checkpoint), "validation_metrics": str(path),
                             "epochs_completed": selection["epochs_completed"]})
        classifications[key] = {cohort: value[cohort]["classification"] for cohort in ("all_known", "common_visual_known")}
    for model, seed in product(av.MODELS, av.SEEDS):
        c, d = records["C", model, seed], records["D", model, seed]
        if any(c[k] != d[k] for k in ("validation_keys_sha256", "validation_known_keys_sha256",
                                     "validation_common_visual_keys_sha256")):
            raise ValueError("The two models scored different Validation utterances")
    return classifications, records


def aggregate(rows):
    return {**{key: mean(row[key] for row in rows) for key in METRICS},
            **{f"{key}_sd": stdev(row[key] for row in rows) for key in METRICS}}


def output_rows(audio, model_scores, records):
    common = {"dataset": "MELD", "role": "validation", "status": "complete"}
    for arm, results in audio.items():
        yield {**common, "path": RECIPES[arm], "model": "audio_only_ridge", "cohort": "common_audio_known",
               "aggregate": "fixed_fit", "rows": results["num_samples"], **{k: results[k] for k in METRICS}}
    for model, cohort in product(av.MODELS, ("all_known", "common_visual_known")):
        base = {**common, "model": model, "cohort": cohort}
        scores = {arm: [model_scores[arm, model, seed][cohort] for seed in av.SEEDS] for arm in RECIPES}
        for arm, entries in scores.items():
            path = {**base, "path": RECIPES[arm]}
            for seed, row in zip(av.SEEDS, entries, strict=True):
                proof = records[arm, model, seed]
                yield {**path, "aggregate": "per_seed", "seed": seed, "n_seeds": 1, "rows": row["labeled_rows"],
                       "checkpoint_sha256": proof["checkpoint_sha256"], "chosen_epoch": proof["selected_epoch"],
                       **{k: row[k] for k in METRICS}}
            yield {**path, "aggregate": "mean", "n_seeds": len(entries), "rows": entries[0]["labeled_rows"], **aggregate(entries)}
        differ = [{k: d[k] - c[k] for k in METRICS} for c, d in zip(scores["C"], scores["D"], strict=True)]
        yield {**base, "path": RECIPES["D"], "reference_path": RECIPES["C"], "aggregate": "paired_delta",
               "n_seeds": len(differ), "rows": scores["C"][0]["labeled_rows"], **aggregate(differ)}
    for model in ("audio_only_ridge", *av.MODELS):
        yield {**common, "path": "original_selector_from_wav", "model": model, "aggregate": "unavailable",
               "status": "historical_selector_unrecovered"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    arms = {arm: SimpleNamespace(root=args.stage / f"arm_{arm}", aligned=args.stage / f"arm_{arm}/aligned") for arm in RECIPES}
    cohorts, proof = load_inputs(arms)
    audio = audio_only(cohorts)
    models, records = verified_models(arms)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows(audio, models, records))
    write_json(args.receipt, {**proof, "audio_only": audio, "audio_only_diagnostic": "Train StandardScaler then Ridge alpha=1 lsqr",
                              "five_downstream_seeds": av.SEEDS, "models": {"/".join(map(str, key)): value for key, value in records.items()},
                              "comparison_sha256": sha256(args.output)})


if __name__ == "__main__":
    main()
