"""Compare frozen scaler A and official controls with fresh B Validation predictions."""

import argparse
import csv
from itertools import product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from scipy.stats import t

from audio_visual_reconstruction import downstream as av, downstream_data as data
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256, write_json
from hybrid_feature_reproduction import data as hybrid_data, evaluate as hybrid_eval
from scripts.evaluate_checkpoint import classification_metrics, dataset_config


BASE = REPO / "meld_audio_official_recovery/MELD_AUDIO_FINAL_MANIFEST.json"
GROUPS = {"official_cache": "C", "standard_a": "D", "minmax_b": "D"}
COHORTS = {"all_known": 1109, "common_audio_known": 1108, "common_visual_known": 421}
METRICS = ("accuracy", "weighted_f1", "macro_f1")
FIELDS = ("dataset", "role", "model", "cohort", "group", "reference", "aggregate", "seed", "n_seeds", "rows",
          *METRICS, *(f"{field}_sd" for field in METRICS), "paired_w_f1_ci95_low", "paired_w_f1_ci95_high",
          "positive_w_f1_pairs", "checkpoint_sha256", "validation_predictions_sha256")
PAIRS = (("minmax_b", "standard_a"), ("standard_a", "official_cache"), ("minmax_b", "official_cache"))


def controls(stage, baseline):
    previous = Path(baseline["runtime_directory"])
    roots = {"official_cache": previous / "arm_C", "standard_a": previous / "arm_D", "minmax_b": stage / "arm_B"}
    return {group: SimpleNamespace(root=path, aligned=path / "aligned") for group, path in roots.items()}


def fixed_inputs(groups):
    manifests = {group: data.read_manifest(args.aligned)[1] for group, args in groups.items()}
    for group, args in groups.items():
        manifest = manifests[group]
        if (manifest["purpose"] != "bridge" or manifest["eligible"] != ["MELD"]
                or any(Path(values["test_path"]).exists() for values in manifest["sources"].values())
                or (args.root / av.LOCK_NAME).exists() or (args.root / av.LABEL_NAME).exists()):
            raise ValueError(f"{group}: comparison requires a Validation-only input seal")
    a = manifests["standard_a"]
    if any(m["reference"] != a["reference"] for m in manifests.values()):
        raise ValueError("The released alignment or COSMIC text source changed")
    validation = None
    for role in data.SELECTION_ROLES:
        identity = f"MELD/{role}"
        if any(m["sources"]["MELD/visual"][role] != a["sources"]["MELD/visual"][role]
               or m["coverage"][identity] != a["coverage"][identity] for m in manifests.values()):
            raise ValueError(f"{role}: visual input or a matched availability mask changed")
        common = data.prepare(role, "D", "MELD", aligned=groups["standard_a"].aligned, validation_common=True)
        for group in ("official_cache", "minmax_b"):
            changed = data.prepare(role, GROUPS[group], "MELD", aligned=groups[group].aligned, validation_common=True)
            for left, right in zip(common, changed, strict=True):
                if any(not np.array_equal(left[k], right[k]) for k in ("dialogue_id", "utterance_ids", "utterance_indices",
                                                                        "labels", "label_mask", "speakers")):
                    raise ValueError(f"{group}/{role}: labels, speaker order or row identities changed")
                if any(not np.array_equal(left["features"][k], right["features"][k]) for k in ("text", "visual")):
                    raise ValueError(f"{group}/{role}: the text or visual tensor changed")
                if any(not np.array_equal(left["valid"][k], right["valid"][k]) for k in ("text", "visual", "audio")):
                    raise ValueError(f"{group}/{role}: one of the three modality masks changed")
        if role == "validation":
            validation = common
    labels = np.concatenate([item["labels"].numpy() for item in validation])
    valid = {m: np.concatenate([item["valid"][m].numpy() for item in validation]) for m in ("audio", "visual")}
    masks = {"all_known": labels >= 0, "common_audio_known": (labels >= 0) & valid["audio"],
             "common_visual_known": (labels >= 0) & valid["visual"]}
    if {k: int(mask.sum()) for k, mask in masks.items()} != COHORTS:
        raise ValueError("Unexpected Verification cohort counts")
    proof = {"canonical_sha256": CANONICAL_SHA, "cohorts": COHORTS,
             "all_inputs_except_audio_vectors_equal": True, "coverage": a["coverage"], "reference": a["reference"],
             "visual": {role: a["sources"]["MELD/visual"][role] for role in data.SELECTION_ROLES},
             "standard": {role: a["sources"]["MELD/audio"][role] for role in data.SELECTION_ROLES},
             "minmax": {role: manifests["minmax_b"]["sources"]["MELD/audio"][role] for role in data.SELECTION_ROLES},
             "test_opened": False}
    return hybrid_eval.ordered_keys(validation), labels, masks, proof


def score(groups, baseline, expected_keys, labels, masks):
    scores, records = {}, {}
    names = dataset_config("MELD").class_names
    for group, model, seed in product(groups, av.MODELS, av.SEEDS):
        args, arm = groups[group], GROUPS[group]
        if not (args.root / "VALIDATION_COMPLETED_AT").is_file():
            raise ValueError(f"Incomplete Validation receipt for {group}")
        receipt = av.checkpoint_record(args, arm, "MELD", model, seed)
        checkpoint, selection = av.selected(args, arm, "MELD", model, seed)
        if selection["epochs_completed"] != 40 or selection["test_labels_read"]:
            raise ValueError(f"Unexpected budget or Test usage: {group}/{model}/{seed}")
        if group != "minmax_b":
            previous = baseline["comparison"]["models"][f"{arm}/{model}/{seed}"]
            if any(previous[k] != v for k, v in receipt.items()):
                raise ValueError(f"Pinned baseline changed: {group}/{model}/{seed}")
        folder = av.run_dir(args, "pretest", arm, "MELD", model, seed)
        metrics = read_json(folder / "validation_metrics.json")
        with np.load(folder / "validation_predictions.npz", allow_pickle=False) as recorded:
            keys = [hybrid_eval.source_key(*k) for k in zip(*(recorded[field] for field in hybrid_data.TEXT_KEYS), strict=True)]
            if (keys != expected_keys or not np.array_equal(recorded["known"], masks["all_known"])
                    or not np.array_equal(recorded["common_visual_known"], masks["common_visual_known"])):
                raise ValueError(f"Saved prediction cohort differs for {group}/{model}/{seed}")
            predictions = recorded["log_probabilities"].argmax(axis=-1)
        for cohort, mask in masks.items():
            result = classification_metrics(labels[mask], predictions[mask], names)
            if cohort in ("all_known", "common_visual_known") and any(
                    not isclose(result[k], metrics[cohort]["classification"][k], abs_tol=1e-10, rel_tol=0) for k in METRICS):
                raise ValueError(f"Stored Validation scores differ for {group}/{model}/{seed}/{cohort}")
            scores[group, model, cohort, seed] = {k: result[k] for k in METRICS}
        records[f"{group}/{model}/{seed}"] = {**receipt, "checkpoint": str(checkpoint), "metrics": str(folder / "validation_metrics.json")}
    return scores, records


def aggregate(rows):
    return {**{field: mean(row[field] for row in rows) for field in METRICS},
            **{f"{field}_sd": stdev(row[field] for row in rows) for field in METRICS}}


def output_rows(scores, records):
    for model, (cohort, size) in product(av.MODELS, COHORTS.items()):
        base = {"dataset": "MELD", "role": "validation", "model": model, "cohort": cohort, "rows": size}
        for group in GROUPS:
            values = [scores[group, model, cohort, seed] for seed in av.SEEDS]
            for seed, point in zip(av.SEEDS, values, strict=True):
                record = records[f"{group}/{model}/{seed}"]
                yield {**base, "group": group, "aggregate": "per_seed", "seed": seed, "n_seeds": 1,
                       "checkpoint_sha256": record["checkpoint_sha256"],
                       "validation_predictions_sha256": record["validation_predictions_sha256"], **point}
            yield {**base, "group": group, "aggregate": "mean", "n_seeds": len(values), **aggregate(values)}
        for group, ref in PAIRS:
            differences = [{k: scores[group, model, cohort, seed][k] - scores[ref, model, cohort, seed][k]
                            for k in METRICS} for seed in av.SEEDS]
            result = aggregate(differences)
            bound = float(t.ppf(.975, len(differences) - 1)) * result["weighted_f1_sd"] / sqrt(len(differences))
            for seed, point in zip(av.SEEDS, differences, strict=True):
                yield {**base, "group": group, "reference": ref, "aggregate": "paired_per_seed", "seed": seed,
                       "n_seeds": 1, **point}
            yield {**base, "group": group, "reference": ref, "aggregate": "paired_mean", "n_seeds": len(differences),
                   **result, "paired_w_f1_ci95_low": result["weighted_f1"] - bound,
                   "paired_w_f1_ci95_high": result["weighted_f1"] + bound,
                   "positive_w_f1_pairs": sum(row["weighted_f1"] > 0 for row in differences)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    baseline = read_json(BASE)
    groups = controls(args.stage.resolve(), baseline)
    keys, labels, masks, proof = fixed_inputs(groups)
    scores, records = score(groups, baseline, keys, labels, masks)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows(scores, records))
    write_json(args.receipt, {**proof, "baseline_sha256": sha256(BASE), "seeds": av.SEEDS, "models": records,
                              "new_trainings": 10, "reused_trainings": 20, "csv_sha256": sha256(args.output)})


if __name__ == "__main__":
    main()
