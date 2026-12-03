"""Measure fixed IEMOCAP M³Net input ablations and Train-only ridge probes."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.linear_model import RidgeClassifier
import torch

from downstream_v2.data import prepare_dialogues
from downstream_v2.metrics import CLASSES
from downstream_v2.run import FEATURES, MANIFEST, PROTOCOL, batches, device, seed_everything
from extractor_reconstruction_v2.full_generation.store import sha256
from scripts.evaluate_checkpoint import classification_metrics


DATASET = "IEMOCAP"
MODALITIES = ("text", "audio", "visual")
COMBINATIONS = tuple(combo for n in (1, 2, 3) for combo in combinations(MODALITIES, n))
CLASSES = CLASSES[DATASET]


def role_arrays(items):
    labels = np.concatenate([x["labels"].numpy() for x in items])
    known = np.concatenate([x["label_mask"].numpy() for x in items])
    values = {name: np.concatenate([x["features"][name].numpy() for x in items]) for name in MODALITIES}
    valid = {name: np.concatenate([x["valid"][name].numpy() for x in items]) for name in MODALITIES}
    return labels, known, values, valid


def matrix_rows(y, known, predictions, valid, *, method, combo, seed, checkpoint=""):
    results = []
    for slice_name, mask in (("all_known", known), ("visual_observed", known & valid["visual"]),
                             ("visual_absent", known & ~valid["visual"])):
        values = classification_metrics(y[mask], predictions[mask], CLASSES)
        results.append({"method": method, "features": "+".join(combo), "seed": seed, "split": "validation",
                        "subset": slice_name, "rows_scored": int(mask.sum()), "accuracy_pct": values["accuracy"],
                        "weighted_f1_pct": values["weighted_f1"], "macro_f1_pct": values["macro_f1"],
                        "checkpoint_sha256": checkpoint})
    return results


def ridge_rows(train, validation):
    y, known, features, valid = train
    yv, knownv, featuresv, validv = validation
    left, right = {}, {}
    for name in MODALITIES:
        x = features[name].mean(axis=1) if name == "text" else features[name]
        xv = featuresv[name].mean(axis=1) if name == "text" else featuresv[name]
        fit = valid[name] & known
        mu = x[fit].mean(axis=0, dtype=np.float64)
        std = x[fit].std(axis=0, dtype=np.float64)
        std[std < 1e-8] = 1
        # Equal expected total coordinate energy per modality after Train standardization.
        def transform(values, observed):
            out = np.zeros_like(values, dtype=np.float64)
            out[observed] = (values[observed] - mu) / (std * np.sqrt(x.shape[1]))
            return out

        left[name] = transform(x, valid[name])
        right[name] = transform(xv, validv[name])
    results = []
    for combo in COMBINATIONS:
        estimator = RidgeClassifier(alpha=1.0, solver="cholesky")
        estimator.fit(np.concatenate([left[name][known] for name in combo], axis=1), y[known])
        pred = estimator.predict(np.concatenate([right[name] for name in combo], axis=1))
        results.extend(matrix_rows(yv, knownv, pred, validv, method="train_only_ridge_probe", combo=combo, seed="fixed"))
    return results


@torch.inference_mode()
def masked_rows(args, plan, validation, validation_arrays, location):
    from downstream_v2 import m3net_adapter
    from downstream_v2.evaluate import load_selected, selection

    labels, known, _, valid = validation_arrays
    feature_sha = sha256(args.manifest)
    results = []
    for seed in plan["seeds"]:
        seed_everything(seed)
        config = {**plan["base"], **plan["dataset"][DATASET]}
        checkpoint, receipt = selection(args.runtime, "m3net", DATASET, seed, feature_sha)
        model = load_selected(m3net_adapter.build_model(DATASET, config).to(location), checkpoint, receipt)
        outputs = {combo: [] for combo in COMBINATIONS}
        for batch in batches(validation, range(len(validation)), config, location):
            for combo in COMBINATIONS:
                observed = {name: mask if name in combo else torch.zeros_like(mask)
                            for name, mask in batch["modality_valid"].items()}
                predicted = model({**batch, "modality_valid": observed})["logits"][batch["umask"]]
                if not torch.isfinite(predicted).all():
                    raise ValueError(f"Non-finite diagnostic logits: {seed}, {combo}")
                outputs[combo].append(predicted.argmax(dim=-1).cpu().numpy())
        for combo, pieces in outputs.items():
            predictions = np.concatenate(pieces)
            rows = matrix_rows(labels, known, predictions, valid, method="frozen_m3net_modality_mask", combo=combo,
                               seed=seed, checkpoint=receipt["checkpoint_sha256"])
            if combo == MODALITIES and abs(rows[0]["weighted_f1_pct"] / 100 - receipt["selected_validation_weighted_f1"]) > 1e-7:
                raise ValueError(f"Full-modality Validation score drifted for {seed}")
            results.extend(rows)
    return results


def paired_summary(rows):
    for combo in COMBINATIONS:
        for subset in ("all_known", "visual_observed", "visual_absent"):
            cohort = [x for x in rows if x["features"] == "+".join(combo) and x["subset"] == subset]
            row = {**cohort[0], "seed": "three_seed_mean", "checkpoint_sha256": ""}
            for metric in ("accuracy", "weighted_f1", "macro_f1"):
                vals = [x[f"{metric}_pct"] for x in cohort]
                row[f"{metric}_pct"] = mean(vals)
                row[f"{metric}_sd_pp"] = stdev(vals)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    location, gpu = device(args.host_gpu, args.gpu_uuid)
    plan = json.loads(PROTOCOL.read_text())
    seed_everything(plan["seeds"][0])
    train, validation = (prepare_dialogues(args.features, args.manifest, DATASET, role)
                         for role in ("train", "validation"))
    train_arrays, validation_arrays = role_arrays(train), role_arrays(validation)
    frozen = masked_rows(args, plan, validation, validation_arrays, location)
    rows = frozen + list(paired_summary(frozen)) + ridge_rows(train_arrays, validation_arrays)
    fields = [*frozen[0], "accuracy_sd_pp", "weighted_f1_sd_pp", "macro_f1_sd_pp"]
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{gpu}: {len(rows)} Validation metric rows, no M³Net/CMERC optimizer steps", flush=True)


if __name__ == "__main__":
    main()
