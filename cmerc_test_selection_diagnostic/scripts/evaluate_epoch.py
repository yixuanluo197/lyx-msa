"""Score required CMERC Test metrics on a fixed historical supervision mask."""

from pathlib import Path

import numpy as np
import torch

from audio_visual_reconstruction import downstream_data as data
from downstream_v2 import metrics, run
from downstream_v2.objectives import classification_loss
from extractor_reconstruction_v2.full_generation.store import read_json
from hybrid_feature_reproduction import evaluate as hybrid, train
from iemocap_denseface_reproduction.evaluate import keys_sha256


def prepare_test(group):
    dataset = group["dataset"]
    items = data.prepare("test", group["arm"], dataset, aligned=Path(group["aligned"]),
                         test_binding=group["test_binding"])
    keys = hybrid.ordered_keys(items)
    if any("labels" in item or item["label_mask"].any() for item in items):
        raise ValueError("A Test feature archive unexpectedly contains observed labels")
    source = data.matches(group["label_file"])
    if source.stat().st_mode & 0o077:
        raise ValueError("Test label permissions differ from the frozen sealed access policy")
    payload = read_json(source)
    if group["label_schema"] == "av":
        target = payload["datasets"][dataset]
        raw = target["raw"]
    elif group["label_schema"] == "meld":
        target = payload
        raw = target["masked"]
    else:
        raise ValueError("Unknown historical Test label format")
    if keys_sha256(keys) != target["keys_sha256"]:
        raise ValueError("Canonical Test features and archived labels are misaligned")
    raw, _ = hybrid.verify_targets(dataset, "test", keys, raw, target["cache"])
    start = 0
    result = []
    for item in items:
        stop = start + len(item["utterance_ids"])
        target_tensor = torch.from_numpy(raw[start:stop].copy())
        result.append(dict(item, labels=target_tensor, label_mask=target_tensor >= 0))
        start = stop
    if start != len(keys):
        raise ValueError("Test batch construction lost a Canonical row")
    return result, keys, raw


@torch.no_grad()
def evaluate_epoch(adapter, model, config, location, test_data):
    items, keys, labels = test_data
    model.eval()
    logs, batch_losses, observed_keys, observed_labels = [], [], [], []
    for batch in train.official_batches(items, range(len(items)), config, location):
        if batch["split"] != "test":
            raise ValueError("Diagnostic scoring requires the registered Test split")
        logits = run.check_logits(adapter.forward_batch(model, batch), batch, config["classes"])
        real = batch["umask"]
        known = batch["label_mask"] & real
        values = torch.log_softmax(logits[real], dim=-1)
        if not torch.isfinite(values).all():
            raise ValueError("CMERC Test log probabilities are nonfinite")
        logs.append(values.cpu().numpy())
        observed_labels.append(batch["labels"][real].cpu().numpy())
        batch_losses.append(float(classification_loss(logits, batch["labels"], known, config["dataset"])))
        for dialogue, utterances, indices in zip(batch["dialogue_ids"], batch["utterance_ids"],
                                                  batch["utterance_indices"], strict=True):
            observed_keys.extend(hybrid.source_key(dialogue, u, i) for u, i in zip(utterances, indices, strict=True))
    if observed_keys != keys or not np.array_equal(np.concatenate(observed_labels), labels):
        raise ValueError("Test evaluation traversal or scoring mask changed")
    values = np.concatenate(logs)
    known = labels >= 0
    scores = metrics.evaluate(labels, np.exp(values.astype(np.float64)), dataset=config["dataset"],
                              label_mask=known, log_probabilities=values)
    classification, calibration = scores["classification"], scores["calibration"]
    summary = {**{field: classification[field] for field in ("accuracy", "weighted_f1", "macro_f1")},
               **{field: calibration[field] for field in ("ece", "mce", "nll", "brier_multiclass")},
               "loss": float(np.mean(batch_losses)), "rows": classification["labeled_rows"]}
    if not all(value is not None and np.isfinite(value) for value in summary.values()):
        raise ValueError("The requested Test metrics must all be finite")
    return summary, values


def select_best(history):
    if not history or [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Expected one result for every consecutive Test epoch")
    values = [row["test"]["weighted_f1"] for row in history]
    if not all(np.isfinite(value) and 0 <= value <= 100 for value in values):
        raise ValueError("Test Weighted-F1 must be a finite percentage")
    return max(history, key=lambda row: row["test"]["weighted_f1"])
