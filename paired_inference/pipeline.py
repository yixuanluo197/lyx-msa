"""Compare raw-extracted pairs with the same frozen graph model and dialogue context."""

from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audio_visual_reconstruction import downstream as av, downstream_data as data
from downstream_v2 import run
from downstream_v2.evaluate import load_selected
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256
from hybrid_feature_reproduction import evaluate as history, train

from .manifest import MODALITIES


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "validation_protocol.json"
SIZES = {
    "IEMOCAP": {"text": (4, 1024), "audio": (1582,), "visual": (342,)},
    "MELD": {"text": (4, 1024), "audio": (300,), "visual": (342,)},
}


@dataclass(frozen=True)
class Features:
    values: np.ndarray
    valid: np.ndarray
    reasons: np.ndarray

    def verify(self, n, shape):
        if (self.values.shape != (n, *shape) or self.values.dtype != np.float32 or not np.isfinite(self.values).all()
                or self.valid.shape != (n,) or self.valid.dtype != np.bool_ or self.reasons.shape != (n,)
                or self.reasons.dtype.kind != "U" or np.any(self.valid == (self.reasons != ""))
                or np.any(self.values[~self.valid] != 0)
                or not np.any(self.values.reshape(n, -1) != 0, axis=1)[self.valid].all()):
            raise ValueError("Feature shapes, mask or invalid placeholders differ from the signed layout")
        return self

    def masked(self, limit):
        if limit.shape != self.valid.shape or limit.dtype != np.bool_ or np.any(limit & ~self.valid):
            raise ValueError("A frozen mask cannot admit a missing extracted observation")
        shape = (len(limit),) + (1,) * (self.values.ndim - 1)
        return Features(np.where(limit.reshape(shape), self.values, np.float32(0)), limit,
                        np.where(self.valid & ~limit, "outside_common_availability", self.reasons))


def digest_arrays(*args):
    value = hash_bytes()
    for x in args:
        a = np.ascontiguousarray(x)
        value.update(f"{a.shape}:{a.dtype.str}:".encode())
        value.update(a.tobytes())
    return value.hexdigest()


def max_error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Comparisons require two aligned finite arrays")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)), initial=0))


def from_worker(path, wanted_keys, dataset, modality):
    with np.load(path, allow_pickle=False) as source:
        keys = [history.source_key(*k) for k in zip(*(source[field] for field in
                ("dialogue_id", "utterance_id", "source_utterance_index")), strict=True)]
        if keys != wanted_keys:
            raise ValueError(f"{dataset}/{modality}: worker changed utterance identity/order")
        clean = Features(source["clean"], source["valid"], source["missing_reason"])
        valid = source["corrupted_valid"] if "corrupted_valid" in source else source["valid"]
        reasons = source["corrupted_missing_reason"] if "corrupted_missing_reason" in source else source["missing_reason"]
        changed = Features(source["corrupted"], valid, reasons)
    return tuple(x.verify(len(wanted_keys), SIZES[dataset][modality]) for x in (clean, changed))


def eligibility(condition, label_mask, clean, changed):
    """Return one scoring mask applied to both members, independently of loss masks."""
    keep = np.array(label_mask, dtype=np.bool_, copy=True)
    for mode in condition:
        keep &= clean[mode].valid & changed[mode].valid
    return keep


def restrict_pair(lanes, registered, shape, target_idx, changed_modes, contextual_audio):
    """Require matching raw availability and exact peers outside the declared dependency range."""
    clean, changed, summary = {}, {}, {}
    for mode, (first, edited) in lanes.items():
        reference = registered[mode]
        if mode not in changed_modes:
            edited = first
        if not np.array_equal(first.valid, edited.valid) or not np.array_equal(first.reasons, edited.reasons):
            raise ValueError(f"{mode}: corruption changes availability; fixed-cohort acceptance is blocked")
        first, edited = first.masked(reference.valid), edited.masked(reference.valid)
        clean[mode], changed[mode] = first, edited
        delta = (first.values != changed[mode].values).reshape(shape, -1).any(axis=1)
        expected_range = set(range(shape)) if mode == "audio" and contextual_audio else {target_idx}
        if mode in changed_modes:
            if not edited.valid[target_idx] or not delta[target_idx] or not set(np.flatnonzero(delta)).issubset(expected_range):
                raise ValueError(f"{mode}: target or changed feature dependency range is invalid")
        elif delta.any():
            raise ValueError(f"{mode}: an untargeted feature changed")
        summary[mode] = {"changed_rows": np.flatnonzero(delta).tolist(), "observed_rows": int(first.valid.sum()),
                         "clean_features_sha256": digest_arrays(first.values, first.valid),
                         "corrupted_features_sha256": digest_arrays(changed[mode].values, changed[mode].valid)}
    return clean, changed, summary


def frozen_validation(group, dialogue_id):
    dataset = group["dataset"]
    aligned = Path(group["aligned"])
    _, manifest = data.read_manifest(aligned)
    if sha256(aligned / data.MANIFEST) != group["tv_alignment"]["sha256"]:
        raise ValueError("Historical input lineage differs from the audited release")
    items = data.prepare("validation", "D", dataset, aligned=aligned, validation_common=True)
    pos, = [i for i, item in enumerate(items) if item["dialogue_id"] == dialogue_id]
    item = items[pos]
    keys = history.ordered_keys([item])
    metadata, inputs, _ = data._merge(dataset, "validation", manifest)
    lookup = {
        history.source_key(*key): i for i, key in enumerate(zip(*(metadata[k] for k in data.hybrid.TEXT_KEYS), strict=True))
    }
    rows = [lookup[k] for k in keys]
    raw = {mode: inputs[mode]["rebuilt"][rows] for mode in data.MODALITIES}
    raw["text"] = item["features"]["text"].numpy()
    registered = {mode: Features(item["features"][mode].numpy(), item["valid"][mode].numpy(), item["missing_reason"][mode])
                  for mode in MODALITIES}
    return items, pos, keys, raw, registered


def inject(item, extracted):
    updated = dict(item)
    updated["features"] = {mode: torch.from_numpy(feature.values) for mode, feature in extracted.items()}
    updated["valid"] = {mode: torch.from_numpy(feature.valid) for mode, feature in extracted.items()}
    updated["missing_reason"] = {mode: feature.reasons for mode, feature in extracted.items()}
    return updated


@torch.inference_mode()
def replay_dialogue(model, adapter, config, device, items, index, case):
    lo = index // config["batch_size"] * config["batch_size"]
    hi = min(len(items), lo + config["batch_size"])
    batch_items = items[lo:hi].copy()
    batch_items[index - lo] = case
    batch, = train.official_batches(batch_items, range(len(batch_items)), config, device)
    logits = run.check_logits(adapter.forward_batch(model, batch), batch, config["classes"])
    logits = logits[index - lo, batch["umask"][index - lo]]
    logs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    if not np.isfinite(logs).all() or not np.allclose(np.exp(logs.astype(np.float64)).sum(axis=1), 1, atol=2e-6, rtol=0):
        raise ValueError("Frozen logits did not produce normalized probabilities")
    return logits.cpu().numpy(), logs


def load_frozen(group, model_name, seed, device):
    dataset, arm = group["dataset"], group["arm"]
    source = group["seeds"][str(seed)][model_name]
    root, aligned = Path(group["root"]), Path(group["aligned"])
    args = SimpleNamespace(root=root, aligned=aligned)
    checkpoint, selection = av.selected(args, arm, dataset, model_name, seed)
    if (sha256(checkpoint) != source["checkpoint_sha256"]
            or sha256(checkpoint.parent / "effective.json") != source["effective_config_sha256"]
            or sha256(checkpoint.parent / "selection.json") != source["selection_sha256"]
            or selection["selected_epoch"] != source["selected_epoch"] or selection["test_labels_read"]):
        raise ValueError("The model/configuration is not the original Validation-selected freeze")
    with av.inherited_trainer(dataset):
        config = av.configuration(arm, model_name, seed, dataset)
    effective = read_json(checkpoint.parent / "effective.json")
    if any(effective[k] != v for k, v in config.items()):
        raise ValueError("Registered model architecture differs from its historical configuration")
    adapter = av.adapter_for(arm, model_name)
    run.seed_everything(seed)
    network = load_selected(adapter.build_model(dataset, config).to(device), checkpoint, selection).requires_grad_(False)
    published = av.run_dir(args, "pretest", arm, dataset, model_name, seed) / "validation_predictions.npz"
    if sha256(published) != source["validation_predictions_sha256"]:
        raise ValueError("Frozen Validation predictions changed")
    return network, adapter, config, published, source


def archived_logits(path, keys):
    with np.load(path, allow_pickle=False) as prediction:
        archived = [history.source_key(*k) for k in zip(*(prediction[field] for field in data.hybrid.TEXT_KEYS), strict=True)]
        if len(archived) != len(set(archived)):
            raise ValueError("Duplicate archived Validation utterance")
        ix = {key: row for row, key in enumerate(archived)}
        return prediction["log_probabilities"][[ix[k] for k in keys]]
