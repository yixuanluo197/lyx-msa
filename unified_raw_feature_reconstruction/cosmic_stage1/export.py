"""Export frozen COSMIC text only. Smoke or complete canonical text roles."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


CANONICAL_SHA256 = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
COSMIC_COMMIT = "6128ca20e9c736605cce7e99d5d95db0356c35f5"
V2_INFERENCE_SHA256 = "bcd3646310056cc6a2eb9b3a5e3c9ddeb8bb329677eeee82eb92fb107e3ee271"
OFFICIAL_SOURCE_SHA256 = {
    "IEMOCAP": "f995e79b32182416330903056354a9a73ece111cd2c88c285800abda33d08481",
    "MELD": "733e109e72ed22b7ca34a8ca488b30229c8e17d6c3f95b3828646f2469f5f5d4",
}
TOKENIZER_SHA256 = {
    "dict.txt": "2c31c5b236661067fe8626775eb995ef5fe808ac87d2ad4a6ddbef68550f5cc6",
    "encoder.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "vocab.bpe": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}
ROLES = {"train": "train.inference.jsonl", "validation": "valid.inference.jsonl"}
ALL_ROLES = (*ROLES, "test")
UNLABELED = {("IEMOCAP", "train"): 51, ("IEMOCAP", "validation"): 1}
LAYERS = (-1, -2, -3, -4)
NO_SUPERVISION = {"label", "label_source", "label_source_sha256", "source_emotion", "emotion"}
RUNTIME = ("3.10.13", "1.13.1+cu117", "1.26.4", "0.12.2")


def file_sha256(path):
    # Fairseq runs in Python 3.10. Keep this independent of the training environment.
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
    return actual


def load_json(path):
    return json.loads(path.read_bytes())


def sealed_test_rows(index, dataset):
    require_sha(index, V2_INFERENCE_SHA256)
    with index.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["dataset"] == dataset and row["split"] == "test":
                yield row


def prepared_rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def verified_dialogues(dataset, role, split, rows):
    """Verify one role's label-free records and canonical order."""
    dialogues = {}
    keys = set()
    masked = 0
    previous = None
    for row in rows:
        key = row["dialogue_id"], row["utterance_id"]
        is_allowed_mask = not row["label_mask"] if role == "test" else row["label_mask"] == (row["fairseq_row"] is not None)
        if (row["dataset"] != dataset or row["split"] != role or NO_SUPERVISION.intersection(row)
                or key in keys or type(row["label_mask"]) is not bool or not isinstance(row["text"], str)
                or not is_allowed_mask):
            raise ValueError(f"Unapproved inference input: {dataset}/{role}/{key}")
        if key[0] in dialogues and key[0] != previous:
            raise ValueError(f"Interleaved dialogue order for {key}")
        keys.add(key)
        masked += not row["label_mask"]
        dialogue = dialogues.setdefault(key[0], [])
        if row["utterance_index"] != len(dialogue):
            raise ValueError(f"Non-contiguous utterance order for {key}")
        dialogue.append(row)
        previous = key[0]
    expected_masked = split["utterance_count"] if role == "test" else UNLABELED.get((dataset, role), 0)
    if list(dialogues) != split["dialogue_ids"] or len(keys) != split["utterance_count"] or masked != expected_masked:
        raise ValueError(f"Canonical Dialogue IDs, utterance count or unknown-label mask mismatch: {dataset}/{role}")
    return list(dialogues.values())


def select_dialogue(dataset, role, dialogues):
    if (dataset, role) == ("IEMOCAP", "validation"):
        return next(rows for rows in dialogues if any(not row["label_mask"] for row in rows))
    return dialogues[0]


def process_text(dataset, raw_text):
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ").strip()
    return text.encode("ascii", errors="ignore").decode("utf-8") if dataset == "MELD" else text


def load_model(checkpoint, data_bin, assets, device="cpu"):
    from fairseq.models.roberta import RobertaModel

    model = RobertaModel.from_pretrained(
        str(checkpoint.parent), checkpoint_file=checkpoint.name, data_name_or_path=str(data_bin),
        bpe="gpt2", gpt2_encoder_json=str(assets / "encoder.json"), gpt2_vocab_bpe=str(assets / "vocab.bpe"),
    ).to(device).float().eval().requires_grad_(False)
    if (model.training or model.task.source_dictionary.pad() != 1
            or model.task.source_dictionary.bos() != 0 or model.task.source_dictionary.eos() != 2
            or any(parameter.requires_grad for parameter in model.parameters())):
        raise ValueError("Expected a frozen model with the COSMIC RoBERTa dictionary")
    return model


def extract(model, dataset, rows):
    import numpy as np
    import torch
    from fairseq.data.data_utils import collate_tokens

    raw = [row["text"] for row in rows]
    processed = [process_text(dataset, text) for text in raw]
    tokens = [model.encode(text) for text in processed]
    truncated = sum(len(sequence) > 512 for sequence in tokens)
    # EOS-preserving position cap specified by the frozen LYX plan.
    tokens = [torch.cat((sequence[:511], sequence[-1:])) if len(sequence) > 512 else sequence for sequence in tokens]
    batch = collate_tokens(tokens, pad_idx=1)
    with torch.inference_mode():
        hidden = model.extract_features(batch, return_all_hiddens=True)
        if len(hidden) not in (24, 25):
            raise ValueError(f"Expected a 24-layer encoder, got {len(hidden)} returned states")
        features = torch.stack([hidden[layer][:, 0, :] for layer in LAYERS], dim=1).cpu().float().numpy()
    if features.shape != (len(rows), 4, 1024) or not np.isfinite(features).all():
        raise ValueError("Expected finite float32 [N,4,1024] BOS representations")
    return {
        "features": features,
        "dialogue_id": np.asarray([row["dialogue_id"] for row in rows]),
        "utterance_id": np.asarray([row["utterance_id"] for row in rows]),
        "utterance_index": np.asarray([row["utterance_index"] for row in rows], dtype=np.int64),
        "source_utterance_index": np.asarray([row["source_utterance_index"] for row in rows], dtype=np.int64),
        "valid": np.ones(len(rows), dtype=np.bool_),
        "missing_reason": np.full(len(rows), "", dtype="<U1"),
        "label_mask": np.asarray([row["label_mask"] for row in rows], dtype=np.bool_),
        "text_source_sha256": np.asarray([row["text_source_sha256"] for row in rows]),
        "raw_text_sha256": np.asarray([sha256(text.encode("utf-8")).hexdigest() for text in raw]),
        "processed_text_sha256": np.asarray([sha256(text.encode("utf-8")).hexdigest() for text in processed]),
    }, truncated


def write_role(out, model, dataset, role, dialogues, sample, full):
    import numpy as np

    first, sample_truncated = extract(model, dataset, sample)
    repeated, repeated_truncated = extract(model, dataset, sample)
    if (sample_truncated != repeated_truncated
            or any(not np.array_equal(values, repeated[name]) for name, values in first.items())):
        raise ValueError(f"Non-repeating frozen extraction for {dataset}/{role}")
    arrays = first
    truncated = sample_truncated
    if full:
        batches = []
        truncated = 0
        for index, rows in enumerate(dialogues, start=1):
            values, count = (first, sample_truncated) if rows is sample else extract(model, dataset, rows)
            truncated += count
            batches.append(values)
            if index % 50 == 0:
                print(f"{dataset}/{role}: {index}/{len(dialogues)} dialogue batches", flush=True)
        arrays = {name: np.concatenate([batch[name] for batch in batches], axis=0) for name in first}
    path = out / f"{role}.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as result:
        if (set(result.files) != arrays.keys() or result["features"].dtype != np.float32
                or any(not np.array_equal(result[name], values) for name, values in arrays.items())):
            raise ValueError(f"Serialization changed frozen features or metadata: {path}")
    return {
        "dialogues": len(dialogues) if full else 1,
        "utterances": len(arrays["utterance_id"]),
        "supervision_disabled_rows": int((~arrays["label_mask"]).sum()),
        "truncated_utterances": truncated,
        "shape": list(arrays["features"].shape),
        "dtype": str(arrays["features"].dtype),
        "repeat_dialogue_id": sample[0]["dialogue_id"],
        "repeat_utterances": len(sample),
        "repeat_bitwise_equal": True,
        "repeat_max_absolute_error": 0.0,
        "file": path.name,
        "sha256": file_sha256(path),
    }


def verify_freeze(path, expected, dataset, receipt, training_receipt_sha):
    def is_sha256(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)

    freeze_sha = require_sha(path, expected)
    freeze = load_json(path)
    if (freeze["status"] != "FROZEN_FOR_STAGE1_TEXT_FORWARD" or freeze["test_labels_used"] is not False
            or set(freeze["datasets"]) != set(OFFICIAL_SOURCE_SHA256)
            or not is_sha256(freeze["non_text_freeze_audit_sha256"])):
        raise ValueError("Test export requires the two complete text freezes and the four non-text asset audit")
    for record in freeze["datasets"].values():
        if (record["completed_epochs"] != 30
                or not all(is_sha256(record[key]) for key in ("best_sha256", "last_sha256", "training_receipt_sha256"))):
            raise ValueError("Frozen text weights or training receipt not fully specified")
    record = freeze["datasets"][dataset]
    if (record["best_sha256"] != receipt["best_checkpoint"]["sha256"]
            or record["last_sha256"] != receipt["last_checkpoint"]["sha256"]
            or record["training_receipt_sha256"] != training_receipt_sha):
        raise ValueError("This dataset's training receipt or checkpoint differs from Test freeze register")
    return freeze_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=OFFICIAL_SOURCE_SHA256, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cosmic-assets", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--training-receipt", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--roles", choices=ALL_ROLES, nargs="+", default=list(ROLES))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--test-inference-index", type=Path)
    parser.add_argument("--freeze-receipt", type=Path)
    parser.add_argument("--freeze-receipt-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.checkpoint.name != "checkpoint_best.pt" or args.output.exists():
        parser.error("Expected checkpoint_best.pt and a new output directory")
    if len(set(args.roles)) != len(args.roles):
        parser.error("Roles must be distinct")
    test_requested = "test" in args.roles
    if test_requested and (args.mode != "full" or not all(
            (args.test_inference_index, args.freeze_receipt, args.freeze_receipt_sha256))):
        parser.error("Test is available only in full text-only export with a sealed freeze and the V2 inference index")
    receipt = load_json(args.training_receipt)
    best = receipt["best_checkpoint"]
    if (receipt["dataset"] != args.dataset or receipt["canonical_sha256"] != CANONICAL_SHA256
            or receipt["last_checkpoint"]["epoch"] != 30 or not 1 <= best["epoch"] <= 30
            or not 0 <= best["validation_accuracy"] <= 100 or best["sha256"] != args.checkpoint_sha256):
        raise ValueError("Extraction requires a verified 30-epoch Validation-selected train receipt")
    training_receipt_sha = file_sha256(args.training_receipt)
    freeze_sha = None
    if test_requested:
        freeze_sha = verify_freeze(args.freeze_receipt, args.freeze_receipt_sha256, args.dataset, receipt, training_receipt_sha)
    canonical_sha = require_sha(args.canonical, CANONICAL_SHA256)
    splits = load_json(args.canonical)["datasets"][args.dataset]["splits"]
    prepared_path = args.prepared / "PREPARATION_RECEIPT.json"
    prepared = load_json(prepared_path)
    if (prepared["dataset"] != args.dataset or prepared["canonical_sha256"] != canonical_sha
            or prepared["test_labels_accessed"] is not False or prepared["test_binaries_created"] is not False):
        raise ValueError("Preparation receipt dataset or Canonical hash mismatch")
    prepared_hashes = prepared["prepared_file_sha256"]
    assets = dict(TOKENIZER_SHA256)
    assets[f"roberta_feature_extract_{args.dataset.lower()}.py"] = OFFICIAL_SOURCE_SHA256[args.dataset]
    for name, expected in assets.items():
        require_sha(args.cosmic_assets / name, expected)
    inputs = {}
    for name in ("data-bin/input0/dict.txt", "data-bin/label/dict.txt"):
        inputs[name] = require_sha(args.prepared / name, prepared_hashes[name])
    checkpoint_sha = require_sha(args.checkpoint, args.checkpoint_sha256)
    role_dialogues = {}
    for role in args.roles:
        if role == "test":
            inputs["V2/inference_inputs.jsonl"] = V2_INFERENCE_SHA256
            rows = sealed_test_rows(args.test_inference_index, args.dataset)
        else:
            name = ROLES[role]
            path = args.prepared / name
            inputs[name] = require_sha(path, prepared_hashes[name])
            rows = prepared_rows(path)
        role_dialogues[role] = verified_dialogues(args.dataset, role, splits[role], rows)

    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import fairseq
    import numpy as np
    import torch

    runtime = sys.version.split()[0], torch.__version__, np.__version__, fairseq.__version__
    if runtime != RUNTIME:
        raise ValueError(f"Unexpected frozen Fairseq runtime: {runtime!r}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = load_model(args.checkpoint, args.prepared / "data-bin", args.cosmic_assets, args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".cosmic-export-", dir=args.output.parent) as scratch:
        out = Path(scratch) / "ready"
        out.mkdir()
        results = {
            role: write_role(out, model, args.dataset, role, dialogues,
                             select_dialogue(args.dataset, role, dialogues), args.mode == "full")
            for role, dialogues in role_dialogues.items()
        }
        metadata = {
            "dataset": args.dataset,
            "official_cosmic_commit": COSMIC_COMMIT,
            "official_cosmic_and_tokenizer_sha256": assets,
            "checkpoint_best_sha256": checkpoint_sha,
            "last_completed_epoch": receipt["last_checkpoint"]["epoch"],
            "best_epoch": best["epoch"],
            "validation_accuracy": best["validation_accuracy"],
            "training_receipt_sha256": training_receipt_sha,
            "preparation_receipt_sha256": file_sha256(prepared_path),
            "test_freeze_receipt_sha256": freeze_sha,
            "test_labels_used": False,
            "canonical_sha256": canonical_sha,
            "input_sha256": inputs,
            "exporter_sha256": file_sha256(Path(__file__)),
            "runtime": {
                "python": sys.version.split()[0], "torch": torch.__version__,
                "numpy": np.__version__, "fairseq": fairseq.__version__,
            },
            "execution": {
                "device": args.device, "dtype": "float32", "threads": 4, "parameters_frozen": True,
                "layers": list(LAYERS), "position": "BOS", "max_positions": 512, "pad_index": 1,
                "batching": "one complete canonical dialogue per forward, as in official COSMIC",
                "sample_selection": "first canonical dialogue except first IEMOCAP Validation dialogue with an unknown label",
                "preprocessing": "canonical source, line breaks as spaces, strip, MELD ASCII ignore, cap tokens and keep final EOS",
                "repeat": "two independent complete padded forward calls with the same frozen model",
                "roles": args.roles, "mode": args.mode,
            },
            "samples": results,
        }
        (out / "BOS_EXPORT_RECEIPT.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out.rename(args.output)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
