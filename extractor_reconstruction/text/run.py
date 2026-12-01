"""Fit and apply reconstructed COSMIC Fairseq RoBERTa encoders."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

CANONICAL_SHA256 = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
DATASETS = {
    "IEMOCAP": {"labels": 6, "lr": "1e-6", "dropout": "0.2", "cosmic_updates": 4840},
    "MELD": {"labels": 7, "lr": "1e-5", "dropout": "0.1", "cosmic_updates": 9364},
}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def process_text(dataset, text):
    if not isinstance(text, str):
        raise ValueError("utterance text must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ").strip()
    if dataset == "MELD":
        text = text.encode("ascii", errors="ignore").decode("ascii")
    return text


def records(args, role, complete=True):
    if file_sha256(args.canonical) != CANONICAL_SHA256:
        raise ValueError("Canonical Split manifest SHA-256 mismatch")
    split = json.loads(args.canonical.read_bytes())["datasets"][args.dataset]["splits"][role]
    key_order = {key: index for index, key in enumerate(split["dialogue_ids"])}
    selected = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item["dataset"] != args.dataset or item["split"] != role:
                continue
            if role == "test" and any(name in item for name in ("label", "label_source", "label_source_sha256")):
                raise ValueError("Test record carries supervision")
            if item["dialogue_id"] not in key_order:
                raise ValueError(f"Unexpected Dialogue ID: {item['dialogue_id']!r}")
            item["clean_text"] = process_text(args.dataset, item["text"])
            selected.append(item)
    selected.sort(key=lambda row: (key_order[row["dialogue_id"]], row["utterance_index"]))
    identities = {(row["dialogue_id"], row["utterance_id"]) for row in selected}
    if not selected or len(identities) != len(selected):
        raise ValueError("Missing or repeated text identities")
    positions = defaultdict(list)
    for row in selected:
        positions[row["dialogue_id"]].append(row["utterance_index"])
    if any(indices != list(range(len(indices))) for indices in positions.values()):
        raise ValueError("Non-contiguous utterance indices")
    if complete and (list(positions) != split["dialogue_ids"]
                     or len(selected) != split["utterance_count"]):
        raise ValueError("The text manifest does not cover the complete Canonical Split")
    return selected


def fairseq(args, entry, argv):
    subprocess.run([sys.executable, "-m", f"fairseq_cli.{entry}", *map(str, argv)], check=True)


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for role, fs_name in (("train", "train"), ("validation", "valid")):
        rows = records(args, role)
        expected = set(range(DATASETS[args.dataset]["labels"]))
        if any(row.get("label") not in expected and row.get("label") is not None for row in rows):
            raise ValueError(f"{role}: invalid label outside the frozen class ordering")
        known = [row for row in rows if row.get("label") in expected]
        if {row["label"] for row in known} != expected:
            raise ValueError(f"{role}: absent supervised class")
        if args.smoke:
            limit_per_class = 8 if role == "train" else 1
            picked = defaultdict(int)
            subset = []
            for row in known:
                label = row["label"]
                if picked[label] < limit_per_class:
                    subset.append(row)
                    picked[label] += 1
            known = subset
        (args.output / f"{fs_name}.input0").write_text(
            "".join(row["clean_text"] + "\n" for row in known), encoding="utf-8")
        (args.output / f"{fs_name}.label").write_text(
            "".join(str(row["label"]) + "\n" for row in known), encoding="utf-8")
        counts[role] = {"canonical": len(rows), "unknown_excluded": sum(row.get("label") is None for row in rows),
                        "supervised": len(known)}

    for prefix in ("train", "valid"):
        raw = args.output / f"{prefix}.input0"
        subprocess.run([sys.executable, str(args.assets / "cosmic/multiprocessing_bpe_encoder.py"),
                        "--encoder-json", str(args.assets / "cosmic/encoder.json"),
                        "--vocab-bpe", str(args.assets / "cosmic/vocab.bpe"),
                        "--inputs", str(raw), "--outputs", str(raw.with_suffix(".input0.bpe")),
                        "--keep-empty", "--workers", str(args.workers)], check=True)
    bins = args.output / "data-bin"
    for name, suffix, dictionary in (("input0", "input0.bpe", args.assets / "cosmic/dict.txt"),
                                      ("label", "label", None)):
        options = ["--only-source", "--trainpref", args.output / f"train.{suffix}",
                   "--validpref", args.output / f"valid.{suffix}", "--destdir", bins / name,
                   "--workers", args.workers]
        if dictionary is not None:
            options.extend(("--srcdict", dictionary))
        fairseq(args, "preprocess", options)
    write_json(args.output / "input.json", {
        "dataset": args.dataset, "smoke": args.smoke, "counts": counts,
        "canonical_sha256": CANONICAL_SHA256,
        "source_manifest_sha256": file_sha256(args.manifest),
        "prepared_file_sha256": {str(path.relative_to(args.output)): file_sha256(path)
                                 for path in sorted(args.output.rglob("*")) if path.is_file()},
    })


def train(args):
    input_meta = json.loads((args.prepared / "input.json").read_bytes())
    if input_meta["dataset"] != args.dataset or input_meta["smoke"] != args.smoke:
        raise ValueError("Prepared data must belong to the specified dataset and run type")
    for name, sha in input_meta["prepared_file_sha256"].items():
        if file_sha256(args.prepared / name) != sha:
            raise ValueError(f"Prepared file checksum mismatch: {name}")
    config = DATASETS[args.dataset]
    microbatch, accumulation = 8, 4
    updates = ((input_meta["counts"]["train"]["supervised"] + microbatch * accumulation - 1)
               // (microbatch * accumulation)) * 30
    total = 1 if args.smoke else updates
    warmup = 0 if args.smoke else int(total * .06)
    base = args.assets / "roberta.large/model.pt"
    options = [
        args.prepared / "data-bin", "--log-format", "json", "--log-interval", 20,
        "--restore-file", base, "--max-positions", 512, "--batch-size", microbatch,
        "--max-tokens", 5000, "--task", "sentence_prediction", "--reset-optimizer", "--reset-dataloader",
        "--reset-meters", "--required-batch-size-multiple", 1, "--init-token", 0,
        "--separator-token", 2, "--arch", "roberta_large", "--criterion", "sentence_prediction",
        "--num-classes", config["labels"], "--dropout", config["dropout"], "--attention-dropout", .1,
        "--weight-decay", .1, "--optimizer", "adam", "--adam-betas", "(0.9, 0.98)",
        "--adam-eps", "1e-06", "--clip-norm", 0, "--lr-scheduler", "polynomial_decay",
        "--lr", config["lr"], "--total-num-update", total, "--warmup-updates", warmup,
        "--max-epoch", 1 if args.smoke else 30, "--best-checkpoint-metric", "accuracy",
        "--maximize-best-checkpoint-metric", "--find-unused-parameters", "--shorten-method", "truncate",
        "--update-freq", accumulation, "--no-epoch-checkpoints", "--save-dir", args.output,
        "--seed", 1, "--ddp-backend", "legacy_ddp", "--distributed-world-size", 1,
    ]
    if args.smoke:
        options.extend(("--max-update", 1, "--validate-interval-updates", 1, "--log-interval", 1))
    if args.fp16:
        options.extend(("--fp16", "--memory-efficient-fp16"))
    config_path = args.output / "train_config.json"
    provenance = {
        "dataset": args.dataset, "smoke": args.smoke, "argv": list(map(str, options)),
        "initialization_sha256": file_sha256(base), "canonical_sha256": CANONICAL_SHA256,
        "prepared_metadata_sha256": file_sha256(args.prepared / "input.json"),
        "initial_asset_manifest_sha256": file_sha256(args.assets / "asset_manifest.json"),
        "code_sha256": file_sha256(Path(__file__)),
        "host": os.uname().nodename, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "assigned_gpu_uuid": os.environ.get("LYX_TEXT_GPU_UUID"),
        "assigned_gpu_pci": os.environ.get("LYX_TEXT_GPU_PCI"),
        "cosmic_original_updates": config["cosmic_updates"], "scheduled_updates": total,
    }
    if args.resume:
        if not (args.output / "checkpoint_last.pt").is_file():
            raise ValueError("A resumable checkpoint_last.pt is required")
        if (args.output / "checkpoint_receipt.json").exists():
            raise ValueError("This formal run already completed")
        registered = json.loads(config_path.read_bytes())
        for key in ("dataset", "smoke", "argv", "initialization_sha256", "canonical_sha256",
                    "prepared_metadata_sha256", "initial_asset_manifest_sha256", "code_sha256"):
            if registered[key] != provenance[key]:
                raise ValueError(f"Cannot resume with incompatible {key}")
        options = [value for value in options if value not in
                   ("--reset-optimizer", "--reset-dataloader", "--reset-meters")]
        options[options.index("--restore-file") + 1] = args.output / "checkpoint_last.pt"
        write_json(args.output / f"resume_{time.time_ns()}.json", {
            "argv": list(map(str, options)), "host": provenance["host"],
            "cuda_visible_devices": provenance["cuda_visible_devices"],
            "checkpoint_last_sha256": file_sha256(args.output / "checkpoint_last.pt"),
        })
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(config_path, provenance)
    print("Fairseq train configuration:", config_path, flush=True)
    fairseq(args, "train", options)
    best = args.output / "checkpoint_best.pt"
    write_json(args.output / "checkpoint_receipt.json", {
        "dataset": args.dataset, "smoke": args.smoke, "selection": "canonical_validation_accuracy",
        "sha256": file_sha256(best), "checkpoint": best.name, "canonical_sha256": CANONICAL_SHA256,
        "train_config_sha256": file_sha256(args.output / "train_config.json"),
    })


def verify_bundle(args, receipt):
    if args.assets.resolve() != args.checkpoint.parent.resolve():
        raise ValueError("Use the tokenizer packaged with the formal checkpoint")
    if args.data_bin.resolve() != (args.assets / "data-bin").resolve():
        raise ValueError("Use the Fairseq dictionaries packaged with the formal checkpoint")
    if receipt.get("contains_optimizer_state") is not False:
        raise ValueError("Expected a verified compact inference bundle")
    expected = receipt["bundled_file_sha256"]
    required = {args.checkpoint.name, "asset_manifest.json", "train_config.json", "data-bin/input0/dict.txt",
                "data-bin/label/dict.txt", "cosmic/dict.txt", "cosmic/encoder.json", "cosmic/vocab.bpe"}
    if set(expected) != required:
        raise ValueError("Incomplete or unrecognized inference bundle receipt")
    for name in required - {args.checkpoint.name}:
        if file_sha256(args.assets / name) != expected[name]:
            raise ValueError(f"Frozen text asset checksum mismatch: {name}")
    if expected[args.checkpoint.name] != receipt["sha256"]:
        raise ValueError("Bundle receipt does not bind checkpoint bytes")
    return expected["asset_manifest.json"]


def authorize_full_generation(args, receipt, asset_manifest_sha256):
    if args.approval_config is None or args.approval_assets is None:
        raise ValueError("Complete split extraction requires the shared full-generation approval")
    config = json.loads(args.approval_config.read_bytes())
    asset_hash = file_sha256(args.approval_assets)
    if (config.get("full_generation_approved") is not True
            or config.get("canonical_manifest_sha256") != CANONICAL_SHA256
            or config.get("raw_input_manifest_sha256") != file_sha256(args.manifest)
            or config.get("asset_hash_manifest_sha256") != asset_hash):
        raise ValueError("Shared approval does not match the frozen canonical inputs and assets")
    entry = config["extractors"][f"{args.dataset}/text"]
    expected_freeze = {
        "model_sha256": receipt["sha256"],
        "checkpoint_receipt_sha256": file_sha256(args.checkpoint.parent / "checkpoint_receipt.json"),
        "initial_asset_manifest_sha256": asset_manifest_sha256,
    }
    if entry.get("state") != "frozen" or entry.get("text_freeze") != expected_freeze:
        raise ValueError("The approved text extractor does not match this frozen inference bundle")
    assets = json.loads(args.approval_assets.read_bytes())["assets"]
    registered = {assets[key]["sha256"] for key in entry["full_asset_keys"]}
    code = Path(__file__)
    expected_registered = set(expected_freeze.values()) | {file_sha256(code), file_sha256(code.with_name("export_full.py"))}
    if not expected_registered.issubset(registered):
        raise ValueError("Shared checksum manifest does not bind this extractor's checkpoints, assets and code")
    return {"shared_config_sha256": file_sha256(args.approval_config),
            "shared_asset_manifest_sha256": asset_hash}


def extract(args):
    import fairseq
    import numpy as np
    import torch
    from fairseq.data.data_utils import collate_tokens
    from fairseq.models.roberta import RobertaModel

    are_frozen_task_weights = False
    asset_manifest_sha256 = file_sha256(args.assets / "asset_manifest.json")
    if args.checkpoint:
        if args.data_bin is None:
            raise ValueError("A task checkpoint requires --data-bin for the original dictionary")
        receipt = json.loads((args.checkpoint.parent / "checkpoint_receipt.json").read_bytes())
        if (receipt["dataset"] != args.dataset or receipt["canonical_sha256"] != CANONICAL_SHA256
                or receipt["sha256"] != file_sha256(args.checkpoint)):
            raise ValueError("Checkpoint provenance mismatch")
        are_frozen_task_weights = not receipt["smoke"]
        checkpoint, data_bin = args.checkpoint, args.data_bin
        if are_frozen_task_weights:
            asset_manifest_sha256 = verify_bundle(args, receipt)
            runtime = (sys.version_info[:3], torch.__version__, fairseq.__version__, np.__version__)
            if runtime != ((3, 10, 13), "1.13.1+cu117", "0.12.2", "1.26.4"):
                raise ValueError(f"Frozen text extraction runtime does not match the verified environment: {runtime!r}")
    else:
        checkpoint = args.assets / "roberta.large/model.pt"
        data_bin = checkpoint.parent

    if args.split == "test" and not are_frozen_task_weights:
        raise ValueError("Test extraction requires the frozen formal Validation-selected task checkpoint")
    shared_approval = {}
    if args.split == "test" or not args.limit:
        if not are_frozen_task_weights:
            raise ValueError("Only frozen formal task weights may generate a complete split")
        if args.device != "cpu" or args.batch_size != 8:
            raise ValueError("Full extraction uses the verified CPU runtime and frozen batch size 8")
        shared_approval = authorize_full_generation(args, receipt, asset_manifest_sha256)

    chosen = records(args, args.split, complete=not args.limit)
    if args.limit:
        chosen = chosen[:args.limit]
    if args.device == "cpu":
        torch.set_num_threads(4)
    model = RobertaModel.from_pretrained(
        str(checkpoint.parent), checkpoint_file=checkpoint.name, data_name_or_path=str(data_bin),
        bpe="gpt2", gpt2_encoder_json=str(args.assets / "cosmic/encoder.json"),
        gpt2_vocab_bpe=str(args.assets / "cosmic/vocab.bpe"))
    model = model.eval().requires_grad_(False).to(args.device)

    def inference():
        outputs = []
        truncated = 0
        started = time.monotonic()
        with torch.inference_mode():
            for start in range(0, len(chosen), args.batch_size):
                tokens = [model.encode(row["clean_text"]) for row in chosen[start:start + args.batch_size]]
                truncated += sum(len(sequence) > 512 for sequence in tokens)
                tokens = [torch.cat((sequence[:511], sequence[-1:])) if len(sequence) > 512 else sequence
                          for sequence in tokens]
                batch = collate_tokens(tokens, pad_idx=1).to(args.device)
                hidden = model.extract_features(batch, return_all_hiddens=True)
                if len(hidden) not in (24, 25):
                    raise ValueError(f"Expected a 24-layer encoder, got {len(hidden)} hidden states")
                features = torch.stack([hidden[-n][:, 0, :] for n in (1, 2, 3, 4)], dim=1)
                outputs.append(features.cpu().float().numpy())
        return np.concatenate(outputs), truncated, time.monotonic() - started

    encoded, truncated, seconds = inference()
    if encoded.shape != (len(chosen), 4, 1024) or not np.isfinite(encoded).all():
        raise ValueError("Text extraction violates the finite [N,4,1024] contract")
    reproducible = None
    if args.repeat:
        repeated, repeated_truncated, _ = inference()
        reproducible = bool(np.array_equal(encoded, repeated) and truncated == repeated_truncated)
        if not reproducible:
            raise ValueError("Deterministic frozen encoder produced changed features")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dtype = "int64" if args.dataset == "MELD" else str
    with args.output.open("xb") as handle:
        np.savez(handle, features=encoded, dialogue_id=np.asarray([r["dialogue_id"] for r in chosen], dtype=dtype),
                 utterance_id=np.asarray([r["utterance_id"] for r in chosen], dtype=dtype),
                 utterance_index=np.asarray([r["utterance_index"] for r in chosen], dtype="int64"),
                 valid=np.ones(len(chosen), dtype=bool), missing_reason=np.full(len(chosen), "", dtype="<U1"))
    write_json(args.output.with_suffix(".receipt.json"), {
        "dataset": args.dataset, "role": args.split, "modality": "text", "shape": list(encoded.shape),
        "reference": "lyx_fairseq_roberta_task_finetuned" if are_frozen_task_weights else "interface_smoke_only",
        "dtype": str(encoded.dtype), "finite": True, "parameters_frozen": True,
        "repeated_array_equal": reproducible, "trimmed_utterances": truncated, "forward_seconds": seconds,
        "canonical_sha256": CANONICAL_SHA256, "checkpoint_sha256": file_sha256(checkpoint),
        "asset_manifest_sha256": asset_manifest_sha256,
        "source_manifest_sha256": file_sha256(args.manifest), "feature_sha256": file_sha256(args.output),
        "extractor_code_sha256": file_sha256(Path(__file__)),
        "text_transform": "linebreak→space, strip; MELD adds ASCII(ignore)",
        "layers": [24, 23, 22, 21], "pool": "BOS position 0, before any downstream normalization",
        "max_positions": 512, "batch_size": args.batch_size,
        "torch": torch.__version__, "device": args.device, "torch_threads": torch.get_num_threads(),
        "fairseq": fairseq.__version__, "numpy": np.__version__,
        **shared_approval,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    actions = parser.add_subparsers(dest="command", required=True)
    prepare_parser = actions.add_parser("prepare")
    extract_parser = actions.add_parser("extract")
    for action in (prepare_parser, extract_parser):
        action.add_argument("--manifest", required=True, type=Path)
        action.add_argument("--canonical", required=True, type=Path)
    prepare_parser.add_argument("--workers", type=int, default=4)
    train_parser = actions.add_parser("train")
    train_parser.add_argument("--prepared", type=Path, required=True)
    train_parser.add_argument("--fp16", action="store_true")
    train_parser.add_argument("--resume", action="store_true")
    for action in (prepare_parser, train_parser):
        action.add_argument("--smoke", action="store_true")
    for action in (prepare_parser, train_parser, extract_parser):
        action.add_argument("--output", type=Path, required=True)
    extract_parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    extract_parser.add_argument("--checkpoint", type=Path)
    extract_parser.add_argument("--data-bin", type=Path)
    extract_parser.add_argument("--approval-config", type=Path)
    extract_parser.add_argument("--approval-assets", type=Path)
    extract_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    extract_parser.add_argument("--batch-size", type=int, default=8)
    extract_parser.add_argument("--limit", type=int, default=0)
    extract_parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if getattr(args, "batch_size", 1) < 1 or getattr(args, "limit", 0) < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    {"prepare": prepare, "train": train, "extract": extract}[args.command](args)


if __name__ == "__main__":
    main()
