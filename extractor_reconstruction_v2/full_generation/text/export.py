"""Generate frozen V2 COSMIC-style text features from approved canonical inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from extractor_reconstruction.text.run import CANONICAL_SHA256, file_sha256, process_text, verify_bundle

REPO = Path(__file__).resolve().parents[3]
FREEZE_SHA256 = "6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e"
V1_SOURCE_SHA256 = "a85b58379c8eaca881007a2d980207b6962caa3f496cbe63a8f265d6e52b6e28"
V2_DIRECTORY = Path("features_reconstructed_v2/text/weights")
EXPECTED_RUNTIME = ((3, 10, 13), "1.13.1+cu117", "0.12.2", "1.26.4")
DATASETS = ("IEMOCAP", "MELD")
ROLES = ("train", "validation", "test")
BATCH_SIZE = 8
TORCH_THREADS = 4
LAYERS = (24, 23, 22, 21)
NO_SUPERVISION = {"label", "label_source", "label_source_sha256", "source_emotion", "emotion"}


def checked_bundle(dataset, bundle, freeze_path):
    if file_sha256(freeze_path) != FREEZE_SHA256:
        raise ValueError("Unexpected V2 freeze register")
    registry = json.loads(freeze_path.read_bytes())
    lane = registry["lanes"][f"{dataset}/text"]
    if (lane["state"], lane["feature_shape"], lane["dtype"]) != ("frozen", [4, 1024], "float32"):
        raise ValueError("Unexpected frozen text contract")
    if file_sha256(REPO / "extractor_reconstruction/text/run.py") != V1_SOURCE_SHA256:
        raise ValueError("The inherited, verified text extractor source changed")
    registered = {}
    for key in lane["verified_assets"]:
        asset = registry["assets"][key]
        path = Path(asset["path"])
        if path.is_relative_to(V2_DIRECTORY / dataset):
            registered[str(path.relative_to(V2_DIRECTORY / dataset))] = asset["sha256"]
    receipt = json.loads((bundle / "checkpoint_receipt.json").read_bytes())
    if (receipt["dataset"] != dataset or receipt["canonical_sha256"] != CANONICAL_SHA256
            or receipt["smoke"] is not False or receipt["selection"] != "canonical_validation_accuracy"):
        raise ValueError("Expected the formal Validation-selected checkpoint")
    expected = {**receipt["bundled_file_sha256"],
                "checkpoint_receipt.json": file_sha256(bundle / "checkpoint_receipt.json")}
    if registered != expected:
        raise ValueError("The Fairseq bundle differs from the frozen V2 register")
    request = SimpleNamespace(dataset=dataset, assets=bundle, checkpoint=bundle / "model.pt",
                              data_bin=bundle / "data-bin")
    if file_sha256(request.checkpoint) != receipt["sha256"]:
        raise ValueError("Frozen checkpoint bytes changed")
    initial_asset_sha = verify_bundle(request, receipt)
    return receipt, initial_asset_sha


def checked_runtime():
    import fairseq

    actual = (sys.version_info[:3], torch.__version__, fairseq.__version__, np.__version__)
    if actual != EXPECTED_RUNTIME:
        raise ValueError(f"Frozen text runtime does not match: {actual!r}")
    torch.set_num_threads(TORCH_THREADS)
    return {"python": ".".join(map(str, actual[0])), "torch": actual[1], "fairseq": actual[2], "numpy": actual[3]}


def load_model(bundle):
    from fairseq.models.roberta import RobertaModel

    return RobertaModel.from_pretrained(
        str(bundle), checkpoint_file="model.pt", data_name_or_path=str(bundle / "data-bin"),
        bpe="gpt2", gpt2_encoder_json=str(bundle / "cosmic/encoder.json"),
        gpt2_vocab_bpe=str(bundle / "cosmic/vocab.bpe")
    ).eval().requires_grad_(False).to("cpu")


def inference_batch(model, text):
    from fairseq.data.data_utils import collate_tokens

    tokens = [model.encode(sentence) for sentence in text]
    trimmed = sum(len(sequence) > 512 for sequence in tokens)
    tokens = [torch.cat((sequence[:511], sequence[-1:])) if len(sequence) > 512 else sequence for sequence in tokens]
    hidden = model.extract_features(collate_tokens(tokens, pad_idx=1), return_all_hiddens=True)
    if len(hidden) not in (24, 25):
        raise ValueError(f"Expected a 24-layer encoder, got {len(hidden)} hidden states")
    output = torch.stack([hidden[-n][:, 0, :] for n in (1, 2, 3, 4)], dim=1).cpu().float().numpy()
    if output.shape != (len(text), 4, 1024) or not np.isfinite(output).all():
        raise ValueError("Text extraction violates the finite [N,4,1024] contract")
    return output, trimmed


def infer(model, dataset, rows):
    if any(NO_SUPERVISION.intersection(row) for row in rows):
        raise ValueError("Inference records carry supervision fields")
    text = [process_text(dataset, row["text"]) for row in rows]
    if not len(text):
        raise ValueError("Empty canonical split")
    encoded = np.empty((len(text), 4, 1024), dtype=np.float32)
    truncated = 0
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(text), BATCH_SIZE):
            batch = text[start:start + BATCH_SIZE]
            values, trimmed = inference_batch(model, batch)
            encoded[start:start + len(batch)] = values
            truncated += trimmed
            if (start // BATCH_SIZE + 1) % 50 == 0:
                print(f"{start + len(batch)}/{len(text)} utterances", flush=True)
        repeat_count = min(BATCH_SIZE, len(text))
        repeated, _ = inference_batch(model, text[:repeat_count])
    original = encoded[:repeat_count]
    same = bool(np.array_equal(original, repeated))
    maximum = float(np.max(np.abs(original - repeated)))
    if not same:
        raise ValueError("Fresh forward replay changed a frozen text vector")
    repeat = {"indices": list(range(repeat_count)), "bitwise_equal": same, "max_absolute_error": maximum,
              "mode": "Independent FP32 rerun of the first complete padded batch"}
    return encoded, truncated, time.monotonic() - started, repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=REPO / "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json")
    parser.add_argument("--split", choices=ROLES, nargs="+", default=list(ROLES))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.split)) != len(args.split):
        parser.error("requested roles must be distinct")
    bundle = args.bundle.resolve()
    receipt, asset_sha = checked_bundle(args.dataset, bundle, args.freeze)
    versions = checked_runtime()
    print(json.dumps({"dataset": args.dataset, "weight_sha256": receipt["sha256"], **versions}), flush=True)
    if args.check_only:
        return

    from extractor_reconstruction_v2.full_generation.store import open_job, write_shard

    model = None
    for role in args.split:
        rows = open_job(args.runtime, args.dataset, "text", role)
        if model is None:
            model = load_model(bundle)
        encoded, truncated, seconds, repeat = infer(model, args.dataset, rows)
        execution = {"method": "frozen COSMIC-style Fairseq RoBERTa-Large",
                     "backend": "CPU", "parameters_frozen": True, "batch_size": BATCH_SIZE,
                     "torch_threads": TORCH_THREADS, "checkpoint_sha256": receipt["sha256"],
                     "checkpoint_receipt_sha256": file_sha256(bundle / "checkpoint_receipt.json"),
                     "asset_manifest_sha256": asset_sha, "layers": list(LAYERS), "position": "BOS",
                     "max_positions": 512, "trimmed_utterances": truncated, "forward_seconds": seconds,
                     "frozen_preprocessing_source_sha256": V1_SOURCE_SHA256,
                     "generation_code_sha256": file_sha256(Path(__file__)), **versions}
        write_shard(args.runtime, args.dataset, "text", role, encoded, np.ones(len(rows), dtype=bool),
                    np.full(len(rows), "", dtype="<U1"), repeat=repeat, execution=execution)
        print(json.dumps({"dataset": args.dataset, "split": role, "utterances": len(rows),
                          "forward_seconds": seconds, "repeat": repeat}), flush=True)


if __name__ == "__main__":
    main()
