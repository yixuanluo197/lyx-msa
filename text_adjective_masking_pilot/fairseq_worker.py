"""Validation-only POS planning and FP32 frozen COSMIC feature extraction on the archival runtime."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

# The same module runs from the repository or a private SSH scratch directory.
if __package__:
    from .masking import create_versions
    from paired_inference.text import STAGE_MANIFEST_SHA256, frozen_exporter, verify
else:
    from masking import create_versions
    from text import STAGE_MANIFEST_SHA256, frozen_exporter, verify


KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")


def sha_text(value):
    return sha256(value.encode("utf-8")).hexdigest()


def key(row):
    return tuple(row[name] for name in KEYS)


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def clean_with_offsets(dataset, raw):
    """Apply the frozen cleaning rules and retain source character intervals."""
    clean, offsets = [], []
    index = 0
    while index < len(raw):
        value = raw[index]
        width = 2 if raw.startswith("\r\n", index) else 1
        if value in "\r\n":
            value = " "
        clean.append(value)
        offsets.append((index, index + width))
        index += width
    source = "".join(clean)
    start, stop = len(source) - len(source.lstrip()), len(source.rstrip())
    retained = [(value, coord) for value, coord in zip(clean[start:stop], offsets[start:stop], strict=True)
                if dataset != "MELD" or value.isascii()]
    return "".join(value for value, _ in retained), [coord for _, coord in retained]


class AlignedBPE:
    def __init__(self, dataset, raw, process, encoder, dictionary, mask_id):
        text, offsets = clean_with_offsets(dataset, raw)
        if text != process(dataset, raw):
            raise ValueError("Character offset normalization differs from frozen COSMIC")
        self.raw = raw
        self.ids, self.intervals = [], []
        self.dictionary = dictionary
        self.mask_id = mask_id
        for match in encoder.pat.finditer(text):
            value = match.group()
            byte_owners = [offset for ch, offset in
                           zip(value, offsets[match.start():match.end()], strict=True)
                           for _ in ch.encode("utf-8")]
            encoded = "".join(encoder.byte_encoder[byte] for byte in value.encode("utf-8"))
            begin = 0
            for piece in encoder.bpe(encoded).split(" "):
                owners = byte_owners[begin:begin + len(piece)]
                if not owners:
                    raise ValueError("Byte-BPE did not align with source UTF-8 positions")
                self.intervals.append((owners[0][0], owners[-1][1]))
                self.ids.append(dictionary.index(str(encoder.encoder[piece])))
                begin += len(piece)
            if begin != len(byte_owners):
                raise ValueError("Byte-BPE offsets did not account for the full token")
        if self.ids != [dictionary.index(str(i)) for i in encoder.encode(text)]:
            raise ValueError("Token ID audit differs from the frozen GPT2 encoder")

    def indices(self, start, stop):
        if len(self.ids) > 510 or not (0 <= start < stop <= len(self.raw)):
            return None
        selected = [i for i, (lo, hi) in enumerate(self.intervals) if lo < stop and hi > start]
        if not selected or selected != list(range(selected[0], selected[-1] + 1)):
            return None
        begin, end = self.intervals[selected[0]][0], self.intervals[selected[-1]][1]
        if begin > start or end < stop or self.raw[begin:start].strip() or self.raw[stop:end].strip():
            return None
        # Refuse partially stripped words or source spans containing unmapped characters.
        if any(not self.raw[i].isspace() and not any(lo <= i < hi for lo, hi in self.intervals)
               for i in range(start, stop)):
            return None
        return selected

    def piece_count(self, text, start, stop):
        if text != self.raw:
            raise ValueError("BPE alignment received a different source")
        indices = self.indices(start, stop)
        return len(indices) if indices is not None else None

    def edited(self, spans):
        """Splice genuine mask IDs into the original token sequence without retokenizing peers."""
        output = [self.dictionary.bos()]
        tail = 0
        for start, stop in spans:
            indices = self.indices(start, stop)
            if indices is None or indices[0] < tail:
                raise ValueError("Invalid overlapping or truncated byte-BPE span")
            output.extend(self.ids[tail:indices[0]])
            output.append(self.mask_id)
            tail = indices[-1] + 1
        output.extend(self.ids[tail:])
        output.append(self.dictionary.eos())
        if len(output) > 512 or output.count(self.mask_id) != len(spans):
            raise ValueError("The frozen dictionary mask is missing after the position cap")
        return output


class RawDoc:
    def __init__(self, text, tokens):
        self.text, self.tokens = text, [SimpleNamespace(**token) for token in tokens]

    def __iter__(self):
        return iter(self.tokens)


def find_mask(dictionary):
    # Derive the single special mask symbol from the dictionary initialized by the pinned task.
    candidates = [(symbol, index) for index, symbol in enumerate(dictionary.symbols)
                  if symbol.startswith("<") and symbol.endswith(">") and symbol[1:-1].casefold() == "mask"]
    if len(candidates) != 1:
        raise ValueError("Frozen COSMIC dictionary has no unique genuine mask special symbol")
    return candidates[0]


def setup(stage, manifest_path, dataset):
    import fairseq
    import torch
    from fairseq.data import Dictionary
    from fairseq.data.encoders.gpt2_bpe_utils import get_encoder
    from fairseq.tasks.sentence_prediction import SentencePredictionTask

    verify(manifest_path, STAGE_MANIFEST_SHA256)
    expected = read_json(manifest_path)["datasets"][dataset]
    info = expected["text_export"]
    exporter_file = stage / "code/export.py"
    verify(exporter_file, info["exporter_sha256"])
    exporter = frozen_exporter(exporter_file)
    runtime = (sys.version.split()[0], torch.__version__, np.__version__, fairseq.__version__)
    if runtime != exporter.RUNTIME:
        raise ValueError("Archived Fairseq runtime mismatch")
    assets = stage / "inputs/cosmic"
    checkpoint = stage / "runs" / dataset / "checkpoints/checkpoint_best.pt"
    prep = stage / "prepared" / dataset
    canonical = stage / "inputs/canonical_split_manifest.json"
    verify(canonical, exporter.CANONICAL_SHA256)
    for name, digest in info["tokenizer_and_upstream_extraction_sha256"].items():
        verify(assets / name, digest)
    valid = prep / "valid.inference.jsonl"
    for name in ("valid.inference.jsonl", "data-bin/input0/dict.txt"):
        verify(prep / name, info["input_sha256"][name])
    split = read_json(canonical)["datasets"][dataset]["splits"]["validation"]
    dialogues = exporter.verified_dialogues(dataset, "validation", split, exporter.prepared_rows(valid))
    dic = SentencePredictionTask.load_dictionary(
        str(prep / "data-bin/input0/dict.txt"))
    if not isinstance(dic, Dictionary):
        raise ValueError("Unexpected dictionary implementation")
    encoder = get_encoder(str(assets / "encoder.json"), str(assets / "vocab.bpe"))
    return exporter, encoder, dic, dialogues, expected, checkpoint, prep, assets, runtime


def plan(dataset, dialogues, exporter, encoder, dic, request, output, seed):
    pos = {key(row): row for row in request}
    rows = [row for dialogue in dialogues for row in dialogue]
    if len(pos) != len(request) or set(pos) != {key(row) for row in rows}:
        raise ValueError("POS rows must match every signed Validation source key")
    mask_token, mask_id = find_mask(dic)
    output_rows = []
    for row in rows:
        text = row["text"]
        original_digest = sha_text(text)
        tagging = pos[key(row)]
        if tagging["text_sha256"] != original_digest:
            raise ValueError("POS transcript differs from the signed frozen text")
        aligned = AlignedBPE(dataset, text, exporter.process_text, encoder, dic, mask_id)
        doc = RawDoc(text, tagging["tokens"])

        def exact_masks(edited, spans):
            return all(edited[start:stop] == mask_token for start, stop in spans) and len(spans) <= 510

        stable_key = json.dumps(key(row), separators=(",", ":"))
        rng_seed = int(sha_text(f"{seed}/{dataset}/{stable_key}")[:16], 16)
        variants = create_versions(doc, mask_token=mask_token, seed=rng_seed, piece_count=aligned.piece_count,
                                   retained_masks=exact_masks)
        for version in variants["versions"]:
            coords = [(item["start"], item["end"]) for item in version["masked"]]
            aligned.edited(coords)
        output_rows.append({**dict(zip(KEYS, key(row), strict=True)), "original_text_sha256": original_digest,
                            "source_bpe_tokens": len(aligned.ids), "blank": not bool(text.strip()), **variants})
    write_json(output, {"dataset": dataset, "role": "validation", "mask_token": mask_token,
                        "mask_id": mask_id, "rows": output_rows})


def checked_gpu(uuid):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or int(gpu) == 4 or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select exactly one healthy physical GPU on biggpu")
    status = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True)
    actual, free = map(str.strip, status.strip().split(","))
    if actual != uuid or int(free) < 8000:
        raise ValueError("Frozen COSMIC GPU UUID or memory preflight failed")
    return int(gpu)


def extract(dataset, dialogues, exporter, encoder, dic, expected, checkpoint, prep, assets, runtime,
            request, output, gpu_uuid):
    import torch
    from fairseq.data.data_utils import collate_tokens

    gpu = checked_gpu(gpu_uuid)
    verify(checkpoint, expected["checkpoints"]["best"]["sha256"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = exporter.load_model(checkpoint, prep / "data-bin", assets, "cuda")
    if torch.cuda.device_count() != 1:
        raise ValueError("Frozen COSMIC replay requires one visible GPU")
    mask_token, mask_id = find_mask(model.task.source_dictionary)
    if (mask_token, mask_id) != find_mask(dic):
        raise ValueError("Planning and inference dictionaries have different mask symbols")
    requested = {key(row): row for row in request}
    if len(request) != len(requested):
        raise ValueError("Duplicate selected Validation target")
    clean_rows, variant_rows, clean_maps, modified = [], [], [], []
    completed = set()
    repeat_checked = False
    for dialogue in dialogues:
        targets = [row for row in dialogue if key(row) in requested]
        if not targets:
            continue
        clean, _ = exporter.extract(model, dataset, dialogue)
        repeated, _ = exporter.extract(model, dataset, dialogue)
        if not np.array_equal(clean["features"], repeated["features"]):
            raise ValueError("Clean COSMIC encoding is not bitwise reproducible")
        clean_maps.append(clean["features"])
        clean_rows.extend(key(row) for row in dialogue)
        width = max(min(512, len(model.encode(exporter.process_text(dataset, row["text"])))) for row in dialogue)
        pending = []
        for row in targets:
            row_key = key(row)
            selected = requested[row_key]
            raw = row["text"]
            if sha_text(raw) != selected["original_text_sha256"]:
                raise ValueError("Selected target is attached to the wrong raw transcript")
            source = AlignedBPE(dataset, raw, exporter.process_text, encoder, dic, mask_id)
            expected_ids = [dic.bos(), *source.ids, dic.eos()]
            if expected_ids != model.encode(exporter.process_text(dataset, raw)).tolist():
                raise ValueError("Aligned GPT-2 source token IDs differ from the frozen COSMIC hub encoding")
            observed_ids = set()
            for version in selected["versions"]:
                coords = [(span["start"], span["end"]) for span in version["masked"]]
                # Independently replay the text splice before invoking the trained encoder.
                edited = raw
                for start, stop in reversed(coords):
                    edited = edited[:start] + mask_token + edited[stop:]
                if edited != version["text"] or sha_text(edited) != version["text_sha256"]:
                    raise ValueError("A text edit changed bytes outside the approved spans")
                ids = source.edited(coords)
                if tuple(ids) in observed_ids:
                    raise ValueError("Duplicate model-visible masked version within a target")
                observed_ids.add(tuple(ids))
                pending.append(torch.tensor(ids, dtype=torch.long))
                variant_rows.append((*row_key, version["id"], version["text_sha256"]))
            completed.add(row_key)
        for start in range(0, len(pending), 16):
            batch = collate_tokens(pending[start:start + 16], pad_idx=dic.pad(), pad_to_length=width)

            def forward():
                with torch.inference_mode():
                    hidden = model.extract_features(batch, return_all_hiddens=True)
                    if len(hidden) not in (24, 25):
                        raise ValueError("Unexpected frozen COSMIC encoder depth")
                    return torch.stack([hidden[layer][:, 0, :] for layer in exporter.LAYERS], dim=1).cpu().float().numpy()

            features = forward()
            if not repeat_checked:
                if not np.array_equal(features, forward()):
                    raise ValueError("Repeated masked-identical COSMIC encoding differs")
                repeat_checked = True
            if features.shape != (len(batch), 4, 1024) or not np.isfinite(features).all():
                raise ValueError("Malformed edited BOS features")
            modified.append(features)
    if completed != set(requested) or not repeat_checked:
        raise ValueError("Some requests were outside signed Validation or no variants survived")
    clean_cols = {name: np.asarray([k[i] for k in clean_rows]) for i, name in enumerate(KEYS)}
    alt_cols = {name: np.asarray([k[i] for k in variant_rows])
                for i, name in enumerate((*KEYS, "version_id", "text_sha256"))}
    with output.open("xb") as stream:
        np.savez_compressed(stream, **{f"clean_{name}": col for name, col in clean_cols.items()},
                            **{f"edited_{name}": col for name, col in alt_cols.items()},
                            clean_features=np.concatenate(clean_maps), edited_features=np.concatenate(modified))
    write_json(output.with_suffix(".json"), {
        "dataset": dataset, "role": "validation", "clean_rows": len(clean_rows), "targets": len(completed),
        "distinct_edits": len(variant_rows), "clean_repeat_bitwise": True, "edited_repeat_bitwise": True,
        "mask_token": mask_token, "mask_id": mask_id, "runtime": list(runtime), "physical_gpu": gpu,
        "checkpoint_sha256": expected["checkpoints"]["best"]["sha256"],
        "exporter_sha256": expected["text_export"]["exporter_sha256"], "shape": [4, 1024], "dtype": "float32",
        "archive_sha256": exporter.file_sha256(output),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", "extract"])
    parser.add_argument("--dataset", required=True, choices=["IEMOCAP", "MELD"])
    for name in ("stage", "manifest", "request", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026120501)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    request = read_json(args.request)
    if request["role"] != "validation" or request["dataset"] != args.dataset:
        raise ValueError("Only the exact dataset's signed Validation requests are allowed")
    loaded = setup(args.stage, args.manifest, args.dataset)
    exporter, encoder, dic, dialogues = loaded[:4]
    if args.phase == "plan":
        plan(args.dataset, dialogues, exporter, encoder, dic, request["rows"], args.output, args.seed)
    else:
        extract(args.dataset, dialogues, *loaded[:3], *loaded[4:], request["rows"], args.output, args.gpu_uuid)


if __name__ == "__main__":
    main()
