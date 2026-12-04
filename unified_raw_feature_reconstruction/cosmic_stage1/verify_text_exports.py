"""Independently re-open the six Stage 1 text shards and verify their source keys."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from export import ALL_ROLES, CANONICAL_SHA256, ROLES, prepared_rows, process_text, sealed_test_rows, verified_dialogues
from verify_checkpoints import file_record


def value_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def check_shard(path, rows):
    with np.load(path, allow_pickle=False) as stored:
        features = stored["features"]
        if features.shape != (len(rows), 4, 1024) or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature values in {path}")
        for field in ("dialogue_id", "utterance_id", "utterance_index", "source_utterance_index", "label_mask", "text_source_sha256"):
            if stored[field].tolist() != [row[field] for row in rows]:
                raise ValueError(f"Array {field} does not follow the canonical input in {path}")
        if stored["raw_text_sha256"].tolist() != [value_hash(row["text"]) for row in rows]:
            raise ValueError(f"Raw text digests disagree in {path}")
        dataset = rows[0]["dataset"]
        processed = [process_text(dataset, row["text"]) for row in rows]
        if stored["processed_text_sha256"].tolist() != [value_hash(text) for text in processed]:
            raise ValueError(f"Processed text digests disagree in {path}")
        if (stored["valid"].dtype != np.bool_ or stored["label_mask"].dtype != np.bool_
                or stored["valid"].tolist() != [True] * len(rows) or stored["missing_reason"].tolist() != [""] * len(rows)):
            raise ValueError(f"Invalid validity or missing reason in {path}")


def verify(args):
    canonical = file_record(args.canonical)
    if canonical["sha256"] != CANONICAL_SHA256:
        raise ValueError("Canonical manifest checksum has changed")
    source = json.loads(args.canonical.read_text())
    seal = file_record(args.freeze)
    checked = {}
    for dataset, data in source["datasets"].items():
        directory = args.export_root / dataset
        receipt_path = directory / "BOS_EXPORT_RECEIPT.json"
        receipt = json.loads(receipt_path.read_text())
        if (receipt["canonical_sha256"] != canonical["sha256"] or receipt["test_freeze_receipt_sha256"] != seal["sha256"]
                or receipt["test_labels_used"] is not False or set(receipt["samples"]) != set(ALL_ROLES)):
            raise ValueError(f"Text export receipt is not fully bound for {dataset}")
        stored = {}
        for role in ALL_ROLES:
            inputs = (sealed_test_rows(args.test_index, dataset) if role == "test"
                      else prepared_rows(args.prepared_root / dataset / ROLES[role]))
            groups = verified_dialogues(dataset, role, data["splits"][role], inputs)
            rows = [row for group in groups for row in group]
            path = directory / f"{role}.npz"
            reported = receipt["samples"][role]
            actual = file_record(path)
            if (actual["sha256"] != reported["sha256"] or reported["repeat_bitwise_equal"] is not True
                    or reported["repeat_max_absolute_error"] != 0.0 or reported["shape"] != [len(rows), 4, 1024]
                    or reported["dtype"] != "float32" or reported["dialogues"] != len(groups)
                    or reported["supervision_disabled_rows"] != sum(not row["label_mask"] for row in rows)):
                raise ValueError(f"Text export acceptance failed for {dataset}/{role}")
            check_shard(path, rows)
            stored[role] = {**reported, "size_bytes": actual["size_bytes"], "key_order_and_source_hashes_verified": True}
        checked[dataset] = {"receipt": file_record(receipt_path), "roles": stored}
    return {"canonical_manifest": canonical, "freeze": seal, "datasets": checked, "test_labels_used": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("canonical", "freeze", "prepared-root", "export-root", "test-index", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
