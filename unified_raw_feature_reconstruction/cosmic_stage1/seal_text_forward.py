"""Bind both verified text training runs to the four-chain freeze audit."""

import argparse
import json
from pathlib import Path

from verify_checkpoints import file_record


def seal(run_root, non_text_audit):
    datasets = {}
    for dataset in ("IEMOCAP", "MELD"):
        run = run_root / dataset
        source = run / "TRAINING_RECEIPT.json"
        training = json.loads(source.read_text())
        verified = json.loads((run / "checkpoint_verification.json").read_text())
        if (training["dataset"] != dataset or verified["dataset"] != dataset
                or verified["completed_epochs"] != 30 or training["last_checkpoint"]["epoch"] != 30):
            raise ValueError(f"Expected two matching and complete 30-epoch receipts for {dataset}")
        for kind in ("best", "last"):
            trained = training[f"{kind}_checkpoint"]
            checked = verified["checkpoints"][kind]
            if (trained["sha256"], trained["epoch"], trained["optimizer_updates"]) != (
                    checked["sha256"], checked["epoch"], checked["updates"]):
                raise ValueError(f"Checkpoint verification disagrees with training receipt: {dataset}/{kind}")
        datasets[dataset] = {
            "completed_epochs": 30,
            "training_receipt_sha256": file_record(source)["sha256"],
            "best_sha256": verified["checkpoints"]["best"]["sha256"],
            "last_sha256": verified["checkpoints"]["last"]["sha256"],
        }
    return {
        "status": "FROZEN_FOR_STAGE1_TEXT_FORWARD",
        "test_labels_used": False,
        "non_text_freeze_audit_sha256": file_record(non_text_audit)["sha256"],
        "datasets": datasets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--non-text-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = seal(args.run_root, args.non_text_audit)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
