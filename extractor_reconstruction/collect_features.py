"""Collect verified feature shards and bind them to frozen extractor assets."""

import argparse
import json
from pathlib import Path

from feature_store import DATASETS, MODALITIES, ROLES, authorize_test, read_rows, sha256_file, shard_evidence


def verify_receipt(path, modality, feature_digest, input_digest, expected_digests):
    suffix = ".receipt.json" if modality == "text" else ".json"
    receipt_path = path.with_suffix(suffix)
    receipt = json.loads(receipt_path.read_bytes())
    output_fields = {"text": "feature_sha256", "audio": "output_sha256", "visual": "feature_sha256"}
    input_fields = {"text": "source_manifest_sha256", "audio": "manifest_sha256",
                    "visual": "input_manifest_sha256"}
    if receipt[output_fields[modality]] != feature_digest or receipt[input_fields[modality]] != input_digest:
        raise ValueError(f"{receipt_path}: receipt does not bind the shard or canonical input")
    for field, digest in expected_digests.items():
        if receipt.get(field) != digest:
            raise ValueError(f"{receipt_path}: unexpected {field}")
    details = {"path": str(receipt_path), "sha256": sha256_file(receipt_path)}
    if modality == "visual":
        sidecar = path.with_suffix(".rows.jsonl")
        digest = sha256_file(sidecar)
        if receipt["row_provenance_sha256"] != digest:
            raise ValueError(f"{receipt_path}: visual row provenance was changed")
        details["row_provenance"] = {"path": str(sidecar), "sha256": digest}
    return details


def collect(root, inputs, mode):
    config_path = root / "extractor_config.json"
    asset_path = root / "asset_hash_manifest.json"
    config = json.loads(config_path.read_bytes())
    assets = json.loads(asset_path.read_bytes())["assets"]
    config_hash = sha256_file(config_path)
    asset_hash = sha256_file(asset_path)
    input_hash = sha256_file(inputs)
    if mode == "full":
        authorize_test(root, inputs, "test")
        expected_asset_hash = config.get("asset_hash_manifest_sha256")
        if expected_asset_hash != asset_hash:
            raise ValueError("Asset manifest changed after the whole-collection freeze")
    splits = ROLES if mode == "full" else ROLES[:2]
    prefix = "" if mode == "full" else "smoke_"
    available = {}
    missing = []
    verified_assets = set()
    for dataset in DATASETS:
        for split in splits:
            rows = read_rows(inputs, dataset, split)
            for modality in MODALITIES:
                key = f"{dataset}/{modality}/{split}"
                path = root / dataset / modality / f"{prefix}{split}.npz"
                evidence = config["extractors"][f"{dataset}/{modality}"]
                references = evidence[f"{mode}_asset_keys"]
                if not path.is_file() or not references:
                    missing.append(key)
                    continue
                if mode == "full" and evidence.get("state") != "frozen":
                    raise ValueError(f"{key}: extractor is not frozen")
                for asset_key in references:
                    source = assets[asset_key]
                    if asset_key not in verified_assets:
                        if sha256_file(source["path"]) != source["sha256"]:
                            raise ValueError(f"{key}: asset bytes drifted for {asset_key}")
                        verified_assets.add(asset_key)
                proof = shard_evidence(path, dataset, modality, rows)
                expected = evidence[f"{mode}_receipt_pins"]
                proof["receipt"] = verify_receipt(path, modality, proof["sha256"], input_hash, expected)
                available[key] = {
                    **proof,
                    "extractor_variant": evidence[f"{mode}_variant"],
                    "extractor_config_sha256": config_hash,
                    "asset_hash_manifest_sha256": asset_hash,
                    "assets": {name: assets[name] for name in references},
                }
    if mode == "full" and missing:
        raise ValueError(f"Cannot register an incomplete full collection: {missing}")
    return {
        "schema_id": "lyx-reconstructed-utterance-features-v1",
        "mode": mode,
        "status": "complete" if not missing else "partial",
        "input_manifest_sha256": input_hash,
        "canonical_manifest_sha256": config["canonical_manifest_sha256"],
        "extractor_config_sha256": config_hash,
        "asset_hash_manifest_sha256": asset_hash,
        "shards": available,
        "missing_shards": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = collect(args.root, args.inputs, args.mode)
    scratch = args.output.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(args.output)
    print(json.dumps({"status": manifest["status"], "mode": manifest["mode"],
                      "shards": len(manifest["shards"]), "missing": manifest["missing_shards"]}))


if __name__ == "__main__":
    main()
