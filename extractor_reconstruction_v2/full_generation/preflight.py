"""Verify both immutable freeze manifests and authorize only label-free forward jobs."""
import argparse
import json
from pathlib import Path
import sys

from store import (
    C100_SHA, CANONICAL_SHA, FORBIDDEN, FREEZE_SHA, RAW_SHA, REPO, TV_SHA,
    read_json, rows_by_split, sha256, write_json,
)

sys.path.insert(0,str(REPO))
from extractor_reconstruction_v2.formal.verify_freeze import check

BASE_CONFIG = REPO/"extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
C_CONFIG = REPO/"extractor_reconstruction_v2/iemocap_face_crop/IEMOCAP_VISUAL_FINAL_CONFIG.json"
CANONICAL = REPO/"canonical_split/canonical_split_manifest.json"
RAW = REPO/"features_reconstructed/raw_input_manifest.jsonl"
TV = REPO/"features_reconstructed/train_validation_input_manifest.jsonl"


def exact(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Frozen artifact changed: {path}")


def normalized_inputs():
    subsets = {}
    with TV.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] not in ("train","validation"):
                raise ValueError("Supervision source unexpectedly includes another role")
            key = (row["dataset"],row["split"],row["dialogue_id"],row["utterance_id"])
            if key in subsets:
                raise ValueError("Duplicate Train/Validation supervision key")
            subsets[key] = row.get("label") is not None
    result = []
    with RAW.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            role = row["split"]
            key = (row["dataset"],role,row["dialogue_id"],row["utterance_id"])
            if role=="test":
                if FORBIDDEN.intersection(row):
                    raise ValueError("Test feature inputs must be label-free")
                mask=False
            else:
                mask=subsets.pop(key)
                if mask!=(row.get("label") is not None):
                    raise ValueError("Canonical unknown-label mask differs from Train/Validation index")
            result.append({**{name:value for name,value in row.items() if name not in FORBIDDEN},"label_mask":mask})
    if subsets:
        raise ValueError("Train/Validation supervision rows missing from input index")
    rows_by_split(result,read_json(CANONICAL))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    args=parser.parse_args()
    root=args.runtime
    root.mkdir(exist_ok=True,parents=True)
    if any((root/name).exists() for name in ("preflight.json","preflight.sha256","inference_inputs.jsonl")):
        raise FileExistsError("An inference gate already exists in this new release directory")
    for path,expected in ((BASE_CONFIG,FREEZE_SHA),(C_CONFIG,C100_SHA),(CANONICAL,CANONICAL_SHA),(RAW,RAW_SHA),(TV,TV_SHA)):
        exact(path,expected)
    frozen=read_json(BASE_CONFIG)
    upstream=check(frozen, require_ready=True)
    c100=read_json(C_CONFIG)
    selected=c100["selected_extractor"]
    if (not c100["approved_to_generate_full_features"] or c100["canonical_sha256"]!=CANONICAL_SHA
            or selected["view"]!="C" or selected["readout"]["width"]!=100
            or c100["historical_release_manifest_sha256"]!=FREEZE_SHA):
        raise ValueError("C100 is not the approved compatible replacement for the historical IEMOCAP lane")
    checkpoint=selected["checkpoint"]
    exact(REPO/checkpoint["weights"],checkpoint["weights_sha256"])
    exact((REPO/checkpoint["weights"]).parent/"training_receipt.json",checkpoint["receipt_sha256"])
    for name,digest in c100["source_and_audit_sha256"].items():
        exact(C_CONFIG.parent/name,digest)
    lanes={}
    for name, lane in frozen["lanes"].items():
        lanes[name]={"freeze":"2fc72ca","method":lane["method"],"shape":lane["feature_shape"],"dtype":"float32",
            "assets":{key:frozen["assets"][key] for key in lane["verified_assets"]}}
    lanes["IEMOCAP/visual"]={"freeze":"207c8c4","method":"C100 native Conv3D, face and head/shoulder context",
                           "shape":[100],"dtype":"float32","selected_extractor":selected}
    inputs=root/"inference_inputs.jsonl"
    rows=normalized_inputs()
    with inputs.open("x",encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    gate={"frozen_inference_only":True,"test_label_access":False,"fit":False,
          "canonical_sha256":CANONICAL_SHA,"freeze_manifest_sha256":FREEZE_SHA,"iemocap_c100_config_sha256":C100_SHA,
          "raw_source_sha256":RAW_SHA,"train_validation_supervision_source_sha256":TV_SHA,
          "inference_input_sha256":sha256(inputs),"store_sha256":sha256(Path(__file__).with_name("store.py")),
          "row_count":len(rows),"upstream_verification":upstream,"lanes":lanes}
    path=root/"preflight.json"
    write_json(path,gate)
    with (root/"preflight.sha256").open("x",encoding="utf-8") as stream:
        stream.write(sha256(path)+"\n")
    print(f"Authorized frozen forward only: {len(rows)} rows, preflight {sha256(path)}")

if __name__=="__main__":
    main()
