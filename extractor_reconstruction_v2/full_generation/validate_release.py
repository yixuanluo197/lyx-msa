"""Independently verify full input provenance and all 18 frozen-forward shards."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys

import numpy as np

from store import (
    ROLE, SPECS, open_gate, read_json, sha256, verify_arrays, verify_repeat, write_json,
)

READY = "READY_FOR_M3NET_CMERC_TRAINING"


def media_inventory(groups):
    paths = {}
    counts = {}
    for (dataset, role), rows in groups.items():
        counts[f"{dataset}/{role}"] = {}
        for kind in ("audio", "video"):
            present = set()
            absent = 0
            for row in rows:
                path, expected = (row[f"{kind}_{key}"] for key in ("path","sha256"))
                if path is None:
                    if expected is not None:
                        raise ValueError("Missing media path has a source digest")
                    absent += 1
                    continue
                if path in paths and paths[path] != expected:
                    raise ValueError(f"Inconsistent source digest for {path}")
                paths[path] = expected
                present.add(path)
            counts[f"{dataset}/{role}"][kind] = {
                "distinct_source_files":len(present), "rows_without_source_path":absent,
            }
    ledger = hashlib.sha256()
    for path, digest in sorted(paths.items()):
        # Bind the path to its certified file bytes without publishing the path.
        ledger.update(f"{path}\0{digest}\n".encode("utf-8"))
    return paths, counts, ledger.hexdigest()


def check_media(item):
    name, expected = item
    path = Path(name)
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Original frozen input missing or changed: {path}")
    return path.stat().st_size


def verify_media(runtime, workers, evidence):
    gate, groups = open_gate(runtime)
    paths, counts, ledger = media_inventory(groups)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        size = sum(pool.map(check_media, paths.items()))
    result = {"input_sha256":gate["inference_input_sha256"], "original_media_files":len(paths),
              "media_path_digest_ledger_sha256":ledger,"bytes_read":size,"per_split":counts,
              "test_labels_accessed":False, "actual_file_bytes_rehashed":True}
    write_json(evidence,result)
    print(f"Independently rehashed {len(paths)} original media sources ({size:,} bytes)")
    return result


def verify_shard(root, gate, rows, dataset, modality, role):
    relative = Path(dataset)/modality/f"{role}.npz"
    path = root/relative
    receipt_path = path.with_suffix(".json")
    receipt = read_json(receipt_path)
    producer = receipt["execution"]
    if (receipt["dataset"],receipt["modality"],receipt["split"]) != (dataset, modality, role):
        raise ValueError(f"{relative}: receipt key differs")
    if (receipt["inference_input_sha256"]!=gate["inference_input_sha256"]
            or receipt["preflight_sha256"]!=sha256(root/"preflight.json")
            or receipt["frozen_lane"]!=gate["lanes"][f"{dataset}/{modality}"]
            or receipt["test_labels_accessed"] is not False or not producer):
        raise ValueError(f"{relative}: no authorized frozen run evidence")
    digest = sha256(path)
    if receipt["feature_sha256"] != digest:
        raise ValueError(f"{relative}: feature bytes changed")
    with np.load(path,allow_pickle=False) as archive:
        arrays = {key:archive[key] for key in archive.files}
    verify_arrays(arrays,dataset,modality,rows)
    valid, mask = arrays["valid"], arrays["label_mask"]
    reasons = dict(Counter(arrays["missing_reason"][~valid].tolist()))
    input_ledger = hashlib.sha256(arrays["input_sha256"].tobytes()).hexdigest()
    repeat = receipt["repeat"]
    verify_repeat(repeat,len(rows))
    if not valid[repeat["indices"]].any():
        raise ValueError(f"{relative}: repeat check contains no valid inference")
    dimensions = list(arrays["features"].shape)
    if (receipt["valid"]!=int(valid.sum()) or receipt["missing_reasons"]!=reasons
            or receipt["supervised_rows"]!=int(mask.sum()) or receipt["rows"]!=len(rows)
            or receipt["shape"]!=dimensions or receipt["dtype"]!="float32"
            or receipt["row_input_hashes_sha256"]!=input_ledger):
        raise ValueError(f"{relative}: summary differs from actual output arrays")
    info = {
        "path":relative.as_posix(),"sha256":digest,"receipt":receipt_path.relative_to(root).as_posix(),
        "receipt_sha256":sha256(receipt_path),"shape":dimensions,"dtype":"float32",
        "dialogues":len(dict.fromkeys(row["dialogue_id"] for row in rows)),"utterances":len(rows),
        "valid":int(valid.sum()),"missing_reasons":reasons,"supervised_rows":int(mask.sum()),
        "row_input_hashes_sha256":input_ledger,
        "missing_source_hashes":int((arrays["input_sha256"]=="").sum()),"repeat":repeat,
        "frozen_at":gate["lanes"][f"{dataset}/{modality}"]["freeze"],"execution":producer,
    }
    return info,valid


def acceptance(runtime, media_evidence, output):
    gate, grouped = open_gate(runtime)
    media = read_json(media_evidence)
    paths, counts, ledger = media_inventory(grouped)
    if (media["input_sha256"] != gate["inference_input_sha256"] or media["original_media_files"]!=len(paths)
            or media["media_path_digest_ledger_sha256"]!=ledger or media["per_split"]!=counts
            or media["test_labels_accessed"] is not False or media["actual_file_bytes_rehashed"] is not True):
        raise ValueError("Independent rehash evidence does not attest to the complete authorized input")
    results,coverage={},{}
    for (dataset,role), rows in grouped.items():
        masks=[]
        for modality in SPECS[dataset]:
            info,mask=verify_shard(runtime,gate,rows,dataset,modality,role)
            results[f"{dataset}/{modality}/{role}"]=info
            masks.append(mask)
        representation=np.stack(masks,axis=1)
        pattern=Counter("".join("1" if value else "0" for value in row) for row in representation)
        label=np.asarray([row["label_mask"] for row in rows],dtype=bool)
        coverage[f"{dataset}/{role}"]={
            "modality_order":list(SPECS[dataset]),"availability_patterns":dict(sorted(pattern.items())),
            "known_supervision":int(label.sum()),"unknown_supervision":None if role=="test" else int((~label).sum()),
            "fully_observed":int(representation.all(1).sum()),
        }
    if len(results)!=18:
        raise ValueError("Release requires all 18 verified shards")
    content = {
        "schema_version":1,"status":READY,"canonical_sha256":gate["canonical_sha256"],
        "preflight_sha256":sha256(runtime/"preflight.json"),"inference_input_sha256":gate["inference_input_sha256"],
        "raw_source_sha256":gate["raw_source_sha256"],"freeze_manifest_sha256":gate["freeze_manifest_sha256"],
        "iemocap_c100_config_sha256":gate["iemocap_c100_config_sha256"],
        "independent_media_evidence_sha256":sha256(media_evidence),"independent_media_evidence":media,
        "test_labels_accessed":False,"extractor_fits_performed":False,"downstream_training_performed":False,
        "frozen_lanes":gate["lanes"],"shards":results,"availability":coverage,
    }
    write_json(output,content)
    print(f"{READY}: {len(results)}/18, {sum(r['utterances'] for r in results.values())} modality rows")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("media","accept"))
    parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--media-evidence",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3,choices=range(1,9))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.mode=="media":
        verify_media(args.runtime,args.workers,args.media_evidence)
    else:
        if args.output is None:
            parser.error("accept requires --output")
        acceptance(args.runtime,args.media_evidence,args.output)


if __name__=="__main__":
    main()
