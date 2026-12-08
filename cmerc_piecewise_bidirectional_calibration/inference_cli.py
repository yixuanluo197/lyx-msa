"""One isolated frozen-CMERC supplement process on one UUID-bound GPU."""

import argparse
import hashlib
import json
from pathlib import Path

from .heldout import validate_frozen_lock
from .test_inputs import audit_test_sources
from .test_infer import run_missing


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,required=True)
    parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--dataset",choices=("IEMOCAP","MELD"),required=True)
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args();repo=Path(__file__).resolve().parents[1]
    _,freeze=validate_frozen_lock(args.private/"FROZEN_E2_PARAMETERS.json",args.private/"FREEZE_LOCK.json")
    lock_path=args.private/"NN_EXECUTION_LOCK.json";raw=lock_path.read_bytes();lock=json.loads(raw)
    if lock["parameters_sha256"]!=freeze["parameters_sha256"]:raise ValueError("NN run changed frozen E2 parameters")
    for name,expected in lock["source_code_sha256"].items():
        if hashlib.sha256((repo/name).read_bytes()).hexdigest()!=expected:raise ValueError("NN source changed: "+name)
    audit=audit_test_sources(args.source_root,repo,args.private)
    context=audit["contexts"][args.dataset,args.seed]
    prefix=args.private/"full_missing"/f"{args.dataset}_{args.seed}"
    _,receipt=run_missing(args.dataset,args.seed,context,prefix,"cuda:0",
        parameters_path=args.private/"FROZEN_E2_PARAMETERS.json",freeze_lock_path=args.private/"FREEZE_LOCK.json")
    receipt["nn_execution_lock_sha256"]=hashlib.sha256(raw).hexdigest()
    prefix.with_suffix(".json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(f"COMPLETE {args.dataset}/{args.seed}: {receipt['record_count']} label-free missing pairs",flush=True)


if __name__=="__main__":
    main()
