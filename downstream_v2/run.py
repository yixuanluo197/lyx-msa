"""Train and validate the mask-aware V2 runs without opening Test labels."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch

from .data import collate_dialogues, move_batch, prepare_dialogues
from .objectives import classification_loss
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE/"protocol.json"
SELECTION_FIELD = "validation_weighted_f1"
HEALTHY_GPU_IDS = (0,1,2,3,5,6,7)
FEATURES = REPO/"features_reconstructed_v2/full_generation"
MANIFEST = REPO/"extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"


def emit_log(path, value):
    message = json.dumps(value, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(message+"\n")
    print(message,flush=True)


def tensor_save(path, value):
    pending=path.with_suffix(".part")
    torch.save(value,pending)
    pending.replace(path)


def device(host_gpu, expected_uuid):
    if (host_gpu not in HEALTHY_GPU_IDS or os.environ.get("CUDA_VISIBLE_DEVICES") != str(host_gpu)
            or torch.cuda.device_count()!=1):
        raise ValueError("Expected one explicitly assigned healthy biggpu GPU")
    actual=subprocess.check_output(["nvidia-smi", f"--id={host_gpu}", "--query-gpu=uuid,name,pci.bus_id",
                                   "--format=csv,noheader"],text=True).strip()
    if actual.split(",",1)[0]!=expected_uuid:
        raise ValueError("GPU UUID differs from the scheduled device")
    return "cuda:0",actual


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def selection_scores(confusion):
    support=confusion.sum(1)
    detected=confusion.sum(0)
    correct=confusion.diagonal()
    return {"accuracy":float(correct.sum()/support.sum()),"weighted_f1":float(
        (2*correct/np.maximum(support+detected,1))@support/support.sum()),
        "known":int(support.sum()),"confusion":confusion.tolist()}


def indices(items, order, config):
    part=[]
    words=0
    for i in order:
        length=len(items[i]["utterance_ids"])
        if length>config["max_utterances"]:
            raise ValueError("Dialogue alone exceeds original graph parameter capacity")
        if len(part)>=config["batch_size"] or words+length>config["max_utterances"]:
            yield part
            part,words=[],0
        part.append(int(i))
        words+=length
    if part:
        yield part


def batches(items, order, config, location):
    for ix in indices(items,order,config):
        yield move_batch(collate_dialogues([items[i] for i in ix]),location)


def source_hashes():
    paths=sorted(HERE.glob("*.py"))+[PROTOCOL,REPO/"model.py",REPO/"model_cm.py",
           REPO/"model_hyper.py",REPO/"high_fre_conv.py",REPO/"HypergraphConv.py",REPO/"clloss.py"]
    return {path.relative_to(REPO).as_posix():sha256(path) for path in paths}


def setup(args):
    plan=read_json(PROTOCOL)
    selected=plan["dataset"][args.dataset]
    if sha256(args.manifest)!=plan["feature_manifest_sha256"]:
        raise ValueError("Accepted feature manifest changed")
    if args.seed not in plan["seeds"]:
        raise ValueError("Seed outside the V2 protocol")
    location,gpu=device(args.host_gpu,args.gpu_uuid)
    seed_everything(args.seed)
    config={**plan["base"],**selected,"dataset":args.dataset,"seed":args.seed,"model":args.model}
    adapter=import_module(f".{args.model}_adapter",__package__)
    model=adapter.build_model(args.dataset,config).to(location)
    return plan,adapter,model,config,location,gpu


def check_logits(output,batch,n_classes):
    logits=output["logits"]
    if logits.shape!=(*batch["labels"].shape,n_classes):
        raise ValueError("Model output is not aligned to the Canonical utterance axes")
    return logits


def step_loss(adapter, model, batch, output, config, teacher):
    supervised=batch["label_mask"] & batch["umask"]
    if teacher is None:
        return {"loss":classification_loss(output["logits"],batch["labels"],supervised,config["dataset"])}
    return adapter.training_loss(model,batch,output,teacher=teacher)


@torch.no_grad()
def validate(adapter,model,items,config,location,max_batches=None):
    model.eval()
    n_classes=config["classes"]
    confusion=np.zeros((n_classes,n_classes),dtype=np.int64)
    total_loss,n_batch=0.0,0
    for batch in batches(items,range(len(items)),config,location):
        logits=check_logits(adapter.forward_batch(model,batch),batch,n_classes)
        if not torch.isfinite(logits).all():
            raise ValueError("Validation model produced non-finite logits")
        selected=batch["label_mask"] & batch["umask"]
        y=batch["labels"][selected]
        predict=logits[selected].argmax(dim=-1)
        np.add.at(confusion,(y.cpu().numpy(),predict.cpu().numpy()),1)
        total_loss+=float(classification_loss(logits,batch["labels"],selected,config["dataset"]))
        n_batch+=1
        if max_batches is not None and n_batch==max_batches:
            break
    return {**selection_scores(confusion),"classification_batch_mean":total_loss/n_batch,"batches":n_batch}


def smoke(args, adapter, model, config, location, gpu, *, prepare=prepare_dialogues, code_hashes=source_hashes):
    train=prepare(args.runtime,args.manifest,args.dataset,"train")
    valid=prepare(args.runtime,args.manifest,args.dataset,"validation")
    teacher=adapter.build_model(args.dataset,config).to(location).eval() if args.model=="cmerc" else None
    if teacher is not None:
        teacher.load_state_dict(model.state_dict(),strict=True)
    opt=torch.optim.Adam(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    args.output.mkdir(parents=True,exist_ok=False)
    batch=next(batches(train,range(len(train)),config,location))
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    loss=step_loss(adapter,model,batch,adapter.forward_batch(model,batch),config,teacher)
    loss["loss"].backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    if (not gradients or not all(torch.isfinite(g).all() for g in gradients)
            or not any(torch.count_nonzero(g) for g in gradients)):
        raise ValueError("No finite nonzero training gradient")
    opt.step()
    validation=validate(adapter,model,valid,config,location,max_batches=2)
    receipt={**config,"gpu":gpu,"role_access":["train","validation"],"feature_manifest_sha256":sha256(args.manifest),
             "code_sha256":code_hashes(),"train_loss":float(loss["loss"].detach()),
             "train_utterances":int(batch["umask"].sum()),"validation":validation,
             "duration_seconds":time.monotonic()-started,"peak_gpu_bytes":torch.cuda.max_memory_allocated(),
             "finite_backward":True,"optimizer_steps":1,"test_labels_read":False}
    write_json(args.output/"smoke_receipt.json",receipt)
    print(json.dumps(receipt),flush=True)


def load_curriculum(args, train, feature_sha):
    if args.model == "m3net":
        if args.difficulty is not None:
            raise ValueError("The uncalibrated M³Net does not use difficulty")
        return None,None
    data=read_json(args.difficulty)
    if (data["model"]!="m3net" or data["role"]!="train" or data["dataset"]!=args.dataset
            or data["seed"]!=args.seed or data["feature_manifest_sha256"]!=feature_sha
            or data["test_labels_read"] or len(data["dialogues"])!=len(train)):
        raise ValueError("Difficulty evidence does not match this paired V2 run")
    teacher=Path(data["m3net_checkpoint_path"])
    if sha256(teacher)!=data["m3net_checkpoint_sha256"]:
        raise ValueError("The paired M³Net teacher checkpoint changed")
    by_id={row["id"]:row["difficulty"] for row in data["dialogues"]}
    if set(by_id)!={row["dialogue_id"] for row in train}:
        raise ValueError("Difficulty membership differs from Canonical Train")
    order=sorted(range(len(train)),key=lambda i:by_id[train[i]["dialogue_id"]])
    return order,{"path":str(args.difficulty.resolve()),"sha256":sha256(args.difficulty),"teacher_sha256":sha256(teacher)}


def train_full(args, adapter, model, config, location, gpu, *, prepare=prepare_dialogues, code_hashes=source_hashes):
    if args.smoke_receipt is None or not read_json(args.smoke_receipt)["finite_backward"]:
        raise ValueError("Formal training requires a passing endpoint smoke")
    feature_sha=sha256(args.manifest)
    smoke_proof=read_json(args.smoke_receipt)
    code=code_hashes()
    if (smoke_proof["dataset"]!=args.dataset or smoke_proof["model"]!=args.model
            or smoke_proof["feature_manifest_sha256"]!=feature_sha):
        raise ValueError("Smoke proof does not cover this model, dataset and feature release")
    train=prepare(args.runtime,args.manifest,args.dataset,"train")
    validation=prepare(args.runtime,args.manifest,args.dataset,"validation")
    curriculum,difficulty=load_curriculum(args,train,feature_sha)
    effective={**config,"gpu":gpu,"host":platform.node(),"torch":str(torch.__version__),"numpy":str(np.__version__),
               "feature_manifest_sha256":feature_sha,"code_sha256":code,"difficulty":difficulty,
               "started_from_baseline_weights":False,"test_labels_read":False,
               "smoke_receipt_sha256":sha256(args.smoke_receipt)}
    output=args.output
    output.mkdir(parents=True,exist_ok=args.resume)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    teacher=adapter.build_model(args.dataset,config).to(location).eval() if args.model=="cmerc" else None
    if teacher is not None:
        teacher.requires_grad_(False)
    best,best_epoch,last_epoch=-1.0,0,0
    start=time.monotonic()
    if args.resume:
        previous=torch.load(output/"checkpoint_last.pt",map_location="cpu")
        compatible={key:value for key,value in effective.items() if key not in ("gpu","host")}
        if compatible!={key:value for key,value in previous["effective"].items() if key not in ("gpu","host")}:
            raise ValueError("Last checkpoint does not have the active semantic configuration")
        model.load_state_dict(previous["model"],strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["rng_cpu"])
        torch.cuda.set_rng_state(previous["rng_gpu"])
        best,best_epoch,last_epoch=(previous[key] for key in ("best","selected_epoch","epoch"))
        if (output/"selection.json").exists():
            raise ValueError("Selection already recorded")
    else:
        write_json(output/"effective.json",effective)
    for epoch in range(last_epoch+1,config["epochs"]+1):
        epoch_start=time.monotonic()
        order=list(range(len(train)))
        ratio=1.0
        if curriculum is not None:
            ratio=min(1.0,round(config["course_ratio"]*epoch,2))
            order=curriculum[:max(1,int(len(curriculum)*ratio))]
            teacher.load_state_dict(model.state_dict(),strict=True)
        order=np.random.default_rng(np.random.SeedSequence([args.seed,epoch])).permutation(order).tolist()
        model.train()
        values,n_batch,total= {},0,0
        for batch in batches(train,order,config,location):
            optimizer.zero_grad(set_to_none=True)
            result=adapter.forward_batch(model,batch)
            check_logits(result,batch,config["classes"])
            loss=step_loss(adapter,model,batch,result,config,teacher)
            if not torch.isfinite(loss["loss"]):
                raise ValueError("Non-finite training objective")
            loss["loss"].backward()
            optimizer.step()
            n_batch+=1
            total+=int(batch["umask"].sum())
            for name,value in loss.items():
                values[name]=values.get(name,0.0)+float(value.detach())
        scores=validate(adapter,model,validation,config,location)
        if scores["weighted_f1"]>best:
            best,best_epoch=scores["weighted_f1"],epoch
            tensor_save(output/"checkpoint_best.pt",{"model":model.state_dict(),"epoch":epoch,"effective":effective,
                                                       "validation":scores})
        tensor_save(output/"checkpoint_last.pt",{"model":model.state_dict(),"optimizer":optimizer.state_dict(),
             "rng_cpu":torch.get_rng_state(),"rng_gpu":torch.cuda.get_rng_state(),"epoch":epoch,
             "effective":effective,"best":best,"selected_epoch":best_epoch})
        emit_log(output/"epochs.jsonl",{"epoch":epoch,"train":{key:value/n_batch for key,value in values.items()},
                 "train_batches":n_batch,"train_dialogues":len(order),"train_utterances":total,
                 "course_ratio":ratio,"validation":scores,"selected_epoch":best_epoch,
                 "peak_gpu_bytes":torch.cuda.max_memory_allocated(),"epoch_seconds":time.monotonic()-epoch_start})
    record={"model":args.model,"dataset":args.dataset,"seed":args.seed,"selected_epoch":best_epoch,
          "selected_validation_weighted_f1":best,"epochs_completed":config["epochs"],
          "checkpoint_sha256":sha256(output/"checkpoint_best.pt"),"last_checkpoint_sha256":sha256(output/"checkpoint_last.pt"),
          "epochs_sha256":sha256(output/"epochs.jsonl"),"criterion":SELECTION_FIELD,"test_labels_read":False,
          "feature_manifest_sha256":feature_sha,"effective_config_sha256":sha256(output/"effective.json"),
          "difficulty":difficulty,"elapsed_seconds":time.monotonic()-start}
    write_json(output/"selection.json",record)
    print(json.dumps(record),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("smoke","train"))
    parser.add_argument("model",choices=("m3net","cmerc"))
    parser.add_argument("dataset",choices=("IEMOCAP","MELD"))
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--host-gpu",type=int,required=True)
    parser.add_argument("--gpu-uuid",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--runtime",type=Path,default=FEATURES)
    parser.add_argument("--manifest",type=Path,default=MANIFEST)
    parser.add_argument("--difficulty",type=Path)
    parser.add_argument("--smoke-receipt",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    plan,adapter,model,config,location,gpu=setup(args)
    (smoke if args.stage=="smoke" else train_full)(args,adapter,model,config,location,gpu)


if __name__=="__main__":
    main()
