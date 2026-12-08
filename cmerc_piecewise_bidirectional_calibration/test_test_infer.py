"""Synthetic blind inference contracts; no real Test asset or checkpoint is read."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cmerc_piecewise_bidirectional_calibration import test_infer as api


def items_for(dataset="IEMOCAP"):
    width={"IEMOCAP":1582,"MELD":300}[dataset]
    return [{"dataset":dataset,"split":"test","dialogue_id":str(i),
             "utterance_ids":[str(2*i),str(2*i+1)],"utterance_indices":np.array([0,1]),
             "label_mask":torch.zeros(2,dtype=torch.bool),
             "features":{"text":torch.full((2,4,1024),.1),"audio":torch.full((2,width),.1),
                         "visual":torch.full((2,342),.1)},
             "valid":{mode:torch.ones(2,dtype=torch.bool) for mode in api.MODALITIES},
             "missing_reason":{mode:np.array(["",""]) for mode in api.MODALITIES}}
            for i in range(2)]


def roster_for(items):
    return [k for i,order in sorted(api.item_index(items)[1].items()) for k in order]


def case_for(items,mode="audio",condition="pitch_p1",index=0):
    rows=roster_for(items); contextual=items[0]["dataset"]=="MELD" and mode=="audio"
    positions=[0,1] if contextual else [index]
    return {"mode":mode,"condition":condition,"index":index,"key":rows[index],
            "start":0,"stop":len(positions),"positions":positions,
            "position_keys":[rows[p] for p in positions],
            "source_sha256":"a"*64,"edited_sha256":"b"*64}


def array_for(items,case):
    shape=items[0]["features"][case["mode"]].shape[1:]
    return {case["mode"]:np.full((case["stop"],*shape),.3,dtype=np.float32)}


def logits_for(item,classes=6):
    logits=torch.zeros((len(item["utterance_ids"]),classes))
    logits[:,0]=item["features"]["audio"][:,0]
    return torch.log_softmax(logits,-1).numpy()


def freeze_files(tmp_path):
    parameters=tmp_path/"parameters.json"
    parameters.write_text(json.dumps({"status":api.STATUS,"fit_split":"validation"}))
    lock=tmp_path/"freeze.json"
    lock.write_text(json.dumps({"status":api.STATUS,"fit_split":"validation",
        "test_assets_opened_before_freeze":False,"sealed_at_utc":"2026-12-08T00:00:00+00:00",
        "parameters_sha256":api.sha256_file(parameters)}))
    return parameters,lock


def test_local_patch_preserves_original_items_and_other_modalities():
    items=items_for();case=case_for(items);arrays=array_for(items,case)
    original=items[0]["features"]["audio"].clone()
    di,local,replacement,proof=api.assemble_case("IEMOCAP",items,roster_for(items),case,arrays)
    assert (di,local)==(0,0)
    assert torch.equal(items[0]["features"]["audio"],original)
    assert torch.equal(replacement["features"]["audio"][1],original[1])
    assert replacement["features"]["text"] is items[0]["features"]["text"]
    assert proof["changed_feature_rows"]==[0] and not proof["complete_dialogue_audio"]
    assert "labels" not in replacement


def test_contextual_meld_audio_keeps_full_context_and_frozen_missing_rows():
    items=items_for("MELD");case=case_for(items);arrays=array_for(items,case)
    items[0]["valid"]["audio"][1]=False
    items[0]["features"]["audio"][1]=0
    _,_,replacement,proof=api.assemble_case("MELD",items,roster_for(items),case,arrays)
    assert not replacement["valid"]["audio"][1]
    assert torch.all(replacement["features"]["audio"][1]==0)
    assert proof["complete_dialogue_audio"]
    case["position_keys"]=case["position_keys"][:1];case["positions"]=[0];case["stop"]=1
    with pytest.raises(ValueError,match="complete original dialogue"):
        api.assemble_case("MELD",items,roster_for(items),case,arrays)


def test_local_text_uses_exact_four_layer_shape_and_no_peer_edit():
    items=items_for();case=case_for(items,"text","mild");arrays=array_for(items,case)
    _,_,replacement,_=api.assemble_case("IEMOCAP",items,roster_for(items),case,arrays)
    assert tuple(replacement["features"]["text"].shape)==(2,4,1024)
    case["positions"]=[0,1];case["position_keys"]=roster_for(items)[:2];case["stop"]=2
    arrays["text"]=np.full((2,4,1024),.3,dtype=np.float32)
    with pytest.raises(ValueError,match="non-target"):
        api.assemble_case("IEMOCAP",items,roster_for(items),case,arrays)


@pytest.mark.parametrize("kind",["unavailable","unchanged","bad_dtype"])
def test_invalid_feature_patch_cannot_be_promoted(kind):
    items=items_for();case=case_for(items);arrays=array_for(items,case)
    if kind=="unavailable":items[0]["valid"]["audio"][0]=False
    if kind=="unchanged":arrays["audio"][:]=.1
    if kind=="bad_dtype":arrays["audio"]=arrays["audio"].astype(np.float64)
    with pytest.raises(ValueError):api.assemble_case("IEMOCAP",items,roster_for(items),case,arrays)


def test_clean_replay_requires_top1_even_with_small_probability_error():
    reference=np.log(np.array([[.5,.5,0.000001]])/1.000001)
    replay=np.log(np.array([[.499999,.500001,0.000001]])/1.000001)
    with pytest.raises(ValueError,match="original Top-1"):
        api._clean_check(reference,replay)
    assert api._clean_check(reference,reference)==(0.,0.)


def test_items_with_supervision_cannot_enter_inference():
    items=items_for();items[0]["labels"]=torch.zeros(2,dtype=torch.long)
    with pytest.raises(ValueError,match="label-absent"):
        api.item_index(items)


def test_freeze_guard_precedes_any_source_or_model_call(tmp_path,monkeypatch):
    monkeypatch.setattr(api,"prepare_items",lambda *a:pytest.fail("source opened before freeze"))
    with pytest.raises(ValueError,match="verified pre-Test"):
        api.run_missing("IEMOCAP",20261203,{},tmp_path/"q","cpu")


def test_supplemental_smoke_records_are_blind_and_reuse_existing(tmp_path,monkeypatch):
    items=items_for();case=case_for(items);roster=roster_for(items)
    other={**case,"condition":"pitch_m1","edited_sha256":"c"*64}
    context={"dataset":"IEMOCAP","seed":20261203,"keys":roster,"group":{},
             "clean_log_probabilities":np.concatenate([logits_for(i) for i in items]),
             "cases":[other,case],"existing":{api.physical_identity(other):{}},
             "feature_arrays":array_for(items,case)}
    positions,orders=api.item_index(items)
    monkeypatch.setattr(api,"prepare_items",lambda *a:(items,positions,orders))
    model=torch.nn.Linear(1,1)
    monkeypatch.setattr(api,"_source_model",lambda *a:(model,None,{"batch_size":2,"classes":6},None,{"checkpoint_sha256":"d"*64}))
    calls=[]
    def forward(_model,_adapter,_config,_device,current,lo,replacement=None):
        calls.append(replacement is not None)
        batch=current[lo:lo+2].copy()
        if replacement is not None:batch[replacement[0]-lo]=replacement[1]
        return {lo+i:logits_for(item) for i,item in enumerate(batch)}
    monkeypatch.setattr(api,"_forward_batch",forward)
    parameters,lock=freeze_files(tmp_path)
    records,receipt=api.run_missing("IEMOCAP",20261203,context,tmp_path/"smoke","cpu",max_cases=1,
                                  parameters_path=parameters,freeze_lock_path=lock)
    assert calls==[False,True]
    assert len(records)==1 and api.physical_identity(records[0])==api.physical_identity(case)
    assert set(records[0])=={"dataset","split","model","seed","mode","condition","index","key",
                            "edited_sha256","source_sha256","pair_id","clean_log_probabilities",
                            "corrupted_log_probabilities","checkpoint_sha256","feature_patch_sha256","status"}
    assert not any("label" in name or "correct" in name or name.startswith("e1") for name in records[0])
    assert receipt["phase"]=="smoke" and not receipt["labels_accessed"]
    assert receipt["parameters_sha256"]==api.sha256_file(parameters)
    assert receipt["records_sha256"]==api.sha256_file(Path(receipt["records_path"]))
    assert receipt["records_canonical_sha256"]==api.digest_json(records)
    assert not np.array_equal(records[0]["clean_log_probabilities"],records[0]["corrupted_log_probabilities"])
    with pytest.raises(FileExistsError):
        api.run_missing("IEMOCAP",20261203,context,tmp_path/"smoke","cpu",max_cases=1,
                        parameters_path=parameters,freeze_lock_path=lock)


def test_forward_rejects_any_non_sentinel_target_before_adapter(tmp_path,monkeypatch):
    from hybrid_feature_reproduction import train
    class Adapter:
        def forward_batch(self,*a):pytest.fail("supervised batch reached adapter")
    items=items_for();batch={"split":"test","label_mask":torch.zeros((2,2),dtype=torch.bool),
                           "labels":torch.zeros((2,2),dtype=torch.long)}
    monkeypatch.setattr(train,"official_batches",lambda *a:iter([batch]))
    with pytest.raises(ValueError,match="sentinel"):
        api._forward_batch(None,Adapter(),{"batch_size":2,"classes":6},"cpu",items,0)
