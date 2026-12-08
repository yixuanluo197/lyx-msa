"""Synthetic blind-reading and sealing tests; no real held-out data is used."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import heldout


def test_json_projection_never_decodes_poisoned_excluded_values(monkeypatch):
    original = json.loads
    decoded = []
    def audited(raw, *args, **kwargs):
        fragment = raw.decode() if isinstance(raw, bytes) else raw
        decoded.append(fragment)
        if "POISONED_VALUE" in fragment:
            raise AssertionError("Excluded value was deserialized")
        return original(raw, *args, **kwargs)
    monkeypatch.setattr(heldout.json, "loads", audited)
    raw = b'{"label":{"secret":"POISONED_VALUE","deep":[1,{"x":true}]},"dataset":"MELD","clean_probs":[0.2,0.8],"correct":false}'
    assert heldout.project_json(raw, {"dataset", "clean_probs"}) == {"dataset":"MELD","clean_probs":[.2,.8]}
    assert not any("POISONED_VALUE" in fragment for fragment in decoded)


def test_nested_json_projection_skips_nested_labels():
    raw = b'{"components":{"text":{"condition":"mild","label":123,"edited_sha256":"abc"},"audio":{"label":77}},"label":9}'
    expected = {"components":{"text":{"condition":"mild","edited_sha256":"abc"}}}
    assert heldout.project_json(raw, {"components":{"text":{"condition":True,"edited_sha256":True}}}) == expected


def test_excluded_huge_integer_is_not_materialized():
    raw = b'{"label":'+b'1'*10000+b',"seed":42}'
    assert heldout.project_json(raw, ["seed"]) == {"seed":42}


@pytest.mark.parametrize("name", ["labels","known","clean_correct","ground_truth","test_metrics"])
def test_forbidden_projection_requests_are_rejected(name):
    with pytest.raises(ValueError, match="cannot request"):
        heldout.project_json(b'{}', {name})


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b'{"x":1} trailing', b'{"x":[1,]}', b'{"x":"bad\\q"}', b'{"x":nan}'])
def test_malformed_or_ambiguous_json_rejected(raw):
    with pytest.raises(ValueError):
        heldout.project_json(raw, {"x"})


def test_object_leaf_requires_explicit_nested_fields():
    with pytest.raises(ValueError, match="explicit nested"):
        heldout.project_json(b'{"qc":{"label":1}}', {"qc"})


def test_lazy_npz_never_reads_object_label_member(tmp_path):
    path = tmp_path/'prediction.npz'
    np.savez_compressed(path, dialogue_id=np.array(['d']), log_probabilities=np.log([[.4,.6]]),
                        labels=np.array([object()], dtype=object), known=np.array([True]))
    values = heldout.read_npz_members(path, ["dialogue_id","log_probabilities"])
    assert set(values)=={"dialogue_id","log_probabilities"}
    assert values['dialogue_id'].tolist()==['d']
    with pytest.raises(ValueError,match="permit"):
        heldout.read_npz_members(path,["labels"])


def fake_freeze(tmp_path):
    params=tmp_path/'parameters.json';lock=tmp_path/'freeze.json'
    params.write_text(json.dumps({'status':heldout.STATUS,'fit_split':'validation'}))
    lock.write_text(json.dumps({'status':heldout.STATUS,'fit_split':'validation',
                               'test_assets_opened_before_freeze':False,'sealed_at_utc':'2026-12-08T00:00:00Z',
                               'parameters_sha256':heldout.sha256_file(params)}))
    return params,lock


def test_guard_checks_freeze_before_touching_prediction(tmp_path):
    params,lock=fake_freeze(tmp_path)
    params.write_text('changed')
    with pytest.raises(ValueError,match="parameter bytes"):
        heldout.guarded_npz(tmp_path/'DO_NOT_OPEN.npz',["log_probabilities"],parameters_path=params,
                            freeze_lock_path=lock,expected_sha256='bad')


def test_projected_jsonl_authenticates_whole_bytes_and_excludes_labels(tmp_path):
    params,lock=fake_freeze(tmp_path);path=tmp_path/'behavior.jsonl'
    path.write_bytes(b'{"seed":1,"label":"secret"}\n{"seed":2,"label":"secret"}\n')
    kwargs=dict(parameters_path=params,freeze_lock_path=lock,expected_sha256=heldout.sha256_file(path))
    assert list(heldout.iter_projected_jsonl(path,['seed'],**kwargs))==[{'seed':1},{'seed':2}]
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match="SHA-256"):
        list(heldout.iter_projected_jsonl(path,['seed'],**kwargs))


def predictions(tmp_path):
    result={}
    for dataset in ['IEMOCAP','MELD']:
        for seed in range(20261203,20261208):
            path=tmp_path/f'{dataset}_{seed}.npz'
            np.savez_compressed(path, dialogue_id=np.array(['d']),utterance_id=np.array(['u']),
                                source_utterance_index=np.array([0]),clean_top1=np.array([1]),available=np.array([True]),
                                c0=np.array([.7]),e1=np.array([.65]),piecewise_bias=np.array([.6]),
                                logit_e2=np.array([.6]),piecewise_e2=np.array([.6]))
            result[f'{dataset}/{seed}']=path
    return result


def test_labels_require_all_predictions_sealed_and_unchanged(tmp_path):
    params,lock=fake_freeze(tmp_path);seal=tmp_path/'predictions.json';labels=tmp_path/'labels.json'
    labels.write_text(json.dumps({'datasets':{'IEMOCAP':{'raw':[1,-1]}}}))
    kwargs=dict(dataset='IEMOCAP',label_schema='av',seal_path=seal,parameters_path=params,freeze_lock_path=lock)
    with pytest.raises(FileNotFoundError):
        heldout.read_test_labels_after_seal(labels,heldout.sha256_file(labels),**kwargs)
    paths=predictions(tmp_path)
    heldout.create_prediction_seal(paths,seal,parameters_path=params,freeze_lock_path=lock)
    assert heldout.read_test_labels_after_seal(labels,heldout.sha256_file(labels),**kwargs).tolist()==[1,-1]
    next(iter(paths.values())).write_bytes(b'changed')
    with pytest.raises(ValueError,match="prediction bytes"):
        heldout.read_test_labels_after_seal(labels,heldout.sha256_file(labels),**kwargs)


def test_incomplete_prediction_set_or_label_members_cannot_seal(tmp_path):
    params,lock=fake_freeze(tmp_path);paths=predictions(tmp_path)
    kwargs=dict(parameters_path=params,freeze_lock_path=lock)
    with pytest.raises(ValueError,match="all two-dataset"):
        heldout.create_prediction_seal(dict(list(paths.items())[:9]),tmp_path/'seal.json',**kwargs)
    np.savez_compressed(next(iter(paths.values())),C0=np.array([.5]),labels=np.array([1]))
    with pytest.raises(ValueError,match="label-derived"):
        heldout.create_prediction_seal(paths,tmp_path/'seal.json',**kwargs)


def test_frozen_e1_is_pure_checkpoint_bound_mapping():
    record={'dataset':'MELD','model':'cmerc','seed':1,'checkpoint_sha256':'abc','fit_status':'success','a':-.5,'b':2.}
    params={'schema':'lyx_clean_e1_logistic_v1','fit_split':'validation','calibrators':{'MELD/cmerc/1':record}}
    c0=np.array([0.,.5,1.]);actual=heldout.apply_frozen_e1(params,'MELD',1,'abc',c0)
    assert np.allclose(actual,1/(1+np.exp(-(-.5+2*c0))))
    assert np.array_equal(c0,[0.,.5,1.])
    with pytest.raises(ValueError,match="checkpoint"):
        heldout.apply_frozen_e1(params,'MELD',1,'different',c0)


def replace_npz(path, **updates):
    with np.load(path,allow_pickle=False) as reader:
        values={name:reader[name] for name in reader.files}
    values.update(updates)
    np.savez_compressed(path,**values)


def test_prediction_seal_rejects_wrong_seed_keys_even_with_ten_files(tmp_path):
    params,lock=fake_freeze(tmp_path);paths=predictions(tmp_path)
    paths['MELD/999']=paths.pop('MELD/20261203')
    with pytest.raises(ValueError,match="all two-dataset"):
        heldout.create_prediction_seal(paths,tmp_path/'seal.json',parameters_path=params,freeze_lock_path=lock)


def test_prediction_seal_rejects_missing_model_predictions(tmp_path):
    params,lock=fake_freeze(tmp_path);paths=predictions(tmp_path)
    path=next(iter(paths.values()))
    np.savez_compressed(path,c0=np.array([.5]))
    with pytest.raises(ValueError,match="every required"):
        heldout.create_prediction_seal(paths,tmp_path/'seal.json',parameters_path=params,freeze_lock_path=lock)


def test_prediction_seal_checks_fallback_and_optional_scores(tmp_path):
    params,lock=fake_freeze(tmp_path);paths=predictions(tmp_path);path=next(iter(paths.values()))
    replace_npz(path,available=np.array([False]))
    with pytest.raises(ValueError,match="C0 exactly"):
        heldout.create_prediction_seal(paths,tmp_path/'seal.json',parameters_path=params,freeze_lock_path=lock)
    replace_npz(path,piecewise_bias=np.array([.7]),logit_e2=np.array([.7]),piecewise_e2=np.array([.7]),s=np.array([np.nan]))
    result=heldout.create_prediction_seal(paths,tmp_path/'seal.json',parameters_path=params,freeze_lock_path=lock)
    assert result['predictions'][next(iter(paths))]['available_rows']==0


def test_prediction_seal_checks_canonical_seed_rosters(tmp_path):
    params,lock=fake_freeze(tmp_path);paths=predictions(tmp_path)
    replace_npz(paths['IEMOCAP/20261207'],utterance_id=np.array(['different']))
    with pytest.raises(ValueError,match="Canonical prediction identities"):
        heldout.create_prediction_seal(paths,tmp_path/'seal.json',parameters_path=params,freeze_lock_path=lock)
