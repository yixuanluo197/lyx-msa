"""CPU tests for LOSO grid, fold isolation, batch fallback, and Brier."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('loso_runner',Path(__file__).with_name('runner.py'))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_scope_and_inherited_configuration():
    assert r.SEEDS == (20261203,20261205,20261207)
    assert r.FOLDS == (1,2,3,4)
    assert len(r.SEEDS)*len(r.FOLDS)*len(r.MODELS)==24
    assert len(set(r.GPU_BY_FOLD.values()))==4
    for seed in r.SEEDS:
        a,b=(r.configuration(seed,m) for m in r.MODELS)
        assert {k:v for k,v in a.items() if k!='model'}=={k:v for k,v in b.items() if k!='model'}
        assert a['epochs']==80 and a['lr']==1e-4 and a['rank_weight']==.005
        assert a['arm']=='D' and a['batch_size']==16 and a['epoch_reseed']
    with pytest.raises(ValueError):r.configuration(1475,'m3net')
    with pytest.raises(ValueError):r.case_path('/tmp',5,20261203)


def test_fold_partition_preserves_order_and_retags():
    train=[{'dialogue_id':f'Ses0{i}T','split':'train'} for i in r.FOLDS]
    val=[{'dialogue_id':f'Ses0{i}V','split':'validation'} for i in r.FOLDS]
    fit,held=r.fold_partition(train,val,2)
    assert [x['dialogue_id'] for x in fit]==['Ses01T','Ses03T','Ses04T','Ses01V','Ses03V','Ses04V']
    assert [x['dialogue_id'] for x in held]==['Ses02T','Ses02V']
    assert all(x['split']=='train' for x in fit)
    assert all(x['split']=='validation' for x in held)
    with pytest.raises(ValueError):r.fold_partition(train,[*val,{'dialogue_id':'Ses05V'}],1)
    with pytest.raises(ValueError):r.fold_partition(train,[*val,train[0]],1)


def test_capacity_partition_preserves_unchanged_blocks_and_splits_only_oversized():
    items=[{'utterance_ids':list(range(n))} for n in (4,2,3,9,3,2,4)]
    cfg={'batch_size':3,'max_utterances':10}
    groups,oversized=r.batch_partition(items,range(7),cfg)
    assert groups==[[0,1,2],[3],[4,5],[6]]
    assert oversized==1
    assert r.batch_evidence(items,range(7),cfg)['max_batch_utterances']==9


def test_brier_excludes_unknown_and_checks_alignment():
    probs=np.array([[.8,.2],[.99,.01],[.25,.75]])
    labels=np.array([0,-1,1])
    assert r.brier(np.log(probs),labels,labels>=0)==pytest.approx((.08+.125)/2)
    with pytest.raises(ValueError):r.brier(np.log(probs),labels,np.ones(3,dtype=bool))
