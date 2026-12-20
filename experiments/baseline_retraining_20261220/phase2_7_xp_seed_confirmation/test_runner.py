"""CPU checks for fixed run scope, inherited configuration and Brier mask."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('xpseed_runner',Path(__file__).with_name('runner.py'))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_exact_grid_and_configuration():
    assert r.SEEDS == (42,2024,3407,67137)
    assert len(r.SEEDS)*len(r.MODELS)==8
    assert len(set(r.GPU_BY_SEED.values()))==4
    for seed in r.SEEDS:
        a,b=(r.configuration(seed,m) for m in r.MODELS)
        assert {k:v for k,v in a.items() if k!='model'}=={k:v for k,v in b.items() if k!='model'}
        assert a['epochs']==80 and a['lr']==1e-4 and a['rank_weight']==.005
        assert a['arm']=='D' and a['batch_size']==16 and a['epoch_reseed']
    with pytest.raises(ValueError):r.configuration(1475,'m3net')
    with pytest.raises(ValueError):r.configuration(42,'other')


def test_brier_excludes_unknown_and_checks_alignment():
    probs=np.array([[.8,.2],[.99,.01],[.25,.75]])
    labels=np.array([0,-1,1])
    assert r.brier(np.log(probs),labels,labels>=0)==pytest.approx((.08+.125)/2)
    with pytest.raises(ValueError):r.brier(np.log(probs),labels,np.ones(3,dtype=bool))
