"""Frozen formula application remains label-free and preserves missing rows."""

import copy
import json
import numpy as np
import pytest

from .fit import fit
from .heldout_run import apply_parameters,verify_canonical_keys,sha
from .analysis import test_scores as score_arrays


def fixture():
    c0=np.array([.8,.4,.9,.6,.7,.2]);y=np.array([1,0,1,0,1,0])
    raw=np.arange(6,dtype=float)[:,None]/5
    observed=np.ones(raw.shape,dtype=bool)
    piecewise=fit(c0,y,raw,observed,.1)
    bias=fit(c0,y,np.empty((6,0)),np.empty((6,0),bool),0.,route=np.ones(6,bool))
    e1={"a":-.2,"b":1.1,"checkpoint_sha256":"a"*64,"fit_split":"validation"}
    logit={"intercept":-.1,"coefficients":[.2],"active_features":[True],"constant_features":[False],
           "feature_mean":[.5],"feature_scale":[.3]}
    parameters={"datasets":{"IEMOCAP":{"columns":[1],"seeds":{"20261203":{"piecewise":piecewise.receipt(),
        "piecewise_bias":bias.receipt(),"logit":logit,"e1":e1,"checkpoint_sha256":"a"*64}}}}}
    matrix=np.full((6,15),np.nan);mask=np.zeros((6,15),bool)
    matrix[:4,1]=raw[:4,0];mask[:4,1]=True
    job={"dataset":"IEMOCAP","seed":20261203,"checkpoint_sha256":"a"*64,"c0":c0,
         "clean_top1":np.array([0,1,2,3,4,5]),"keys":tuple(("d",str(i),i) for i in range(6)),
         "features":matrix,"observed":mask}
    return job,parameters


def test_frozen_application_needs_no_targets_and_preserves_fallback():
    job,params=fixture();before=copy.deepcopy(params)
    arrays=apply_parameters(job,params)
    assert params==before
    assert not {"labels","correct","known","r0"}&arrays.keys()
    for name in ("piecewise_e2","piecewise_bias","logit_e2"):
        assert np.array_equal(arrays[name][4:],job["c0"][4:])
    assert np.isnan(arrays["s"][4:]).all() and np.isnan(arrays["lambda"][4:]).all()
    s=arrays["s"][:4];c0=job["c0"][:4]
    expected=np.where(s<=.5,2*s*c0,c0+(1-c0)*(2*s-1))
    np.testing.assert_allclose(arrays["piecewise_e2"][:4],expected,atol=2e-15,rtol=0)


def test_checkpoint_or_missing_mask_mismatch_is_not_repaired():
    job,params=fixture();job["checkpoint_sha256"]="b"*64
    with pytest.raises(ValueError,match="checkpoint"):
        apply_parameters(job,params)
    job,params=fixture();job["features"][4,1]=0.
    with pytest.raises(ValueError,match="NaN/mask"):
        apply_parameters(job,params)


def test_unknown_test_label_is_excluded_from_metrics_not_predictions():
    job,params=fixture();arrays=apply_parameters(job,params)
    labels=np.array([0,0,2,0,4,-1])
    rows,bins=score_arrays("IEMOCAP",20261203,arrays,labels)
    full=next(row for row in rows if row["model"]=="E0" and row["scope"]=="full_test")
    assert full["n_canonical"]==6 and full["n_evaluable"]==5 and full["n_unknown_labels"]==1
    assert len(arrays["piecewise_e2"])==6 and len(bins)==75


def test_canonical_alignment_binds_raw_typed_ids_then_normalizes():
    raw=[(12,0,0),(12,1,1)]
    digest=sha(json.dumps(raw,separators=(",",":"),ensure_ascii=False).encode())
    keys=[("12","0",0),("12","1",1)]
    verify_canonical_keys(keys,raw,digest)
    with pytest.raises(ValueError,match="order"):
        verify_canonical_keys(keys[::-1],raw,digest)
    with pytest.raises(ValueError,match="signature"):
        verify_canonical_keys(keys,keys,digest)
