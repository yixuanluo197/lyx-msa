"""Pre-Test model choice is fixed solely by Validation gain and simplicity."""

from .protocol import choose


def candidate(name,brier,passed):
    return {"model":"Piecewise_"+name,"scope":"full_validation","descriptive_gain":passed,"brier_mean":brier}


def test_no_success_keeps_prespecified_model_without_effect_claim():
    selected,receipt=choose([candidate("D_only",.1,False),candidate("mu_only",.09,False),candidate("D_mu",.2,False)])
    assert selected=="D_mu" and not receipt["validated_incremental_method"]


def test_successful_simple_model_can_replace_unsuccessful_combo():
    selected,receipt=choose([candidate("D_only",.1,True),candidate("mu_only",.09,False),candidate("D_mu",.08,False)])
    assert selected=="D_only" and receipt["validated_incremental_method"]


def test_near_mean_brier_prefers_fewer_features_before_test():
    selected,_=choose([candidate("D_only",.10005,True),candidate("mu_only",.101,True),candidate("D_mu",.1,True)])
    assert selected=="D_only"
    selected,_=choose([candidate("D_only",.1002,True),candidate("D_mu",.1,True)])
    assert selected=="D_mu"


def test_active_subset_cannot_override_full_validation_selection():
    row=candidate("D_only",.01,True);row["scope"]="active_subset"
    selected,_=choose([row,candidate("D_mu",.2,False)])
    assert selected=="D_mu"
