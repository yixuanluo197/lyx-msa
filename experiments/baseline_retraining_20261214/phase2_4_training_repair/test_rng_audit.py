"""Synthetic CPU checks for GRU-only scope and missing-gradient reporting."""
import importlib.util
from pathlib import Path

import pytest
import torch

P=Path(__file__).with_name('rng_audit.py');S=importlib.util.spec_from_file_location('phase24_rng_test',P)
a=importlib.util.module_from_spec(S);S.loader.exec_module(a)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.gru_l=torch.nn.GRU(3,4,num_layers=2,dropout=.5)


def test_only_actual_gru_call_sees_cudnn_disabled_and_flags_restore():
    model,teacher=Toy(),Toy();x=torch.randn(6,2,3)
    with torch.backends.cudnn.flags(enabled=True):
        with a.observe_gru(model,teacher,'gru_native') as flags:
            assert torch.backends.cudnn.enabled
            model.gru_l(x)[0].sum().backward();teacher.gru_l(x)
            assert torch.backends.cudnn.enabled
        assert flags=={'student':[False],'teacher':[False]}
        assert 'forward' not in model.gru_l.__dict__ and 'forward' not in teacher.gru_l.__dict__
        assert model.gru_l.weight_ih_l0.grad is not None


def test_control_keeps_released_cudnn_flag_inside_and_outside_gru():
    model,teacher=Toy(),Toy()
    with torch.backends.cudnn.flags(enabled=True):
        with a.observe_gru(model,teacher,'control') as flags:model.gru_l(torch.randn(6,2,3))
        assert flags['student']==[True] and torch.backends.cudnn.enabled


def test_scope_restores_overrides_on_failure():
    model,teacher=Toy(),Toy();before=torch.backends.cudnn.enabled
    with pytest.raises(RuntimeError):
        with a.observe_gru(model,teacher,'gru_native'):
            model.gru_l(torch.randn(6,2,3));raise RuntimeError('synthetic')
    assert torch.backends.cudnn.enabled==before
    assert 'forward' not in model.gru_l.__dict__ and 'forward' not in teacher.gru_l.__dict__
    with pytest.raises(ValueError):
        with a.paired_profile(model,teacher,'rank_mean'):pass


def test_unsupported_gradient_is_not_reported_as_zero():
    row=a.comparison_row('control','eval_with_grad',{'status':'unsupported_backend_path','error':'backend'})
    assert row['max_gradient_difference'] is None and row['max_logit_difference'] is None
    assert row['seed']==20261203 and row['model']=='cmerc'


def test_cost_is_paired_not_best_of_unmatched_trials():
    rows=[{'pair':n,'profile':p,'gpu_ms':v,'wall_seconds':v/1000}
          for n in range(3) for p,v in (('control',2.),('gru_native',3.))]
    result=a.timing_summary(rows)
    assert len(result['pairs'])==3
    assert result['median_native_over_control_gpu_ms']==1.5
    with pytest.raises(ValueError):a.timing_summary(rows[:-1])


def test_xp04_legacy_loss_matches_current_compatibility_formula_on_synthetic_logits():
    # Extract only the historical criterion class; do not import/execute its
    # training module or open any historical feature/label pickle.
    import ast
    root=Path(__file__).resolve().parents[3]
    source=root/'experiment_records/04_xp_mainline_validation/code/model_cm.py'
    tree=ast.parse(source.read_text())
    criterion=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FocalLoss')
    module=ast.fix_missing_locations(ast.Module(body=[criterion],type_ignores=[]))
    namespace={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}
    exec(compile(module,str(source),'exec'),namespace)
    import sys
    sys.path.insert(0,str(root))
    from baseline_protocol_repair.objectives import classification_loss
    generator=torch.Generator().manual_seed(91)
    scores=torch.randn(23,7,generator=generator,requires_grad=True)
    labels=torch.arange(23)%7
    old=namespace['FocalLoss']()(torch.log_softmax(scores,-1),labels)
    new=classification_loss(scores[None],labels[None],torch.ones(1,23,dtype=torch.bool),'MELD','legacy')
    old_grad=torch.autograd.grad(old,scores,retain_graph=True)[0]
    new_grad=torch.autograd.grad(new,scores)[0]
    assert torch.allclose(old,new,rtol=0,atol=1e-6)
    assert torch.allclose(old_grad,new_grad,rtol=0,atol=1e-6)
