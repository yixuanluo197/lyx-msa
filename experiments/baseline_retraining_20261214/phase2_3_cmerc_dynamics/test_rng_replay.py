"""CPU tests for replay isolation; all model/data fixtures are synthetic."""
import importlib.util
from pathlib import Path
import random

import numpy as np
import pytest
import torch

P = Path(__file__).with_name('rng_replay.py')
S = importlib.util.spec_from_file_location('rng_replay_under_test',P)
r = importlib.util.module_from_spec(S);S.loader.exec_module(r)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.bn=torch.nn.BatchNorm1d(4);self.dropout=torch.nn.Dropout(.5)
        self.fc=torch.nn.Linear(4,2)
    def forward(self,x):return self.fc(self.dropout(self.bn(x)))


def test_rng_state_fingerprints_depend_on_values_not_storage(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    random.seed(4);np.random.seed(5);torch.manual_seed(6)
    state=r.rng_state();before=r.rng_fingerprints(state)
    assert before==r.rng_fingerprints(r.rng_state())
    value=(random.random(),np.random.random(),torch.rand(3))
    r.restore_rng(state)
    assert before==r.rng_fingerprints(r.rng_state())
    assert value[0]==random.random() and value[1]==np.random.random()
    assert torch.equal(value[2],torch.rand(3))


def setup(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    torch.manual_seed(23);model=Toy();teacher=Toy().eval().requires_grad_(False)
    x=torch.arange(48).reshape(12,4).float()/13
    anchor=r.rng_state()
    def execute():
        scores=model(x);loss=scores.square().mean()
        grads=torch.autograd.grad(loss,tuple(model.parameters()),allow_unused=True)
        return scores.detach(),{'loss':float(loss.detach())},torch.cat([g.flatten() for g in grads]),{}
    return model,teacher,anchor,execute


def test_reset_replays_dropout_and_resets_bn_buffers(monkeypatch):
    model,teacher,anchor,execute=setup(monkeypatch)
    initial=r.clone_state(model);before=r.rng_fingerprints(r.rng_state())
    report=r.replay_condition(model,teacher,execute,anchor,training=True,reset_each=True,trials=4)
    assert report['max_absolute_logits_difference']==0
    assert report['max_absolute_loss_difference']==0
    assert report['max_absolute_gradient_difference']==0
    assert report['explicit_Dropout_decisions_same_on_common_nonzero_inputs']
    assert report['rng_before_same_all_trials']
    assert all(not row['model_buffers_unchanged_after_forward'] for row in report['trials'])
    assert r.state_matches(model,initial) and before==r.rng_fingerprints(r.rng_state())


def test_continuous_rng_changes_dropout_but_not_parameters(monkeypatch):
    model,teacher,anchor,execute=setup(monkeypatch)
    report=r.replay_condition(model,teacher,execute,anchor,training=True,reset_each=False,trials=4)
    assert report['max_absolute_logits_difference']>0
    assert report['max_absolute_gradient_difference']>0
    assert not report['explicit_Dropout_decisions_same_on_common_nonzero_inputs']
    assert not report['rng_before_same_all_trials']
    assert all(row['parameters_unchanged'] and row['teacher_parameters_and_buffers_unchanged'] for row in report['trials'])


def test_eval_does_not_consume_rng(monkeypatch):
    model,teacher,anchor,execute=setup(monkeypatch)
    report=r.replay_condition(model,teacher,execute,anchor,training=False,reset_each=False,trials=3)
    assert report['max_absolute_logits_difference']==0
    assert all(not row['rng_consumed'] and row['model_buffers_unchanged_after_forward'] for row in report['trials'])


def test_warn_only_scope_restores_flags_on_exception():
    before=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())
    with pytest.raises(RuntimeError):
        with r.scoped_warn_only():
            assert torch.are_deterministic_algorithms_enabled()
            assert torch.is_deterministic_algorithms_warn_only_enabled()
            raise RuntimeError('synthetic')
    assert before==(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled())


def test_index_add_instrumentation_preserves_operation_and_restores_method():
    original=torch.Tensor.index_add_
    with r.capture_index_add() as (actual,values,calls):
        output=torch.zeros(3).index_add_(0,torch.tensor([0,1,0]),torch.tensor([1.,2.,3.]))
        assert actual is original and calls['1d']==1 and not values
        assert torch.equal(output,torch.tensor([4.,2.,0.]))
    assert torch.Tensor.index_add_ is original


def test_reported_max_absolute_change_and_none_gradient_semantics():
    value=r.differences(torch.tensor([1.,2.]),torch.tensor([1.,2.25]))
    assert value['max_abs_difference']==.25 and value['changed_elements']==1
    assert r.differences(None,None) is None
    with pytest.raises(ValueError):r.differences(None,torch.ones(1))


def test_failed_trial_still_restores_model_teacher_rng_and_hooks(monkeypatch):
    model,teacher,anchor,execute=setup(monkeypatch)
    original=r.clone_state(model);before=r.rng_fingerprints(r.rng_state())
    mode=model.training;teacher_mode=teacher.training
    def failure():
        execute()
        raise RuntimeError('synthetic unsupported backend')
    with pytest.raises(RuntimeError,match='unsupported backend'):
        r.replay_condition(model,teacher,failure,anchor,training=True,reset_each=True,trials=3)
    assert r.state_matches(model,original)
    assert r.rng_fingerprints(r.rng_state())==before
    assert model.training==mode and teacher.training==teacher_mode
    assert all(not module._forward_hooks for module in model.modules())
