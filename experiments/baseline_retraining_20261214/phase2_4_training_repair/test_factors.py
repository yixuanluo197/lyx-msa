"""Exercise factor boundaries, arithmetic and state restoration."""
import pytest
import torch

from factors import gru_backend, ranking_terms, shared_order


def test_gru_backend_is_local_and_restores_after_failure():
    model = torch.nn.Module()
    model.gru_l = torch.nn.Identity()
    seen = []
    def observe(value):
        seen.append(torch.backends.cudnn.enabled)
        return value
    model.gru_l.forward = observe
    before = torch.backends.cudnn.enabled
    with pytest.raises(RuntimeError):
        with gru_backend(model):
            assert torch.backends.cudnn.enabled == before
            model.gru_l(0)
            raise RuntimeError('fixture')
    assert seen == [False]
    assert model.gru_l.forward is observe
    assert torch.backends.cudnn.enabled == before


@pytest.mark.parametrize(('profile', 'expected'), [('rank_mean', 2.0), ('rank_matched', 8.0)])
def test_rank_normalization_preserves_other_terms_and_gradient(profile, expected):
    x = torch.tensor(12.0, requires_grad=True)
    terms = {'classification': 1., 'rank': x, 'modal_contrast': 3., 'context_contrast': 4., 'loss': 9.}
    supports = {'views': {'a': {'eligible': 2}, 'b': {'eligible': 4}},
                'weights': {'rank': .005, 'modal_contrast': .05, 'context_contrast': .05}}
    new = ranking_terms(terms, supports, profile, reference_pairs=4)
    assert float(new['rank']) == expected
    assert float(new['loss']) == pytest.approx(1.35 + .005 * expected)
    assert float(torch.autograd.grad(new['loss'], x)[0]) == pytest.approx(.005 * expected / 12.)
    assert terms['rank'] is x
    assert ranking_terms(terms, supports, 'control') is terms


def test_shared_rank_ties_follow_canonical_order():
    def table(values):
        return [{'id': i, 'difficulty': x} for i, x in enumerate(values)]
    tables = [table([1, 0, 2]), table([0, 2, 3]), table([0, 0, 4])]
    assert shared_order(tables) == [0, 1, 2]
    with pytest.raises(ValueError):
        shared_order([tables[0], tables[1][::-1], tables[2]])
