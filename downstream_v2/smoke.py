"""Run the original-model trace and production MELD validity-mask smoke gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
MANIFEST = REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
MODALITIES = ("text", "audio", "visual")
CASES = ("all_valid", "visual_missing", "audio_visual_missing", "mixed")
SEED = 20261203


def _clone_batch(current):
    out = {key: value.clone() if torch.is_tensor(value) else value for key, value in current.items()}
    out["modality_valid"] = {key: value.clone() for key, value in current["modality_valid"].items()}
    out["text_layers"] = tuple(out["text"].unbind(dim=2))
    return out


def make_fixture(case, lengths=(5, 3)):
    if case not in CASES:
        raise ValueError(f"Unregistered smoke fixture {case}")
    t, b = max(lengths), len(lengths)
    generator = torch.Generator().manual_seed(SEED)
    umask = torch.arange(t)[None] < torch.as_tensor(lengths)[:, None]
    valid = {modality: umask.clone() for modality in MODALITIES}
    if case in ("visual_missing", "audio_visual_missing"):
        valid["visual"][0] = False
        if case == "audio_visual_missing":
            valid["audio"][0] = False
            valid["audio"][1, 0] = valid["visual"][1, 0] = False
    if case == "mixed":
        valid["visual"][0, [1, 3]] = False
        valid["visual"][1, 0] = False
        valid["audio"][0, 3] = False
    shapes = {"text": (t, b, 4, 1024), "audio": (t, b, 300), "visual": (t, b, 342)}
    batch = {}
    for modality, shape in shapes.items():
        payload = torch.randn(shape, generator=generator)
        payload[~valid[modality].T] = 0
        batch[modality] = payload
    qmask = torch.zeros(t, b, 9)
    for i, length in enumerate(lengths):
        qmask[torch.arange(length), i, (torch.arange(length) + i) % 3] = 1
    supervised = umask.clone()
    supervised[0, 1] = False
    labels = (torch.arange(t * b).reshape(b, t) + 1) % 7
    labels[~supervised] = -1
    batch.update(text_layers=tuple(batch["text"].unbind(dim=2)), qmask=qmask,
                 umask=umask, modality_valid=valid, label_mask=supervised, labels=labels,
                 lengths=list(lengths), dialogue_ids=list(range(b)),
                 utterance_ids=[list(range(n)) for n in lengths],
                 utterance_indices=[list(range(n)) for n in lengths],
                 utterance_time_seconds=[[(float(i), i + 0.5) for i in range(n)] for n in lengths])
    return batch


def original_model(kind):
    if kind == "m3net":
        from model import Model
    elif kind == "cmerc":
        from model_cm import Model
    else:
        raise ValueError(kind)
    return Model("GRU", 1024, 1024, 150, 100, 100, 100, 512,
                 n_speakers=9, max_seq_len=200, window_past=10, window_future=10,
                 n_classes=7, context_attention="general", dropout=0.4, no_cuda=True,
                 graph_type="hyper", graph_construct="direct", use_residue=False,
                 D_m_v=342, D_m_a=300, modals="avl", att_type="concat_DHT",
                 av_using_lstm=False, dataset="MELD", use_speaker=True,
                 use_modal=False, norm="BN", num_L=3, num_K=3)


def _stock_forward(model, batch):
    # Original graph constructors hardcode .cuda() even with no_cuda=True.
    # This test-only device shim leaves every graph, projection and head operation intact.
    lengths = batch["umask"].sum(1).tolist()
    with patch.object(torch.Tensor, "cuda", lambda x, *a, **k: x):
        return model(list(batch["text_layers"]), batch["qmask"], batch["umask"],
                     lengths, batch["audio"], batch["visual"], 0)[0]


def original_trace(kind):
    torch.manual_seed(SEED)
    model = original_model(kind).eval()
    fixture = make_fixture("mixed")
    hidden = {}
    feature_hooks = [
        ("visual_projection", model.linear_v),
        ("graph_projection", model.graph_model.fc1),
        ("first_hypergraph_output", model.graph_model.hyperconv1),
        ("first_high_frequency_message", model.graph_model.conv1),
    ]
    handles = [
        module.register_forward_hook(lambda _m, _i, out, tag=tag: hidden.__setitem__(tag, out.detach()))
        for tag, module in feature_hooks
    ]
    handles += [
        model.graph_model.hyperconv1.register_forward_pre_hook(
            lambda _m, args: hidden.__setitem__("incidence", args[1].detach())),
        model.graph_model.conv1.register_forward_pre_hook(
            lambda _m, args: hidden.__setitem__("edges", args[1].detach())),
        model.smax_fc.register_forward_pre_hook(
            lambda _m, args: hidden.__setitem__("head_input", args[0].detach())),
    ]
    try:
        with torch.no_grad():
            result = _stock_forward(model, fixture)
    finally:
        for hook in handles:
            hook.remove()
    valid = fixture["modality_valid"]["visual"]
    length = fixture["umask"].sum(1).tolist()
    target = fixture["umask"] & ~valid
    first = 0
    target_nodes = []
    for b, steps in enumerate(length):
        target_nodes.extend([first + 2 * steps + t for t in range(steps) if target[b, t]])
        first += 3 * steps
    graph_mask = torch.tensor(target_nodes, dtype=torch.long)
    packed = target[fixture["umask"]]
    features = hidden["head_input"]
    visual_slice = features.size(1) * 2 // 3
    counterfactual = features.clone()
    counterfactual[packed, visual_slice:] = 0
    trace = {
        "missing_visual_utterances": int(target.sum()),
        "raw_missing_visual_max_abs": float(fixture["visual"][target.T].abs().max()),
        "visual_linear_max_abs": float(hidden["visual_projection"][target.T].abs().max()),
        "graph_projection_max_abs": float(hidden["graph_projection"][graph_mask].abs().max()),
        "first_hypergraph_max_abs": float(hidden["first_hypergraph_output"][graph_mask].abs().max()),
        "first_high_frequency_message_max_abs": float(hidden["first_high_frequency_message"][graph_mask].abs().max()),
        "absent_hypergraph_memberships": int(torch.isin(hidden["incidence"][0], graph_mask).sum()),
        "outgoing_high_frequency_edges_from_absent": int(torch.isin(hidden["edges"][0], graph_mask).sum()),
        "incoming_high_frequency_edges_to_absent": int(torch.isin(hidden["edges"][1], graph_mask).sum()),
        "head_visual_input_max_abs": float(features[packed, visual_slice:].abs().max()),
        "log_probability_difference_if_head_visual_slot_removed": float(
            (model.smax_fc(counterfactual).log_softmax(dim=-1) - result).abs().max().detach()),
    }
    assert trace["raw_missing_visual_max_abs"] == 0
    for stage in ("visual_linear_max_abs", "graph_projection_max_abs", "first_hypergraph_max_abs",
                  "first_high_frequency_message_max_abs", "head_visual_input_max_abs",
                  "log_probability_difference_if_head_visual_slot_removed"):
        assert trace[stage] > 0, f"Expected bias or context-induced phantom visual signal at {stage}"
    assert min(trace["absent_hypergraph_memberships"], trace["outgoing_high_frequency_edges_from_absent"],
               trace["incoming_high_frequency_edges_to_absent"]) > 0
    return trace


def _max(tensor):
    return tensor.abs().max().item() if tensor.numel() else 0.0


def _adapted(kind, model, example):
    if kind == "m3net":
        from .m3net_adapter import forward_batch
        return forward_batch(model, example, diagnostics=True)
    from .cmerc_adapter import forward_batch
    return forward_batch(model, example)


def _fusion_blocks(result, rows):
    if "fusion" in result:
        return dict(zip(MODALITIES, result["fusion"][rows].chunk(3, dim=-1)))
    return result["modality_features"]


def _check_result(result, batch):
    active = batch["umask"]
    logits = result["logits"]
    assert logits.shape == (*active.shape, 7)
    assert torch.isfinite(logits).all()
    probabilities = logits[active].softmax(-1)
    assert bool(probabilities.ge(0).all() and probabilities.le(1).all())
    torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(probabilities[:, 0]), atol=1e-6, rtol=0)
    assert _max(logits[~active]) == 0
    blocks = _fusion_blocks(result, active)
    summary = {}
    for modality, values in blocks.items():
        mask = batch["modality_valid"][modality][active]
        assert len(values) == int(active.sum())
        assert torch.isfinite(values).all()
        missing_max = _max(values[~mask])
        available_max = _max(values[mask])
        assert missing_max == 0, f"{modality} input reached classifier through a false observation"
        assert not mask.any() or available_max > 0
        summary[modality] = {"missing": int((~mask).sum()), "masked_fusion_max_abs": missing_max,
                             "present_fusion_max_abs": available_max}
        if "projected" in result:
            projected = result["projected"][modality]
            missing_max = _max(projected[~batch["modality_valid"][modality].T])
            assert missing_max == 0
            summary[modality]["masked_projection_max_abs"] = missing_max
    if "modality_nodes" in result:
        for modality, values in result["modality_nodes"].items():
            assert torch.equal(values, batch["modality_valid"][modality][active])
    return summary


def _stable_order(kind, model, example, batch_logits):
    max_error = 0.0
    for b, length in enumerate(example["umask"].sum(1).tolist()):
        def select(key):
            # Keep Tmax fixed when the released text BiGRU traverses right padding.
            return example[key][:, b:b+1]
        solo = {key: select(key) for key in (*MODALITIES, "qmask")}
        solo.update(text_layers=tuple(solo["text"].unbind(dim=2)), lengths=[length],
                    umask=example["umask"][b:b+1], labels=example["labels"][b:b+1],
                    label_mask=example["label_mask"][b:b+1],
                    modality_valid={key: mask[b:b+1] for key, mask in example["modality_valid"].items()})
        alone = _adapted(kind, model, solo)["logits"][0, :length]
        torch.testing.assert_close(alone, batch_logits[b, :length], atol=3e-5, rtol=1e-4)
        max_error = max(max_error, _max(alone - batch_logits[b, :length]))
    return max_error


def _actual_supervision(kind, model, fixture):
    from .objectives import classification_loss
    training = _clone_batch(fixture)
    for modality in MODALITIES:
        training[modality].requires_grad_()
    training["text_layers"] = tuple(training["text"].unbind(dim=2))
    torch.manual_seed(SEED+17)
    model.train()
    result = _adapted(kind, model, training)
    output = result["logits"]
    output.retain_grad()
    label = training["labels"]
    valid = training["label_mask"] & training["umask"]
    possible_poison = label.clone()
    possible_poison[~valid] = 999_999
    loss = classification_loss(output, label, valid, "MELD")
    ignored = classification_loss(output, possible_poison, valid, "MELD")
    torch.testing.assert_close(ignored, loss, rtol=0, atol=0)
    aux = {}
    optimized = loss
    if kind == "cmerc":
        from .cmerc_adapter import paper_views, training_loss
        branches = paper_views(model, training)
        terms = training_loss(model,training,result,views=branches)
        changed = training_loss(model,{**training,"labels":possible_poison},result,views=branches)
        for key in terms:
            assert torch.isfinite(terms[key])
            torch.testing.assert_close(terms[key], changed[key], rtol=0, atol=0)
        optimized = terms["loss"]
        aux = {"original_cmerc_terms": {key: float(value.detach()) for key,value in terms.items()},
               "auxiliary_unknown_target_invariance": True}
    assert torch.isfinite(optimized)
    optimized.backward()
    assert output.grad is not None and _max(output.grad[~valid]) == 0
    assert _max(output.grad[valid]) > 0
    for parameter in model.parameters():
        assert parameter.grad is None or torch.isfinite(parameter.grad).all()
    grad = {}
    for modality in MODALITIES:
        tensor = training[modality]
        observed = training["modality_valid"][modality].T
        missing = _max(tensor.grad[~observed]) if tensor.grad is not None else 0.0
        maximum = _max(tensor.grad[observed]) if tensor.grad is not None else 0.0
        assert missing == 0 and (not observed.any() or maximum > 0)
        grad[modality] = {"missing_max_abs": missing, "present_max_abs": maximum}
    model.zero_grad(set_to_none=True)
    return {"finite": True, "loss": float(loss.detach()), "masked_output_grad_max_abs": 0.0,
            "unknown_target_changed_to_out_of_range_loss_difference": float((ignored-loss).detach()),
            "input_grad": grad, "supervised_count": int(valid.sum()),
            "unknown_real_rows": int((training["umask"] & ~valid).sum()), **aux}


def exercise(kind, model, example, *, backward=True):
    baseline_mask = example["umask"].clone()
    baseline_qmask = example["qmask"].clone()
    baseline_validity = {key: value.clone() for key, value in example["modality_valid"].items()}
    model.eval()
    with torch.no_grad():
        original = _adapted(kind, model, example)
        mask_summary = _check_result(original, example)
        poisoned = _clone_batch(example)
        for modality in MODALITIES:
            poisoned[modality][~example["modality_valid"][modality].T] = float("nan")
        poisoned["text_layers"] = tuple(poisoned["text"].unbind(dim=2))
        preserved = _adapted(kind, model, poisoned)
        torch.testing.assert_close(preserved["logits"], original["logits"], atol=0, rtol=0)
        _check_result(preserved, poisoned)
        order_error = _stable_order(kind, model, example, original["logits"])
        representative = example["modality_valid"]["visual"].nonzero(as_tuple=False)[0]
        b, t = representative.tolist()
        evidence = _clone_batch(example)
        evidence["visual"][t, b] *= -4
        changed = _adapted(kind, model, evidence)["logits"]
        delta = changed - original["logits"]
        own_delta = _max(delta[b, t])
        neighbors = example["umask"][b].clone()
        neighbors[t] = False
        neighbor_delta = _max(delta[b, neighbors])
        assert own_delta > 1e-6 and neighbor_delta > 1e-7
    assert torch.equal(example["umask"], baseline_mask)
    assert torch.equal(example["qmask"], baseline_qmask)
    assert all(torch.equal(example["modality_valid"][key], mask) for key, mask in baseline_validity.items())
    result = {
        "shapes": {key: list(example[key].shape) for key in (*MODALITIES, "qmask", "umask", "label_mask")},
        "masked_intermediates": mask_summary,
        "invalid_raw_payload": "NaN at every absent modality or padding slot",
        "invalid_payload_logit_max_abs_difference": _max(preserved["logits"] - original["logits"]),
        "valid_visual_own_logit_max_abs_difference": own_delta,
        "valid_visual_neighbor_logit_max_abs_difference": neighbor_delta,
        "batch_vs_solo_order_max_abs_difference": order_error,
        "time_or_speaker_masks_changed": False,
        "probabilities_finite_normalized": True,
    }
    if backward:
        result["training_backward"] = _actual_supervision(kind, model, example)
    return result


def _model_parts(kind):
    if kind == "m3net":
        from . import m3net_adapter as api
    else:
        from . import cmerc_adapter as api
    return api


def parity(kind, adapted, fixture):
    stock = original_model(kind).eval()
    # Both production wrappers inherit the original layer names. Some versions
    # expose the base network as a submodule for the auxiliary CMERC branches.
    states = (adapted, getattr(adapted, "main", None), getattr(adapted, "base", None),
              getattr(adapted, "model", None))
    if hasattr(adapted, "branches"):
        states += tuple(adapted.branches.values())
    match = next((part for part in states if part is not None and
                  set(part.state_dict()) == set(stock.state_dict())), None)
    if match is None:
        raise AssertionError(f"{kind}: cannot find original-compatible main branch")
    stock.load_state_dict(match.state_dict(), strict=True)
    adapted.eval()
    with torch.no_grad():
        actual = _adapted(kind, adapted, fixture)["logits"][fixture["umask"]].log_softmax(-1)
        original = _stock_forward(stock, fixture)
    torch.testing.assert_close(actual, original, atol=2e-5, rtol=2e-5)
    return {"finite_original_equal_width_comparison": True,
            "max_absolute_log_probability_error": _max(actual-original),
            "all_dialogues_equal_length": True,
            "model_torch_cuda_monkeypatch_only_on_original_cpu_reference": True}


def _real_batches(runtime, manifest):
    from .data import collate_dialogues, prepare_dialogues
    for role in ("train", "validation"):
        items = prepare_dialogues(runtime, manifest, "MELD", role)
        sample = [item for item in items if item["valid"]["visual"].any()
                  and not item["valid"]["visual"].all() and 3 <= len(item["utterance_ids"]) <= 12][:2]
        assert len(sample) == 2, f"Did not find a minimal real canonical {role} selector"
        example = collate_dialogues(sample)
        assert example["dialogue_ids"] == [item["dialogue_id"] for item in sample]
        assert [list(ids) for ids in example["utterance_ids"]] == [list(item["utterance_ids"]) for item in sample]
        for i, item in enumerate(sample):
            count = len(item["utterance_ids"])
            assert example["umask"][i].sum().item() == count
            indices = list(item["utterance_indices"])
            assert indices == list(range(count))
            assert item["valid"]["visual"].tolist() == example["modality_valid"]["visual"][i,:count].tolist()
            assert item["label_mask"].tolist() == example["label_mask"][i,:count].tolist()
        yield role, example


def run(args):
    torch.set_num_threads(args.threads)
    evidence = {
        "device": "cpu", "torch_version": torch.__version__, "seed": SEED, "classifier_dataset": "MELD",
        "test_labels_read": False, "formal_training_steps": 0, "legacy": {}, "production": {},
    }
    for kind in args.models:
        evidence["legacy"][kind] = original_trace(kind)
    if not args.legacy_only:
        for kind in args.models:
            torch.manual_seed(SEED)
            api = _model_parts(kind)
            model = api.build_model("MELD", {"dropout": 0.4, "num_L": 3, "num_K": 3, "use_residue": False})
            synthetic = {case: exercise(kind, model, make_fixture(case)) for case in CASES}
            evidence["production"][kind] = {
                "cases": synthetic, "original_parity": parity(kind, model, make_fixture("all_valid", (5, 5))),
                "canonical_features": {},
            }
            if not args.synthetic_only:
                for role, batch in _real_batches(args.runtime, args.manifest):
                    result = exercise(kind, model, batch)
                    result["dialogue_ids"] = list(batch["dialogue_ids"])
                    result["utterance_ids"] = [list(ids) for ids in batch["utterance_ids"]]
                    evidence["production"][kind]["canonical_features"][role] = result
    evidence["status"] = "PASS"
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=["m3net", "cmerc"], default=["m3net", "cmerc"])
    parser.add_argument("--legacy-only", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    evidence = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{evidence['status']} {args.output}")


if __name__ == "__main__":
    main()
