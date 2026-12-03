"""Read-only IEMOCAP Train/Validation diagnosis of the signed CMERC training runs."""

import argparse
from itertools import combinations
import json
from math import isclose
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from downstream_v2 import cmerc_adapter as cmerc, m3net_adapter as m3net
from downstream_v2.data import prepare_dialogues
from downstream_v2.evaluate import load_selected, selection
from downstream_v2.run import FEATURES, MANIFEST, PROTOCOL, batches, device, seed_everything
from extractor_reconstruction_v2.full_generation.store import read_json, sha256


DATASET = "IEMOCAP"
COMPONENTS = {"classification": 1, "rank": "rank", "modal_contrast": "modal", "context_contrast": "context"}


def five_view_evidence(batch, logits, views):
    active = batch["label_mask"] & batch["umask"]
    labels = batch["labels"]
    full_correct = logits.argmax(-1) == labels
    base = cmerc.true_class_log_probability(logits, labels, active)
    result = {}
    for name, (hinge, pseudo, eligible) in zip(cmerc.VIEW_NAMES, cmerc._differences(batch, logits, views)):
        view_correct = views[name].argmax(-1) == labels
        view_logp = cmerc.true_class_log_probability(views[name], labels, eligible)[eligible]
        delta = view_logp - base[eligible]
        count = int(eligible.sum())
        result[name] = {"eligible": count, "pseudo_1": int(pseudo[eligible].sum()),
                        "pseudo_0": count - int(pseudo[eligible].sum()),
                        "positive_hinge": int((hinge[eligible] > 0).sum()), "hinge_logp_sum": float(hinge.sum()),
                        "full_correct": int(full_correct[eligible].sum()),
                        "view_correct": int(view_correct[eligible].sum()),
                        "prediction_changes": int(((views[name].argmax(-1) != logits.argmax(-1)) & eligible).sum()),
                        "full_right_view_wrong": int((full_correct & ~view_correct & eligible).sum()),
                        "full_wrong_view_right": int((~full_correct & view_correct & eligible).sum()),
                        "mean_view_minus_full_logp": float(delta.mean()) if count else None,
                        "positive_probability_gap_sum": float((view_logp.exp() - base[eligible].exp()).clamp_min(0).sum())}
    return result


def weighted_gradients(model, losses):
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    params = [parameter for _, parameter in named]
    vectors = {}
    contributions = {}
    for name, coefficient in COMPONENTS.items():
        scale = coefficient if isinstance(coefficient, int) else model.v2_coefficients[coefficient]
        term = losses[name] * scale
        vector = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        vectors[name] = vector
        norm, head_norm, dot = term.new_zeros(3)
        for (key, _), grad, base in zip(named, vector, vectors["classification"]):
            if grad is not None:
                if not bool(torch.isfinite(grad).all()):
                    raise ValueError(f"Nonfinite {name} derivative at {key}")
                energy = grad.square().sum()
                norm += energy
                if key.startswith("smax_fc."):
                    head_norm += energy
                if base is not None:
                    dot += (grad * base).sum()
        l2 = float(norm.sqrt())
        if name == "classification":
            base_l2 = l2
        contributions[name] = {"coefficient": scale, "raw_loss": float(losses[name].detach()),
                               "weighted_loss": float(term.detach()), "gradient_l2": l2,
                               "classifier_gradient_l2": float(head_norm.sqrt()),
                               "gradient_l2_over_classification": l2 / base_l2,
                               "gradient_cosine_to_classification": float(dot) / (base_l2 * l2) if l2 else None}
    total = torch.autograd.grad(losses["loss"], params, allow_unused=True)
    sums = [0.0, 0.0]
    for i, grad in enumerate(total):
        parts = [vec[i] for vec in vectors.values() if vec[i] is not None]
        if grad is not None:
            sums[0] += float(grad.square().sum())
            sums[1] += float((grad - sum(parts)).square().sum())
        elif parts:
            raise ValueError("Component gradients found where the total has no graph")
    relative_error = (sums[1] / sums[0]) ** .5
    assert relative_error < 1e-4 and all(parameter.grad is None for parameter in params)
    return {"total": float(losses["loss"].detach()), "total_gradient_l2": sums[0] ** .5,
            "gradient_linear_sum_relative_error": relative_error, "components": contributions}


def denominator_view(name, altered, original, model):
    """Isolate padded-T vs observed-count denominators, with real/missing masks held fixed."""
    valid = original["modality_valid"][name] & original["umask"]
    divisor_ratio = valid.sum(1).view(1, -1, 1) / valid.shape[1]
    if name == "text":
        replacement = tuple(layer * divisor_ratio for layer in altered["text_layers"])
        return cmerc.forward_batch(model, dict(altered, text_layers=replacement,
                                               text=torch.stack(replacement, dim=-2)))
    return cmerc.forward_batch(model, {**altered, name: altered[name] * divisor_ratio})


def snapshot_batch(main, teacher, batch, role):
    # cuDNN's GRU evaluation kernel has no backward reserve. The native GRU
    # implements the same eval-mode function and permits these derivatives.
    with torch.backends.cudnn.flags(enabled=role == "train", deterministic=True):
        return _snapshot_batch(main, teacher, batch, role)


def _snapshot_batch(main, teacher, batch, role):
    main.train(role == "train")
    output = cmerc.forward_batch(main, batch)
    views = cmerc.paper_views(teacher, batch)
    values = cmerc.training_loss(main, batch, output, views=views)
    with torch.no_grad():
        lookup = iter(cmerc.VIEW_NAMES)

        def forward_with_padded_denominator(model, changed):
            name = next(lookup)
            if name in cmerc.MODALITIES:
                return denominator_view(name, changed, batch, model)
            return cmerc.forward_batch(model, changed)

        padded = cmerc.paper_views(teacher, batch, forward_fn=forward_with_padded_denominator)
        logits = output["logits"].detach()
        evidence = five_view_evidence(batch, logits, views)
        changed_evidence = five_view_evidence(batch, logits, padded)
        for name in cmerc.MODALITIES:
            valid = batch["umask"] & batch["label_mask"] & batch["modality_valid"][name]
            changed = (padded[name].argmax(-1) != views[name].argmax(-1)) & valid
            evidence[name]["padded_denominator_sensitivity"] = {
                "view_prediction_changes": int(changed.sum()),
                "hinge_logp_sum": changed_evidence[name]["hinge_logp_sum"],
                "pseudo_1": changed_evidence[name]["pseudo_1"]}
        repeated_context_max_error = max(float((views[name] - padded[name]).abs().max())
                                         for name in ("intra", "inter"))
        assert repeated_context_max_error < 2e-5, repeated_context_max_error
    measurements = weighted_gradients(main, values)
    return {"dialogues": batch["dialogue_ids"], "dialogue_lengths": batch["umask"].sum(1).tolist(),
            "padded_steps": batch["umask"].size(1), "known": int(batch["label_mask"].sum()),
            "main_mode": "train" if main.training else "eval", "cudnn_enabled": torch.backends.cudnn.enabled,
            "views": evidence, "context_repeat_max_abs_logit_error": repeated_context_max_error,
            "loss": measurements}


def load_history(directory, receipt):
    file = directory / "epochs.jsonl"
    if sha256(file) != receipt["epochs_sha256"]:
        raise ValueError("Training history checksum changed")
    return [json.loads(line) for line in file.read_text().splitlines()]


def select_training_order(order, seed, epoch, ratio):
    members = order[:max(1, int(len(order) * ratio))]
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(members).tolist()


@torch.no_grad()
def recalculate_difficulty(teacher, train, expected, config, location):
    errors = {"score": 0.0, "rank_modal": 0.0, "rank_context": 0.0}
    for batch, item in zip(batches(train, range(len(train)), {**config, "batch_size": 1}, location), expected):
        assert batch["dialogue_ids"] == [item["id"]] and int(batch["umask"].sum()) == item["utterances"]
        run = cmerc.difficulty_batch(teacher, batch, m3net.forward_batch(teacher, batch), m3net.forward_batch)
        for key, source in (("score", "difficulty"), ("rank_modal", "modality_rank"), ("rank_context", "context_rank")):
            errors[key] = max(errors[key], abs(float(run[key][0]) - item[source]))
    assert all(error < 2e-4 for error in errors.values()), errors
    return errors


def audit_seed(args, plan, seed, train, validation, location):
    seed_everything(seed)
    feature_sha = sha256(args.manifest)
    config = {**plan["base"], **plan["dataset"][DATASET]}
    seed_config = {**config, "seed": seed}
    c_path, c_receipt = selection(args.root, "cmerc", DATASET, seed, feature_sha)
    m_path, m_receipt = selection(args.root, "m3net", DATASET, seed, feature_sha)
    difficulty_file = args.root / "difficulty" / DATASET / f"{seed}.json"
    record = read_json(difficulty_file)
    expected = record["dialogues"]
    assert record["role"] == "train" and record["dataset"] == DATASET and record["seed"] == seed
    assert record["test_labels_read"] is False and record["feature_manifest_sha256"] == feature_sha
    assert sha256(difficulty_file) == c_receipt["difficulty"]["sha256"]
    assert sha256(m_path) == record["m3net_checkpoint_sha256"] == c_receipt["difficulty"]["teacher_sha256"]
    assert sha256(m_path.parent / "selection.json") == record["m3net_validation_selection_sha256"]
    assert [row["id"] for row in expected] == [item["dialogue_id"] for item in train]
    scores = np.array([row["difficulty"] for row in expected])
    assert np.isfinite(scores).all()
    order = sorted(range(len(scores)), key=scores.__getitem__)
    m_teacher = load_selected(m3net.build_model(DATASET, seed_config).to(location), m_path, m_receipt)
    errors = recalculate_difficulty(m_teacher, train, expected, config, location)
    del m_teacher
    epoch = c_receipt["selected_epoch"]
    main = load_selected(cmerc.build_model(DATASET, seed_config).to(location), c_path, c_receipt)
    teacher = load_selected(cmerc.build_model(DATASET, seed_config).to(location), c_path, c_receipt)
    teacher.requires_grad_(False)
    history = load_history(c_path.parent, c_receipt)
    loss_reconstruction_max_error = 0.0
    for row in history:
        i, ratio = row["epoch"], row["course_ratio"]
        assert ratio == min(1.0, round(config["course_ratio"] * i, 2))
        members = select_training_order(order, seed, i, ratio)
        assert len(members) == row["train_dialogues"]
        assert sum(len(train[j]["utterance_ids"]) for j in members) == row["train_utterances"]
        lhs = row["train"]["loss"]
        rhs = sum(row["train"][key] * (main.v2_coefficients[value] if isinstance(value, str) else value)
                  for key, value in COMPONENTS.items())
        assert isclose(lhs, rhs, rel_tol=2e-7, abs_tol=2e-6), (lhs, rhs)
        loss_reconstruction_max_error = max(loss_reconstruction_max_error, abs(lhs - rhs))
    selected_ratio = history[epoch - 1]["course_ratio"]
    train_order = select_training_order(order, seed, epoch, selected_ratio)
    train_batch = next(batches(train, train_order, config, location))
    val_batch = next(batches(validation, range(len(validation)), config, location))
    assert int(val_batch["umask"].shape[0]) == len(validation)
    val_snapshot = snapshot_batch(main, teacher, val_batch, "validation")
    train_snapshot = snapshot_batch(main, teacher, train_batch, "train")
    del main, teacher, val_batch, train_batch

    seed_everything(seed)
    initial_main = cmerc.build_model(DATASET, seed_config).to(location)
    initial_teacher = cmerc.build_model(DATASET, seed_config).to(location).eval().requires_grad_(False)
    initial_teacher.load_state_dict(initial_main.state_dict(), strict=True)
    first = history[0]
    first_order = select_training_order(order, seed, 1, first["course_ratio"])
    first_batch = next(batches(train, first_order, config, location))
    first_snapshot = snapshot_batch(initial_main, initial_teacher, first_batch, "train")
    assert first["train_batches"] == 1
    reconstructed = {"loss": first_snapshot["loss"]["total"], **{
        key: value["raw_loss"] for key, value in first_snapshot["loss"]["components"].items()}}
    first_snapshot["absolute_difference_to_logged_first_batch"] = {
        key: abs(value - first["train"][key]) for key, value in reconstructed.items()}
    first_snapshot["matches_logged_first_batch"] = all(
        isclose(value, first["train"][key], rel_tol=2e-4, abs_tol=2e-5) for key, value in reconstructed.items())
    return scores, [expected[i]["id"] for i in order[:16]], {
        "seed": seed, "difficulty_file_sha256": sha256(difficulty_file),
        "m3net_best_checkpoint_sha256": sha256(m_path), "cmerc_best_checkpoint_sha256": sha256(c_path),
        "cmerc_history_sha256": c_receipt["epochs_sha256"], "validation_best_epoch": epoch,
        "m3net_validation_best_wf1": m_receipt["selected_validation_weighted_f1"],
        "cmerc_validation_best_wf1": c_receipt["selected_validation_weighted_f1"],
        "difficulty_quantiles_0_25_50_75_100": np.quantile(scores, [0, .25, .5, .75, 1]).tolist(),
        "difficulty_component_totals": {name: sum(row[name] for row in expected)
                                        for name in ("modality_rank", "context_rank")},
        "difficulty_recompute_max_absolute_error": errors,
        "verified_epoch_count": len(history),
        "epoch_logged_loss_sum_max_absolute_error": loss_reconstruction_max_error,
        "curriculum_first_seven": [{key: row[key] for key in ("epoch", "course_ratio", "train_dialogues", "train_utterances")}
                                   for row in history[:7]],
        "training_logged_losses": {str(i): history[i-1]["train"] for i in sorted({1, 7, epoch, 80})},
        "validation_snapshot": val_snapshot,
        "training_snapshot": train_snapshot,
        "first_training_batch_replay": first_snapshot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    plan = read_json(PROTOCOL)
    assert sha256(args.manifest) == plan["feature_manifest_sha256"]
    location, hardware = device(args.host_gpu, args.gpu_uuid)
    train = prepare_dialogues(args.features, args.manifest, DATASET, "train")
    val = prepare_dialogues(args.features, args.manifest, DATASET, "validation")
    assert (len(train), len(val)) == (108, 12)
    results = {}
    for seed in plan["seeds"]:
        results[seed] = audit_seed(args, plan, seed, train, val, location)
        print(f"Completed IEMOCAP Train/Validation diagnostic: {seed}", flush=True)
    correlations = {}
    for i, j in combinations(results, 2):
        a, first, _ = results[i]
        b, second, _ = results[j]
        correlations[f"{i}/{j}"] = {"rank_spearman": float(spearmanr(a, b)[0]),
                                    "first_16_overlap": len(set(first) & set(second))}
    final = {"role_access": ["train", "validation"], "optimizer_steps": 0, "gpu": hardware,
             "feature_manifest_sha256": sha256(args.manifest), "diagnostic_source_sha256": sha256(Path(__file__)),
             "protocol_sha256": sha256(PROTOCOL), "seed_pair_difficulty": correlations,
             "runs": [entry for _, _, entry in results.values()]}
    document = json.dumps(final, ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(document + "\n")


if __name__ == "__main__":
    main()
