"""Predeclared Phase 2 scope, objective comparison and validation selection."""

SEED = 20261203
PARENT = "b42cfce642178e350372451e2154ebf1274429f4"
STATUS = "VALIDATION_PILOT_SINGLE_SEED_NOT_FINAL_CLAIM"
DATASETS = ("IEMOCAP", "MELD")
OBJECTIVES = {"IEMOCAP": ("weighted_nll",), "MELD": ("legacy", "ce", "focal")}
MODELS = ("m3net", "cmerc")


def configuration(dataset, model, objective):
    if dataset not in DATASETS or model not in MODELS or objective not in OBJECTIVES[dataset]:
        raise ValueError("Only the eight predeclared Phase 2 pilot jobs are allowed")
    iem = dataset == "IEMOCAP"
    return {"dataset": dataset, "model": model, "objective": objective, "seed": SEED,
            "arm": "D", "visual": 342, "audio": 1582 if iem else 300,
            "text": [4, 1024], "classes": 6 if iem else 7,
            "optimizer": "Adam", "lr": 1e-4, "weight_decay": 3e-5,
            "batch_size": 16, "max_utterances": 952, "precision": "float32", "num_threads": 1,
            "epochs": 80 if iem else 40, "dropout": .5 if iem else .4,
            "base_model": "GRU", "norm": "BN", "modalities": "avl", "num_L": 3,
            "num_K": 4 if iem else 3, "course_ratio": .15 if iem else .4,
            "rank_weight": .005 if iem else .002, "mscl_weight": .05 if iem else .15,
            "cscl_weight": .05 if iem else .15, "graph_hidden": 512,
            "focal_gamma": 2.5, "supervision": "canonical_known_labels_all_objectives",
            "ordering": "historical_published_source_order", "epoch_reseed": True,
            "validation_batch_order": "stable_published_order", "padding": "released_BN_and_unpacked_BiGRU",
            "selection": "validation_weighted_f1", "tie_break": "earliest_epoch",
            "baseline_initialization": "independent", "test_labels_read": False,
            "forward_behavior": "released_text_matched_availability", "status": STATUS}


def jobs():
    return [(dataset, objective, model) for dataset in DATASETS
            for objective in OBJECTIVES[dataset] for model in MODELS]


def choose_meld(rows):
    """Choose a shared loss by equal-weight mean of both Validation W-F1s only."""
    cells = {(r["objective"], r["model"]): r["weighted_f1"] for r in rows if r["dataset"] == "MELD"}
    if set(cells) != {(o, m) for o in OBJECTIVES["MELD"] for m in MODELS}:
        raise ValueError("MELD selection requires all six completed pilot results")
    means = {o: sum(cells[o, m] for m in MODELS)/2 for o in OBJECTIVES["MELD"]}
    priority = {"ce": 0, "focal": 1, "legacy": 2}
    winner = min(means, key=lambda o: (-means[o], priority[o]))
    return {"objective": winner, "criterion": "mean_Validation_WF1_across_M3Net_and_CMERC",
            "means": means, "auxiliary_metrics_used_for_selection": False,
            "status": STATUS}
