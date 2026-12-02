"""Select and materialize the next stage from complete Validation receipts."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SETTINGS = ("width", "resolution", "fps", "frames", "lr", "class_weight",
            "readout_dropout", "epochs", "min_epochs", "patience", "batch_size", "weight_decay", "amp", "seed")


def read(path):
    return json.loads(path.read_bytes())


def rank(receipt):
    scores = receipt["best"]["validation"]
    return scores["macro_f1"], scores["weighted_f1"]


def settings(config):
    return tuple(config.get(key, 0.0) for key in SETTINGS)


def completed(root, configs):
    receipts = {}
    for name in configs:
        run = root / "runs" / name
        exit_code = root / "logs" / (name + ".exit")
        recovery = root / "logs" / (name + "_finalize.exit")
        frozen = run / "training_receipt.json"
        if not (exit_code.is_file() and frozen.is_file()):
            raise ValueError(f"Missing successful terminal receipt for {name}")
        status = exit_code.read_text().strip()
        if status != "0" and not (status == "1" and recovery.is_file() and recovery.read_text().strip() == "0"):
            raise ValueError(f"Unrecovered terminal failure in {name}")
        config_path = root / "configs" / (name + ".json")
        digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
        receipt = read(frozen)
        if receipt["effective"]["experiment_config_sha256"] != digest or receipt["effective"]["test_used"]:
            raise ValueError(f"Effective configuration differs for {name}")
        receipts[name] = receipt
    return receipts


def plan_geometry(protocol, receipts, write):
    optimization_runs = [name for name, run in receipts.items() if run["effective"]["width"] == 100]
    winner = max(optimization_runs, key=lambda name: rank(receipts[name]))
    common = {key: value for key, value in zip(SETTINGS, settings(receipts[winner]["effective"]))}
    known = {settings(run["effective"]): name for name, run in receipts.items()}
    assigned = {}
    for factor, change in protocol["geometry_one_factor_from_optimization_winner"].items():
        config = common | change | {"name": factor, "stage": "geometry_screen", "parent": winner}
        assigned[factor] = known.get(settings(config), factor)
        if assigned[factor] == factor:
            write(factor, config)
    return {"optimization_winner": winner, "geometry_runs": assigned}


def plan_confirmation(protocol, geometry, receipts, write):
    anchor = geometry["optimization_winner"]
    names = [anchor] + [name for factor, name in geometry["geometry_runs"].items() if factor != "readout_512"]
    best = max(names, key=lambda name: rank(receipts[name]))
    common = {key: value for key, value in zip(SETTINGS, settings(receipts[best]["effective"]))}
    known = {settings(run["effective"]): name for name, run in receipts.items()}
    assigned = {}
    for width in protocol["confirmation"]["readouts"]:
        assigned[str(width)] = []
        for seed in protocol["confirmation"]["fixed_seeds"]:
            label = f"confirm_{width}_{seed}"
            config = common | {"name": label, "stage": "paired_confirmation", "parent": best, "width": width, "seed": seed}
            previous = known.get(settings(config))
            assigned[str(width)].append(previous or label)
            if previous is None:
                write(label, config)
    return {**geometry, "geometry_winner": best, "confirmation_runs": assigned}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "confirmation"))
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime
    protocol = read(HERE / "protocol.json")
    screening = list(protocol["screening"])
    prospective = []

    def write(name, config):
        path = root / "configs" / (name + ".json")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
        prospective.append([name, f'{config["resolution"]}x{config["fps"]}'])

    if args.stage == "geometry":
        decision = plan_geometry(protocol, completed(root, screening), write)
    else:
        prior = read(root / "geometry_decision.json")
        names = list(dict.fromkeys(screening + list(prior["geometry_runs"].values())))
        decision = plan_confirmation(protocol, prior, completed(root, names), write)
    with (root / (args.stage + "_decision.json")).open("x", encoding="utf-8") as handle:
        json.dump({**decision, "new_runs": prospective}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({**decision, "new_runs": prospective}, indent=2))


if __name__ == "__main__":
    main()
