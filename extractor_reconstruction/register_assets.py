"""Validate extractor assets and register the clean-smoke configuration."""

import argparse
import csv
import json
from pathlib import Path

from collect_features import verify_receipt
from feature_store import DATASETS, MODALITIES, load_shard, read_rows, sha256_file


CODE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def write_json(path, document):
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def register(root, csv_path, promote=False):
    assets = {}

    def record(key, path, *, kind="implementation", source=None, expected=None, stage="shared"):
        path = path.resolve(strict=True)
        actual = sha256_file(path)
        if expected and actual != expected:
            raise ValueError(f"SHA-256 mismatch for {key}: {path}")
        assets[key] = {
            "path": str(path), "kind": kind, "source": source, "sha256": actual,
            "bytes": path.stat().st_size, "stage": stage,
        }
        return key

    for name in ("prepare_inputs.py", "feature_store.py", "collect_features.py",
                 "register_assets.py", "run_full_generation.sh", "FEATURE_INTERFACE_SPEC.json"):
        record(f"shared/{name}", CODE / name)
    canonical_path = CODE.parent / "canonical_split/canonical_split_manifest.json"
    verification = load(root / "input_verification.json")
    canonical = record("shared/canonical", canonical_path, expected=verification["canonical_manifest_sha256"],
                       kind="canonical_manifest")

    text_root = root / "assets/text"
    text_manifest = text_root / "asset_manifest.json"
    text_common = [
        record("text/asset_manifest", text_manifest, kind="asset_manifest"),
        record("text/runtime", text_root / "runtime_manifest.json", kind="runtime_configuration"),
    ]
    for entry in load(text_manifest)["files"]:
        name = entry["path"]
        key = record(f"text/{name}", text_root / name, kind="published_asset",
                     source=entry["url"], expected=entry["sha256"])
        if name != "roberta.large.tar.gz":
            text_common.append(key)
    for name in ("run.py", "bootstrap_assets.py", "bootstrap_env.sh", "bundle.py", "remote_training.sh",
                 "finalize.py", "sync_frozen.sh", "run_full_remote.py", "export_full.py"):
        text_common.append(record(f"text/code/{name}", CODE / "text" / name))

    audio_root = root / "assets/audio"
    engine_manifest = audio_root / "open_smile_assets.json"
    engine = load(engine_manifest)
    audio_common = [
        record("audio/asset_manifest", engine_manifest, kind="asset_manifest"),
        record("audio/code/pipeline.py", CODE / "audio/pipeline.py"),
        record("audio/code/finalize_local.sh", CODE / "audio/finalize_local.sh"),
        record("audio/code/run_full.sh", CODE / "audio/run_full.sh"),
    ]
    for filename, digest in engine["files"].items():
        source_path = Path(filename)
        in_audio_tree = source_path.is_relative_to(audio_root)
        name = source_path.relative_to(audio_root).as_posix() if in_audio_tree else source_path.name
        source = engine["release_url"] if in_audio_tree else "https://pypi.org/project/imageio-ffmpeg/0.6.0/"
        key = record(f"audio/{name}", source_path, kind="published_asset", source=source, expected=digest)
        if source_path.suffix.lower() != ".zip":
            audio_common.append(key)
    weights_path = audio_root / "smoke/meld_small_gru.npz"
    fit_path = weights_path.with_suffix(".json")
    audio_trial = [
        record("audio/meld_smoke_weights", weights_path, kind="reconstructed_selector_and_weights",
               expected=load(fit_path)["weight_sha256"], stage="smoke"),
        record("audio/meld_smoke_fit", fit_path, kind="train_validation_receipt", stage="smoke"),
    ]

    visual_root = root / "assets/visual"
    visual_config = visual_root / "visual_extractor_config.json"
    visual_common = [
        record("visual/configuration", visual_config, kind="frozen_configuration"),
        record("visual/runtime", visual_root / "environment.lock.txt", kind="runtime_configuration"),
    ]
    for name, entry in load(visual_config)["assets"].items():
        visual_common.append(record(f"visual/{name}", visual_root / name,
                                    kind="published_asset" if entry["url"] else "deterministic_derived_asset",
                                    source=entry["url"], expected=entry["sha256"]))
    visual_ffmpeg = next(key for key in audio_common if "ffmpeg-linux" in key)
    if assets[visual_ffmpeg]["sha256"] != load(visual_config)["ffmpeg"]["sha256"]:
        raise ValueError("Visual FFmpeg pin does not match the verified executable")
    visual_common.append(visual_ffmpeg)
    for name in ("extract_visual.py", "prepare_assets.py", "requirements.txt", "run_formal.py", "verify_smoke.py"):
        visual_common.append(record(f"visual/code/{name}", CODE / "visual" / name))

    settings = {}
    for dataset in DATASETS:
        settings[f"{dataset}/text"] = {
            "smoke_variant": "meta-initializer-four-bos",
            "full_variant": "cosmic-fairseq-canonical-task-tuned-four-bos",
            "smoke_asset_keys": text_common, "full_asset_keys": [], "state": "fitting",
            "smoke_receipt_pins": {"checkpoint_sha256": assets["text/roberta.large/model.pt"]["sha256"],
                                   "asset_manifest_sha256": assets["text/asset_manifest"]["sha256"],
                                   "repeated_array_equal": True},
        }
        settings[f"{dataset}/visual"] = {
            "smoke_variant": "lyx-ferplus-onnx-prelogit-jl342-v1",
            "full_variant": "lyx-ferplus-onnx-prelogit-jl342-v1",
            "smoke_asset_keys": visual_common, "full_asset_keys": visual_common, "state": "frozen",
            "smoke_receipt_pins": {"asset_config_sha256": assets["visual/configuration"]["sha256"]},
        }
    settings["IEMOCAP/audio"] = {
        "smoke_variant": "opensmile-is10-standard",
        "full_variant": "opensmile-is10-standard",
        "smoke_asset_keys": audio_common, "full_asset_keys": audio_common, "state": "frozen",
        "smoke_receipt_pins": {"weights_sha256": None, "profile": "is10"},
    }
    settings["MELD/audio"] = {
        "smoke_variant": "compare-l2svm-new-bigru-small-smoke",
        "full_variant": "compare-l2svm-new-bigru-canonical-train",
        "smoke_asset_keys": audio_common + audio_trial, "full_asset_keys": [], "state": "fitting",
        "smoke_receipt_pins": {"weights_sha256": assets["audio/meld_smoke_weights"]["sha256"],
                               "profile": "compare"},
    }
    final_smoke = {}
    if promote:
        for dataset in DATASETS:
            bundle = text_root / "frozen" / dataset
            provenance = bundle / "checkpoint_receipt.json"
            receipt = load(provenance)
            if (receipt["dataset"] != dataset or receipt["smoke"] or receipt["contains_optimizer_state"]
                    or receipt["selection"] != "canonical_validation_accuracy"
                    or receipt["canonical_sha256"] != assets[canonical]["sha256"]):
                raise ValueError(f"{dataset}: task checkpoint is not from formal validation selection")
            bundle_assets = {
                filename: record(f"text/final/{dataset}/{filename}", bundle / filename,
                                 kind="frozen_task_asset", expected=digest, stage="formal")
                for filename, digest in receipt["bundled_file_sha256"].items()
            }
            bundle_assets["checkpoint_receipt.json"] = record(
                f"text/final/{dataset}/checkpoint_receipt.json", provenance,
                kind="train_validation_receipt", stage="formal")
            training = load(bundle / "train_config.json")
            prepared = text_root / "prepared_root" / dataset / "formal/input.json"
            prepared_receipt = load(prepared)
            text_input = verification["manifests"]["text_train_validation_input_manifest.jsonl"]["sha256"]
            if (prepared_receipt["source_manifest_sha256"] != text_input
                    or set(prepared_receipt["counts"]) != {"train", "validation"}):
                raise ValueError(f"{dataset}: unexpected prepared text fitting inputs")
            bundle_assets["prepared_input_receipt"] = record(
                f"text/final/{dataset}/prepared_input_receipt", prepared, kind="train_validation_receipt",
                expected=training["prepared_metadata_sha256"], stage="formal")
            freeze_pins = {"model_sha256": assets[bundle_assets["model.pt"]]["sha256"],
                           "checkpoint_receipt_sha256": assets[bundle_assets["checkpoint_receipt.json"]]["sha256"],
                           "initial_asset_manifest_sha256": assets[bundle_assets["asset_manifest.json"]]["sha256"]}
            text_settings = settings[f"{dataset}/text"]
            text_settings.update(state="frozen", full_asset_keys=text_common + list(bundle_assets.values()),
                                 text_freeze=freeze_pins,
                                 full_receipt_pins={"checkpoint_sha256": freeze_pins["model_sha256"],
                                                    "asset_manifest_sha256": freeze_pins["initial_asset_manifest_sha256"]})
            final_smoke[f"{dataset}/text"] = text_root / "final_smoke" / dataset / "text"
            final_smoke[f"{dataset}/audio"] = audio_root / "final_smoke" / dataset / "audio"
            final_smoke[f"{dataset}/visual"] = root / dataset / "visual"

        audio_lock_path = audio_root / "audio_frozen.json"
        audio_lock = load(audio_lock_path)
        if (audio_lock["canonical_sha256"] != assets[canonical]["sha256"]
                or audio_lock["engine_receipt_sha256"] != assets["audio/asset_manifest"]["sha256"]
                or audio_lock["pipeline_sha256"] != assets["audio/code/pipeline.py"]["sha256"]):
            raise ValueError("MELD and IEMOCAP audio lock does not match the code, engine, or canonical split")
        audio_lock_key = record("audio/audio_frozen.json", audio_lock_path,
                                kind="frozen_configuration", stage="formal")
        final_weights = audio_root / "meld_fit/meld_bigru_frozen.npz"
        receipt = load(final_weights.with_suffix(".json"))
        if (receipt["smoke"] or receipt["used_official_hdf5_weights"]
                or receipt["standard_scaler_fit_role"] != "train" or receipt["svm_fit_role"] != "train"
                or receipt["n_train_fit"] != 9988 or receipt["n_validation_selection"] != 1108
                or receipt["canonical_sha256"] != assets[canonical]["sha256"]):
            raise ValueError("Final MELD audio fit receipt is inconsistent with canonical raw media")
        audio_formal = [
            record("audio/meld_final_weights", final_weights, kind="reconstructed_selector_and_weights",
                   expected=audio_lock["datasets"]["MELD"]["weights_sha256"], stage="formal"),
            record("audio/meld_final_fit", final_weights.with_suffix(".json"), kind="train_validation_receipt",
                   expected=audio_lock["datasets"]["MELD"]["fit_receipt_sha256"], stage="formal"),
        ]
        for split in ("train", "validation"):
            cache = audio_root / "meld_fit" / f"{split}_6373_aligned.npz"
            audio_formal.append(record(f"audio/meld_{split}_fit_cache", cache, kind="train_validation_input",
                                       expected=receipt[f"{split}_cache_sha256"], stage="formal"))
        for dataset in DATASETS:
            lane = settings[f"{dataset}/audio"]
            recipe = audio_lock["datasets"][dataset]
            lane.update(state="frozen", full_asset_keys=audio_common + [audio_lock_key],
                        full_receipt_pins={"feature_fields_sha256": recipe["fields_sha256"],
                                           "weights_sha256": recipe.get("weights_sha256"),
                                           "audio_freeze_sha256": assets[audio_lock_key]["sha256"]})
            if dataset == "MELD":
                lane["full_asset_keys"] += audio_formal
            settings[f"{dataset}/visual"]["full_receipt_pins"] = {
                "asset_config_sha256": assets["visual/configuration"]["sha256"],
            }

    raw_input = root / "raw_input_manifest.jsonl"
    raw_hash = verification["manifests"][raw_input.name]["sha256"]
    smoke_input = root / "clean_smoke_input_manifest.jsonl"
    smoke_hash = verification["manifests"][smoke_input.name]["sha256"]
    if sha256_file(raw_input) != raw_hash or sha256_file(smoke_input) != smoke_hash:
        raise ValueError("Input manifests differ from the canonical raw verification receipt")

    verified_final_smoke = {}
    if promote:
        visual_checks = load(visual_root / "final_smoke_evidence.json")
        for dataset in DATASETS:
            for split in ("train", "validation"):
                rows = read_rows(smoke_input, dataset, split)
                for modality in MODALITIES:
                    name = f"{dataset}/{modality}"
                    path = final_smoke[name] / f"smoke_{split}.npz"
                    flags = dict(settings[name]["full_receipt_pins"])
                    if modality in ("text", "audio"):
                        flags["repeated_array_equal"] = True
                    proof = verify_receipt(path, modality, sha256_file(path), smoke_hash, flags)
                    arrays = load_shard(path, dataset, modality, rows)
                    if not arrays["valid"].any():
                        raise ValueError(f"{path}: no usable features")
                    if modality == "visual":
                        current = visual_checks["runs"][f"{dataset}_{split}"]
                        if (not current["rerun_bitwise_equal"]
                                or current["initial"]["feature_sha256"] != sha256_file(path)
                                or current["rerun"]["asset_config_sha256"] != flags["asset_config_sha256"]):
                            raise ValueError(f"{path}: missing repeated production visual smoke verification")
                    verified_final_smoke[f"{name}/{split}"] = {
                        "path": str(path), "sha256": sha256_file(path), "receipt": proof,
                        "shape": list(arrays["features"].shape), "valid_count": int(arrays["valid"].sum()),
                    }

    asset_path = root / "asset_hash_manifest.json"
    write_json(asset_path, {"schema_id": "lyx-extractor-assets-v1", "assets": assets})
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["asset_id", "kind", "stage", "source", "sha256", "bytes", "local_path"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for name, entry in assets.items():
                path = Path(entry["path"])
                display = path.relative_to(CODE.parent) if path.is_relative_to(CODE.parent) else path
                writer.writerow({"asset_id": name, "kind": entry["kind"], "stage": entry["stage"],
                                 "source": entry["source"] or "", "sha256": entry["sha256"],
                                 "bytes": entry["bytes"], "local_path": display})

    config = {
        "schema_id": "lyx-reconstructed-extractor-config-v1",
        "canonical_manifest_sha256": assets[canonical]["sha256"],
        "raw_input_manifest_sha256": raw_hash,
        "clean_smoke_input_manifest_sha256": smoke_hash,
        "asset_hash_manifest_sha256": sha256_file(asset_path),
        "full_generation_approved": promote,
        "extractors": settings,
        "verified_final_smoke": verified_final_smoke,
    }
    write_json(root / "extractor_config.json", config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--promote", action="store_true", help="require final task weights and clean-smoke receipts")
    args = parser.parse_args()
    if (args.root / "extractor_config.json").exists():
        if load(args.root / "extractor_config.json").get("full_generation_approved"):
            parser.error("The approved extractor configuration cannot be replaced")
    register(args.root.resolve(), args.csv, args.promote)


if __name__ == "__main__":
    main()
