"""Assemble the MELD-only frozen-source manifest after the verified Validation comparison."""

import argparse
import csv
from pathlib import Path

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256, write_json


VALIDATION = "MELD_AUDIO_VALIDATION_COMPARISON.csv"
DECISION = "MELD_AUDIO_FINAL_RECONSTRUCTION_DECISION.md"
MANIFEST = "MELD_AUDIO_FINAL_MANIFEST.json"
START, END = "<!-- RESULTS_START -->", "<!-- RESULTS_END -->"


def evidence(path):
    path = path.absolute()
    return {"path": path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path),
            "sha256": sha256(path), "bytes": path.stat().st_size}


def validate_audio(stage, out, downstream):
    minimal = stage / "minimal"
    fitted = read_json(minimal / "encoder.json")
    first_export = read_json(minimal / "MINIMAL_AUDIO_RECEIPT.json")
    final_directory = minimal
    if first_export["export_source_sha256"] != sha256(out / "minimal_apply.py"):
        final_directory = minimal / "final_source_recheck"
    exported = read_json(final_directory / "MINIMAL_AUDIO_RECEIPT.json")
    waveform = read_json(final_directory / "WAV_EQUIVALENCE.json")
    full_raw_path = stage / "full_raw_wav_pipeline/FULL_RAW_PARITY.json"
    full_raw = read_json(full_raw_path)
    replay = read_json(out / "evidence/replay_receipt.json")
    coordinate = read_json(out / "evidence/COORDINATE_RECHECK.json")
    if (fitted["canonical_sha256"] != CANONICAL_SHA or exported["canonical_sha256"] != CANONICAL_SHA
            or fitted["steps"] != 33 or fitted["test_accessed"] or exported["test_accessed"] or waveform["test_accessed"]
            or full_raw["test_accessed"]
            or replay["test_audio_or_labels_accessed"] or replay["test_rows_indexed"]
            or replay["atol_and_rtol"] != 1e-5 or coordinate["test_media_or_label_values_used"]
            or coordinate["old_hdf5_invoked"] or coordinate["l2_direct"]["columns_allclose"] != 0):
        raise ValueError("Frozen model or historical coordinate validation does not conform to this release")
    artifact = evidence(minimal / "encoder.npz")
    if artifact["sha256"] != fitted["checkpoint_sha256"] or artifact["sha256"] != exported["fit_sha256"]:
        raise ValueError("The produced encoder is not the selected model")
    if (sha256(out / "minimal.py") != fitted["fit_code_sha256"] or sha256(out / "minimal_apply.py") != exported["export_source_sha256"]
            or waveform["export_source_sha256"] != exported["export_source_sha256"]):
        raise ValueError("Model/inference source changed after the frozen extraction")
    for role, expected in (("train", 9989), ("validation", 1109)):
        row = exported["roles"][role]
        raw = waveform["checks"][role]
        fresh = full_raw["roles"][role]
        historical = replay["results"][role]
        if historical["shape"] != [expected, 300] or any(
                historical[method]["rows_allclose_1e-5"] != expected
                or historical[method]["max_abs"] > replay["atol_and_rtol"]
                for method in ("keras_vs_release_300", "numpy_vs_release_300")):
            raise ValueError(f"{role}: historical cache replay did not pass the coordinate acceptance threshold")
        if (row["shape"] != [expected, 300] or row["sha256"] != first_export["roles"][role]["sha256"]
                or row["sha256"] != sha256(minimal / f"{role}.npz") or row["sha256"] != sha256(final_directory / f"{role}.npz")
                or row["sha256"] != downstream["minimum_audio_inputs"][role]["sha256"]
                or row["valid"] != expected - 1 or not row["repeated_inference_bitwise_equal"]
                or not raw["selected_comparable_bitwise_equal"] or not raw["contextual_300d_bitwise_equal"]
                or raw["frozen_fit_sha256"] != artifact["sha256"] or not fresh["all_fields_bitwise_equal"]
                or fresh["code_sha256"] != exported["export_source_sha256"] or fresh["rows"] != expected
                or fresh["from_raw_sha256"] != sha256(full_raw_path.parent / f"{role}.npz")
                or fresh["locked_selector_plus_gru_sha256"] != row["sha256"]):
            raise ValueError(f"{role}: the frozen raw WAV chain failed verification")
    return {"official_compatible": {"raw_wav_status": "blocked_historical_selector_unrecovered",
                                    "cache_to_300_status": "verified_train_validation",
                                    "historical_asset_sha256": replay["historical_shas"],
                                    "replay": evidence(out / "evidence/replay_receipt.json"),
                                    "coordinate_check": evidence(out / "evidence/COORDINATE_RECHECK.json"),
                                    "upstream_inventory": evidence(out / "evidence/upstream_selector_inventory.json")},
            "minimal_l2": {"status": "frozen_verified_raw_wav", "production_dimensions": [6373, 1611, 300],
                           "gru_steps": 33, "gru_directions": [150, 150], "encoder": artifact,
                           "fit_receipt": evidence(minimal / "encoder.json"),
                           "downstream_input_export": evidence(minimal / "MINIMAL_AUDIO_RECEIPT.json"),
                           "publication_export": evidence(final_directory / "MINIMAL_AUDIO_RECEIPT.json"),
                           "wav_equivalence": evidence(final_directory / "WAV_EQUIVALENCE.json"),
                           "full_raw_train_validation_replay": evidence(full_raw_path),
                           "shards_and_repeat": exported["roles"], "native_audio_head_validation": exported["validation_audio_head"],
                           "selector_sha256": fitted["selector_sha256"], "selector_receipt_sha256": fitted["selector_receipt_sha256"],
                           "frontend_field_sha256": fitted["fields_sha256"], "raw_train_and_validation_sha256": fitted["raw_cache_sha256"],
                           "frozen_inference_environment": {"tensorflow": exported["tensorflow_cpu"],
                                                           "CUDA_VISIBLE_DEVICES": "-1", "TF_ENABLE_ONEDNN_OPTS": "0",
                                                           "TF_NUM_INTRAOP_THREADS": "2", "TF_NUM_INTEROP_THREADS": "1"},
                           "frozen_frontend": evidence(REPO / "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json")}}


def render(rows, head):
    definitions = {"official_audio_cache": "官方 300 维缓存", "minimal_l2_raw_audio": "最小 L2→新 BiGRU"}
    lines = ["以下为 Validation W-F1。音频单模态使用相同的固定 Ridge 对照。下游两组共享五个 Seed，`±` 表示样本标准差。",
             "", "| 音频来源 | 音频单模态 | M³Net | CMERC |", "| --- | ---: | ---: | ---: |"]
    for choice, label in definitions.items():
        audio, = [r for r in rows if r["path"] == choice and r["model"] == "audio_only_ridge"]
        downstream = {r["model"]: r for r in rows if r["path"] == choice and r["cohort"] == "all_known" and r["aggregate"] == "mean"}
        values = [f"{float(downstream[m]['weighted_f1']):.2f}% ± {float(downstream[m]['weighted_f1_sd']):.2f}"
                  for m in ("m3net", "cmerc")]
        lines.append(f"| {label} | {float(audio['weighted_f1']):.2f}% | " + " | ".join(values) + " |")
    lines.append("| 历史选择器从 WAV 恢复 | 未恢复 | 未恢复 | 未恢复 |")
    lines.extend(["", f"最小重建的 BiGRU 自带分类头在 {head['scored']:,} 条有效 Validation 话语上得到 "
                  f"**{100 * head['weighted_f1']:.2f}%** W-F1。该分数与表中的统一 Ridge 对照分别记录。", "",
                  "所有下游模型在 Train 训练、按 Validation W-F1 选模并独立重放。CMERC 每个 Seed 均通过对应新 M³Net 重新计算 Train Difficulty。本轮没有运行 Test。 [完整逐 Seed 与配对结果](MELD_AUDIO_VALIDATION_COMPARISON.csv)"])
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    stage, out = args.stage.resolve(), args.out.resolve()
    result = out / VALIDATION
    proof = read_json(stage / "VALIDATION_COMPARISON_RECEIPT.json")
    if (proof["canonical_sha256"] != CANONICAL_SHA or len(proof["models"]) != 20
            or proof["test_data_used"] or not proof["both_share_text_visual_speaker_label_and_availability"]
            or proof["comparison_sha256"] != sha256(result)):
        raise ValueError("Expected all 20 verified Validation-only models with fixed non-audio inputs")
    with result.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 57 or sum(r["aggregate"] == "per_seed" and r["cohort"] == "all_known" for r in rows) != 20:
        raise ValueError("Validation comparison CSV is incomplete")
    manifest = validate_audio(stage, out, proof)
    report = out / DECISION
    text = report.read_text(encoding="utf-8")
    before, start, rest = text.partition(START)
    if not start or rest.count(END) != 1:
        raise ValueError("Cannot identify the Validation results region")
    report.write_text(f"{before}{START}\n{render(rows, manifest['minimal_l2']['native_audio_head_validation'])}\n{END}{rest.split(END, 1)[1]}",
                      encoding="utf-8")
    manifest.update({"schema": "lyx_meld_official_method_recovery_v1", "dataset": "MELD", "base_revision": "82cc74a",
                     "status": "READY_FOR_SHARED_CLEAN_CORRUPTED_AUDIO", "roles_used": ["train", "validation"],
                     "test_inference_or_evaluation_performed": False, "canonical_sha256": CANONICAL_SHA,
                     "runtime_directory": str(stage), "validation_csv": evidence(result),
                     "comparison": proof, "comparison_receipt": evidence(stage / "VALIDATION_COMPARISON_RECEIPT.json"),
                     "published_sha256": {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
                                          if p.is_file() and p.name != MANIFEST and p.suffix in {".md", ".py", ".csv", ".json"}}})
    write_json(out / MANIFEST, manifest)
    print("Verified 20 fresh Train/Validation models, the historical cache replay and the frozen WAV chain", flush=True)


if __name__ == "__main__":
    main()
