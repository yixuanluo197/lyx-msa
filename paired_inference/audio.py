"""Apply frozen audio frontends to a complete dialogue and keyed input overrides."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess

import numpy as np

from audio_visual_reconstruction import iemocap_audio as is10
from extractor_reconstruction_v2.full_generation.store import open_job, read_json, sha256, write_json
from meld_audio_official_recovery import minimal, minimal_apply
from meld_minmax_final import audio as locked_audio
from meld_scaler_ablation import candidate


REPO = is10.REPO
RUNTIME = locked_audio.SOURCE_RUNTIME
IEMOCAP_RELEASE = REPO / "audio_visual_reconstruction/UNIFIED_RAW_EXTRACTOR_FINAL_MANIFEST.json"
MINMAX_RELEASE_SHA = "d38b868d3ac9d16fc3c52089da3bfe3f187d49e3"
IEMOCAP_RELEASE_SHA = "82cc74aa8f7533fbb91e77319f9c1e9064a7e9af"
PILOT = {"IEMOCAP": ("Ses02F_impro02", 11), "MELD": (1134, 4)}
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")


def check_release(path, revision):
    source = subprocess.check_output(["git", "show", f"{revision}:{path.relative_to(REPO)}"], cwd=REPO)
    if source != path.read_bytes():
        raise ValueError("An enrolled frozen release manifest changed")
    return read_json(path)


def require_dialogue(dataset, rows):
    if (dataset not in PILOT or not rows or any(row["dataset"] != dataset for row in rows)
            or len({(row["split"], row["dialogue_id"]) for row in rows}) != 1):
        raise ValueError("Supply the signed rows of a single dialogue")
    role, dialogue = rows[0]["split"], rows[0]["dialogue_id"]
    expected = [row for row in open_job(RUNTIME, dataset, "audio", role) if row["dialogue_id"] == dialogue]
    if rows != expected:
        raise ValueError("Expected one complete Canonical dialogue in original order")


def image_or_audio_overrides(rows, overrides, prefix):
    if any(type(index) is not int or not 0 <= index < len(rows) for index in overrides):
        raise ValueError("Raw override must use a dialogue row index")
    result = list(rows)
    for index, (path, digest) in overrides.items():
        path = Path(path)
        if (not rows[index][f"{prefix}_sha256"] or not rows[index][f"{prefix}_path"]
                or not path.is_file() or sha256(path) != digest):
            raise ValueError("Raw override requires present signed source and replacement bytes")
        result[index] = {**rows[index], f"{prefix}_path": str(path), f"{prefix}_sha256": digest}
    return result


class FrozenAudio:
    """Keep verified time-independent descriptors separate from contextual embeddings."""

    def __init__(self, dataset, rows):
        require_dialogue(dataset, rows)
        self.dataset, self.rows = dataset, rows
        self.models = None
        if dataset == "IEMOCAP":
            lane = check_release(IEMOCAP_RELEASE, IEMOCAP_RELEASE_SHA)["lanes"]["IEMOCAP/audio"]
            for name in ("source", "weights", "validation_receipt"):
                revision = lane[name]
                locked_audio.locked_asset(revision)
            fit = read_json(REPO / lane["validation_receipt"]["path"])
            if fit["fit_role"] != "train" or fit["normalizer_sha256"] != lane["weights"]["sha256"]:
                raise ValueError("Signed IS10 normalization is not the registered Train fit")
            self.release, self.ffmpeg, _ = is10.frozen_tools()
            self.profile, self.fields = "is10", is10.STANDARD_FIELDS_SHA
            self.parameters = is10.read_parameters(REPO / lane["weights"]["path"], lane["weights"]["sha256"])
            self.provenance = dict(normalizer_sha256=lane["weights"]["sha256"], normalization_fit_role="train",
                                   profile="is10", fields_sha256=self.fields)
        else:
            register = check_release(locked_audio.AUDIO_MANIFEST, MINMAX_RELEASE_SHA)
            scaler = locked_audio.locked_asset(register["scaler"], locked_audio.SCALER_SHA)
            encoder = locked_audio.locked_asset(register["bi_gru_weights"], locked_audio.B_ENCODER_SHA)
            for name in ("candidate_source", "unchanged_baseline_architecture", "unchanged_baseline_raw_frontend"):
                locked_audio.locked_asset(register[name])
            for name in ("scaler.json", "encoder.json"):
                locked_audio.locked_asset(register["artifacts"][name])
            if any(os.environ.get(k) != v for k, v in locked_audio.ENVIRONMENT.items()):
                raise ValueError("Start MELD audio in the signed CPU-only TensorFlow environment")
            self.release, self.ffmpeg, _ = minimal_apply.frontend()
            self.profile, self.fields = "compare", minimal.FIELDS_SHA
            self.parameters = candidate.load_scaler(scaler, minimal.SELECTOR)
            self.models, _ = candidate.load_models(encoder, locked_audio.B_ENCODER_SHA, scaler, minimal_apply.tensorflow())
            self.provenance = dict(selector_sha256=minimal.SELECTOR_SHA, scaler_sha256=locked_audio.SCALER_SHA,
                                   encoder_sha256=locked_audio.B_ENCODER_SHA, normalization_fit_role="train",
                                   fixed_context_steps=33, profile="IS13 ComParE", fields_sha256=self.fields)

    def descriptors(self, rows):
        return minimal_apply.collect(rows, self.release, self.ffmpeg, self.profile, self.fields, min(4, len(rows)))

    def features(self, raw, rows):
        values, valid, reasons = raw
        if self.dataset == "IEMOCAP":
            return is10.transform(values, valid, self.parameters, "zscore"), valid, reasons
        return candidate.checked_infer(values, valid, reasons, rows, self.parameters, self.models)[:3]

    def extract_pair(self, overrides):
        if not overrides:
            raise ValueError("Supply at least one keyed change to generate a raw-audio pair")
        alternate = image_or_audio_overrides(self.rows, overrides, "audio")
        clean_raw = self.descriptors(self.rows)
        targeted = sorted(overrides)
        alternate_raw = [x.copy() if x.dtype.kind != "U" else x.astype("U128") for x in clean_raw]
        for key, new_values in zip(alternate_raw, self.descriptors([alternate[i] for i in targeted]), strict=True):
            key[targeted] = new_values
        unchanged = [i for i in range(len(self.rows)) if i not in overrides]
        if not all(np.array_equal(a[unchanged], b[unchanged]) for a, b in zip(clean_raw, alternate_raw, strict=True)):
            raise RuntimeError("Untouched raw descriptors changed")
        clean = self.features(clean_raw, self.rows)
        corrupt = self.features(alternate_raw, alternate)
        evidence = {
            **self.provenance, "raw_indices_reextracted_for_corrupted": targeted,
            "raw_untouched_reused": len(unchanged), "context_rows_encoded": len(self.rows),
            "non_target_rows_with_changed_output": int(np.any(clean[0][unchanged] != corrupt[0][unchanged], axis=-1).sum()),
            "raw_target_max_abs_change": float(np.abs(clean_raw[0][targeted] - alternate_raw[0][targeted]).max()),
        }
        return clean, corrupt, evidence


def audio_features(dataset, rows, overrides=None):
    lane = FrozenAudio(dataset, rows)
    if overrides:
        return lane.extract_pair(overrides)[1]
    return lane.features(lane.descriptors(rows), rows)


def save_pair(path, rows, clean, alternate):
    arrays = dict(zip(("clean", "valid", "missing_reason"), clean, strict=True))
    arrays.update(zip(("corrupted", "corrupted_valid", "corrupted_missing_reason"), alternate, strict=True))
    arrays.update({key: np.asarray([row[key] for row in rows]) for key in KEYS})
    if any(not np.isfinite(features).all() or features.dtype != np.float32
           or features.shape[0] != len(rows) or valid.dtype != np.bool_
           or valid.tolist() != (reasons == "").tolist() or np.any(features[~valid] != 0)
           for features, valid, reasons in (clean, alternate)):
        raise ValueError("Audio/visual feature payload does not preserve width, validity or zero placeholders")
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def run_pilot(dataset, output):
    dialogue, index = PILOT[dataset]
    rows = [row for row in open_job(RUNTIME, dataset, "audio", "validation") if row["dialogue_id"] == dialogue]
    lane = FrozenAudio(dataset, rows)
    output.mkdir(parents=True, exist_ok=True)
    target = rows[index]
    if sha256(target["audio_path"]) != target["audio_sha256"]:
        raise ValueError("Unverified original target audio")
    mod = output / "audio_gain_070.wav"
    if mod.exists():
        raise FileExistsError(mod)
    subprocess.run([str(lane.ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
                    "-i", target["audio_path"], "-map", "0:a:0", "-vn", "-ar", "16000", "-ac", "1",
                    "-af", "volume=0.7", "-c:a", "pcm_s16le", "-fflags", "+bitexact", "-flags:a", "+bitexact",
                    str(mod)], check=True, timeout=120)
    mutant_sha = sha256(mod)
    clean, corrupt, evidence = lane.extract_pair({index: (mod, mutant_sha)})
    if not clean[1][index] or not corrupt[1][index] or np.array_equal(clean[0][index], corrupt[0][index]):
        raise ValueError("The Validation audio smoke did not produce an observed changed feature")
    path = output / "audio.npz"
    save_pair(path, rows, clean, corrupt)
    write_json(path.with_suffix(".json"), {
        **evidence, "role": "validation", "dialogue_id": dialogue, "target_source_index": index,
        "target_utterance_id": target["utterance_id"], "transform": "pcm_gain", "parameters": {"gain": 0.7},
        "clean_source_sha256": target["audio_sha256"], "corrupted_source_sha256": mutant_sha,
        "corrupted_media_name": mod.name, "feature_archive_sha256": sha256(path),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(PILOT))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run_pilot(args.dataset, args.out)


if __name__ == "__main__":
    main()
