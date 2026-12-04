"""Verify PCM-equivalent WAV and original MP4 through the same frozen MELD chain."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from extractor_reconstruction.audio.pipeline import preprocess, sha256, write_json
from extractor_reconstruction_v2.full_generation.audio.generate import (
    DATASETS, collect, frozen_encoder, infer_meld, verified_recipe,
)
from extractor_reconstruction_v2.full_generation.store import open_job


REPO = Path(__file__).resolve().parent.parent
V2_RUNTIME = REPO / "features_reconstructed_v2/full_generation"


def check(output):
    output.mkdir(parents=True, exist_ok=False)
    recipe, _, release, ffmpeg, weights = verified_recipe()
    encoder, version = frozen_encoder(recipe, weights)
    profile, fields = DATASETS["MELD"]
    results = {}
    for role in ("train", "validation"):
        source = open_job(V2_RUNTIME, "MELD", "audio", role)
        groups = defaultdict(list)
        for row in source:
            groups[row["dialogue_id"]].append(row)
        on_disk = lambda row: bool(row.get("audio_path") and row.get("audio_sha256"))
        with_missing = [group for group in groups.values() if any(map(on_disk, group)) and not all(map(on_disk, group))]
        rows = with_missing[0] if with_missing else next(group for group in groups.values() if all(map(on_disk, group)))
        exemplar = next(i for i, row in enumerate(rows) if on_disk(row))
        original = rows[exemplar]
        input_wav = output / f"MELD_{role}_clean_mono.wav"
        preprocess(Path(original["audio_path"]), input_wav, ffmpeg)
        expected_wav = sha256(input_wav)
        replay_input = rows.copy()
        replay_input[exemplar] = dict(original, audio_path=str(input_wav), audio_sha256=expected_wav)
        original_raw, original_valid, original_reasons = collect(rows, release, ffmpeg, profile, fields, 2)
        replay_raw, replay_valid, replay_reasons = collect(replay_input, release, ffmpeg, profile, fields, 2)
        original_encoded = infer_meld(encoder, "standard", weights, original_raw, original_valid, rows)
        replay_encoded = infer_meld(encoder, "standard", weights, replay_raw, replay_valid, replay_input)
        if not all(np.array_equal(a, b) for a, b in ((original_raw, replay_raw), (original_valid, replay_valid),
                                                     (original_reasons, replay_reasons), (original_encoded, replay_encoded))):
            raise ValueError(f"PCM-equivalent WAV changed the frozen context representation: {role}")
        if np.any(original_encoded[~original_valid] != 0):
            raise ValueError("Missing source row did not retain the frozen zero fill")
        wav_reencoded = output / f"MELD_{role}_roundtrip.wav"
        preprocess(input_wav, wav_reencoded, ffmpeg)
        results[role] = {"dialogue_id": original["dialogue_id"], "utterance_id": original["utterance_id"],
                         "original_source_sha256": original["audio_sha256"], "clean_wav_sha256": expected_wav,
                         "roundtrip_wav_sha256": sha256(wav_reencoded),
                         "raw_descriptors_bitwise_equal": True, "all_dialogue_embeddings_bitwise_equal": True,
                         "rows": len(rows), "valid": int(original_valid.sum()), "missing_reasons": original_reasons.tolist()}
    write_json(output / "WAV_EQUIVALENCE.json", {"dataset": "MELD", "test_read": False, "tensorflow": version,
              "open_smile_fields_sha256": fields, "encoder_sha256": recipe["selected_meld_weight_sha256"],
              "source_sha256": sha256(__file__), "roles": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    check(parser.parse_args().output)
