"""Replay the pinned MELD HDF5 from its published Train and Validation inputs."""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from audio_visual_reconstruction import meld_audio as historical
from extractor_reconstruction.audio import pipeline


STEPS = 33
INPUT_WIDTH = 1611
UNITS = 150
TOLERANCE = 1e-5


def read_checkpoint():
    path, expected = historical.HISTORICAL_FILES["hdf5"]
    historical.verify(path, expected)
    with h5py.File(path, "r") as checkpoint:
        model = json.loads(checkpoint.attrs["model_config"])["config"]
        training = json.loads(checkpoint.attrs["training_config"])
        layers = model["layers"]
        recorded = [layer["class_name"] for layer in layers]
        gru = layers[2]["config"]["layer"]
        details = gru["config"]
        if (
            checkpoint.attrs["keras_version"] != "2.2.0"
            or checkpoint.attrs["backend"] != "tensorflow"
            or recorded != ["InputLayer", "Masking", "Bidirectional", "TimeDistributed", "Dropout", "TimeDistributed"]
            or tuple(layers[0]["config"]["batch_input_shape"][1:]) != (STEPS, INPUT_WIDTH)
            or layers[1]["config"]["mask_value"] != 0
            or layers[2]["config"]["merge_mode"] != "concat"
            or gru["class_name"] != "GRU"
            or details["units"] != UNITS
            or details["reset_after"]
            or details["activation"] != "tanh"
            or details["recurrent_activation"] != "hard_sigmoid"
        ):
            raise ValueError("Pinned checkpoint does not declare the released MELD audio architecture")
        arrays = tuple(
            tuple(np.asarray(checkpoint[f"model_weights/utter/utter/{direction}_gru_1/{name}:0"]) for name in
                  ("kernel", "recurrent_kernel", "bias"))
            for direction in ("forward", "backward")
        )
        if any([x.shape for x in triplet] != [(INPUT_WIDTH, 3 * UNITS), (UNITS, 3 * UNITS), (3 * UNITS,)]
               or any(x.dtype != np.float32 for x in triplet) for triplet in arrays):
            raise ValueError("Invalid release gate tensors")
        return {"keras_version": checkpoint.attrs["keras_version"], "backend": checkpoint.attrs["backend"],
                "input_shape": [STEPS, INPUT_WIDTH], "layers": layers, "training_config": training}, arrays


def hard_sigmoid(gate):
    return np.clip(gate * np.float32(0.2) + np.float32(0.5), 0, 1)


def direction(x, mask, weights, reverse):
    kernel, recurrent, bias = weights
    update_kernel, reset_kernel, proposal_kernel = np.split(recurrent, 3, axis=1)
    states = np.zeros((len(x), UNITS), dtype=np.float32)
    output = np.empty((len(x), STEPS, UNITS), dtype=np.float32)
    time_indices = range(STEPS - 1, -1, -1) if reverse else range(STEPS)
    for t in time_indices:
        observed = mask[:, t]
        previous = states[observed]
        inputs = x[observed, t] @ kernel + bias
        update, reset, candidate = np.split(inputs, 3, axis=1)
        update = hard_sigmoid(update + previous @ update_kernel)
        reset = hard_sigmoid(reset + previous @ reset_kernel)
        candidate = np.tanh(candidate + (reset * previous) @ proposal_kernel)
        states[observed] = update * previous + (1 - update) * candidate
        output[:, t] = states
    return output


def parity(actual, expected):
    result = historical.compare(actual, expected)
    if result["rows_allclose_1e-5"] != len(expected):
        raise ValueError(f"Historical audio parity failed: {result}")
    return result


def run(output):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "-1":
        raise ValueError("Set CUDA_VISIBLE_DEVICES=-1 for the frozen CPU replay")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tensorflow as tf

    output.mkdir(parents=True, exist_ok=False)
    metadata, parameters = read_checkpoint()
    keyed, canonical = historical.load_inputs()
    reference = historical.legacy_coordinates(keyed, canonical)
    keras_outputs, keras_results = historical.replay_historical(tf, keyed, reference)
    results = {}
    for role in historical.ROLES:
        coords, official_300 = reference[role]
        observed = np.any(coords != 0, axis=1)
        x, mask, _, groups = historical.as_sequences(keyed[role], coords, valid=observed, pad=STEPS, official_order=True)
        if not np.array_equal(mask, np.any(x != 0, axis=-1)) or not all(
                np.all(~mask[index, len(rows):]) and np.count_nonzero(x[index, len(rows):]) == 0
                for index, rows in enumerate(groups)):
            raise ValueError(f"Historical right padding or zero masking failed: {role}")
        numpy_out = historical.flatten(np.concatenate((direction(x, mask, parameters[0], False),
                                                       direction(x, mask, parameters[1], True)), axis=-1), groups)
        result = {
            "rows": len(coords), "dialogues": len(groups), "shape": list(numpy_out.shape),
            "keras_vs_release_300": keras_results[role]["GRU_vs_official_300"],
            "numpy_vs_release_300": parity(numpy_out, official_300),
            "numpy_vs_keras": parity(numpy_out, keras_outputs[role]),
            "released_1611_zero_rows": int((~observed).sum()),
            "contextual_output_nonzero_on_zero_input_rows": int(np.any(numpy_out[~observed] != 0, axis=1).sum()),
        }
        file = output / f"historical_replayed_{role}.npz"
        pipeline.write_npz(file, features=keras_outputs[role], dialogue_id=keyed[role]["dialogue_id"],
                           utterance_id=keyed[role]["utterance_id"], utterance_index=keyed[role]["utterance_index"],
                           real_input=observed)
        result["artifact"] = {"name": file.name, "sha256": pipeline.sha256(file)}
        results[role] = result
        print(json.dumps({role: result}, ensure_ascii=False), flush=True)
    receipt = {
        "status": "VERIFIED_RELEASE_COORDINATES_TO_300",
        "phase": "official_hdf5_replay",
        "roles": list(historical.ROLES),
        "test_rows_indexed": False,
        "test_audio_or_labels_accessed": False,
        "pickle_container_scope": "Pinned aggregate pickles are deserialized for Train and Validation roles only. "
        "Some containers share layout with other roles; no Test slot is indexed, exported, or scored.",
        "canonical_sha256": pipeline.CANONICAL_HASH,
        "historical_shas": {name: sha for name, (_, sha) in historical.HISTORICAL_FILES.items()},
        "source_sha256": {"replay": pipeline.sha256(__file__), "historical_helper": pipeline.sha256(historical.__file__)},
        "atol_and_rtol": TOLERANCE,
        "architecture": metadata,
        "keras_emulation_runtime": tf.__version__,
        "independent_equations": "old Keras clip(0.2*x+0.5, 0, 1), reset-gate before recurrent proposal product; "
        "mask carries previous hidden state in each direction, and backward outputs restore chronological order",
        "results": results,
    }
    pipeline.write_json(output / "REPLAY_RECEIPT.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
