"""Strictly convert an acquired MMIN TensorFlow checkpoint to the V2 NPZ format."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from denseface import DenseFace, save_npz_state, sha256_file


def tensor_spec(model):
    """Map inference-relevant MMIN TF variable names to PyTorch state tensors."""
    spec = {"stem.weight": ("Initial_convolution/kernel", (3, 2, 0, 1))}

    def normalization(target, source):
        for parameter, variable in (
            ("weight", "gamma"), ("bias", "beta"),
            ("running_mean", "moving_mean"), ("running_var", "moving_variance"),
        ):
            spec[f"{target}.{parameter}"] = f"{source}/BatchNorm/{variable}", None

    def preactivation(target, source):
        normalization(f"{target}.norm", source)
        spec[f"{target}.conv.weight"] = f"{source}/kernel", (3, 2, 0, 1)

    for block in range(model.block_count):
        for layer in range(model.block_size):
            target = f"blocks.{block}.{layer}"
            source = f"Block_{block}/layer_{layer}"
            preactivation(f"{target}.bottleneck", f"{source}/bottleneck")
            preactivation(f"{target}.composite", f"{source}/composite_function")
        if block < model.block_count - 1:
            preactivation(f"transitions.{block}", f"Transition_after_block_{block}/composite_function")
    normalization("final_norm", "Transition_to_classes")
    spec["head.weight"] = "Transition_to_classes/W", (1, 0)
    spec["head.bias"] = "Transition_to_classes/bias", None
    return spec


def import_tensors(model, reader):
    spec = tensor_spec(model)
    source_names = reader.get_variable_to_shape_map()
    state = model.state_dict()
    expected = {key for key in state if not key.endswith("num_batches_tracked")}
    if expected != spec.keys():
        raise ValueError("The TensorFlow mapping no longer matches the DenseFace implementation")
    for target, (source, permutation) in spec.items():
        if source not in source_names:
            raise ValueError(f"TensorFlow checkpoint is missing {source}")
        data = reader.get_tensor(source)
        if permutation:
            data = data.transpose(permutation)
        if tuple(data.shape) != tuple(state[target].shape) or data.dtype != np.float32:
            raise ValueError(f"Invalid shape or dtype for the TensorFlow checkpoint tensor {source}")
        if not np.isfinite(data).all() or (target.endswith("running_var") and np.any(data < 0)):
            raise ValueError(f"Invalid values for the TensorFlow checkpoint tensor {source}")
        state[target] = torch.from_numpy(np.array(data, copy=True, order="C"))
    model.load_state_dict(state, strict=True)


def verify_checkpoint_files(prefix, expected):
    files = [Path(str(prefix) + ".index"), *sorted(prefix.parent.glob(prefix.name + ".data-*"))]
    if len(files) < 2 or set(expected) != {file.name for file in files}:
        raise ValueError("The expected SHA-256 map must bind the .index and all .data files")
    for file in files:
        if sha256_file(file) != expected[file.name]:
            raise ValueError(f"TensorFlow source bytes differ for {file.name}")


def main():
    import tensorflow as tf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--checksums", required=True, type=Path,
                        help="JSON object mapping checkpoint filenames to independently obtained SHA-256")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    expected = json.loads(args.checksums.read_text())
    verify_checkpoint_files(args.prefix, expected)
    model = DenseFace()
    import_tensors(model, tf.train.load_checkpoint(str(args.prefix)))
    save_npz_state(model, args.output)
    print(json.dumps({"source_checkpoint_files": expected, "output_sha256": sha256_file(args.output),
                      "scope": "tensor_conversion_only_verify_source_and_pretraining_separately"}))


if __name__ == "__main__":
    main()
