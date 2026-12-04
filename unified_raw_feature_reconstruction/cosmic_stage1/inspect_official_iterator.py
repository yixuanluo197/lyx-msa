"""Inspect the same Fairseq task and single-GPU batch sampler without training."""

import json
import math
import os
from pathlib import Path

import torch
from fairseq import options, tasks, utils
from fairseq.dataclass.utils import convert_namespace_to_omegaconf
from omegaconf import OmegaConf


def main():
    args = options.parse_args_and_arch(options.get_training_parser())
    cfg = convert_namespace_to_omegaconf(args)
    if (cfg.dataset.train_subset, cfg.dataset.valid_subset) != ("train", "valid"):
        raise ValueError("Only Canonical train and valid can enter the Fairseq task")
    task = tasks.setup_task(cfg.task)
    sizes = {}
    for split in ("train", "valid"):
        task.load_dataset(split, combine=split == "train", epoch=1)
        sizes[split] = len(task.dataset(split))

    data = task.dataset("train")
    batches = task.get_batch_iterator(
        dataset=data,
        max_tokens=cfg.dataset.max_tokens,
        max_sentences=cfg.dataset.batch_size,
        max_positions=utils.resolve_max_positions(
            task.max_positions(), cfg.task.max_positions, cfg.dataset.max_tokens
        ),
        ignore_invalid_inputs=True,
        required_batch_size_multiple=cfg.dataset.required_batch_size_multiple,
        seed=cfg.common.seed,
        num_shards=1,
        shard_id=0,
        epoch=1,
        skip_remainder_batch=cfg.optimization.skip_remainder_batch,
    )
    if cfg.dataset.update_ordered_indices_seed or len(cfg.optimization.update_freq) != 1:
        raise ValueError("Expected invariant per-epoch batch count and accumulation")
    accumulation = cfg.optimization.update_freq[0]
    rounding = math.floor if cfg.optimization.skip_remainder_batch else math.ceil
    if sum(len(indices) for indices in batches.frozen_batches) != sizes["train"]:
        raise ValueError("The Fairseq sampler did not cover all Train rows")
    # With the pinned sentence_prediction task and invariant seed, each epoch
    # reshuffles batch order while keeping this sampler size unchanged.
    result = {
        "torch_version": torch.__version__,
        "supervised_rows": sizes,
        "microbatches_per_epoch": len(batches),
        "updates_per_epoch": rounding(len(batches) / accumulation),
        "max_actual_padded_tokens": int(max(
            len(indices) * max(data.num_tokens(int(index)) for index in indices)
            for indices in batches.frozen_batches
        )),
        "effective_config": OmegaConf.to_container(cfg, resolve=False),
    }
    Path(os.environ["LYX_COSMIC_INSPECTION"]).write_text(
        json.dumps(result, indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    main()
