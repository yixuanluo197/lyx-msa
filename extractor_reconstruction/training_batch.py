"""Collate verified LYX dialogues for M³Net/CMERC without starting a model."""

import torch
from torch.nn.utils.rnn import pad_sequence


MODALITIES = ("text", "audio", "visual")


def collate_reconstructed(dialogues):
    """Accept item dictionaries yielded by feature_store.load_dialogues.

    Feature tensors and qmask are time-major. umask and modality_valid are
    batch-major. Only real utterances appear in flattened supervision arrays.
    """
    if not dialogues or any(not item["utterance_ids"] for item in dialogues):
        raise ValueError("A batch needs at least one nonempty dialogue")
    label_presence = ["labels" in item for item in dialogues]
    if any(label_presence) and not all(label_presence):
        raise ValueError("Do not mix labeled dialogues and inference-only dialogues")

    lengths = [len(item["utterance_ids"]) for item in dialogues]
    umask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]

    def pad(values, *, batch_first=False):
        return pad_sequence([torch.from_numpy(value) for value in values], batch_first=batch_first)

    result = {
        "text": [pad(item["text"][layer] for item in dialogues) for layer in range(4)],
        "audio": pad(item["audio"] for item in dialogues),
        "visual": pad(item["visual"] for item in dialogues),
        "qmask": pad(item["speakers"] for item in dialogues),
        "umask": umask.to(torch.float32),
        "lengths": lengths,
        "dialogue_ids": [item["dialogue_id"] for item in dialogues],
        "utterance_ids": [item["utterance_ids"] for item in dialogues],
        "modality_valid": {
            name: pad((item["valid"][name] for item in dialogues), batch_first=True)
            for name in MODALITIES
        },
        "missing_reason": {name: [item["missing_reason"][name] for item in dialogues] for name in MODALITIES},
    }
    if all(label_presence):
        labels = torch.cat([torch.from_numpy(item["labels"]) for item in dialogues])
        supervised_rows = labels >= 0
        result["supervised_rows"] = supervised_rows
        result["known_targets"] = labels[supervised_rows]
    return result
