"""Mask-aware V2 execution of the official M³Net GRU/BN hypergraph model.

The upstream parameter layout and weights are inherited unchanged. This
forward uses separate utterance and modality masks, and only observed
modalities enter the low- and high-frequency graphs. No added learned gates.
"""
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_sequence, pad_packed_sequence

from model import Model as OfficialModel

from .cmerc_graph import graph_forward


DIMS = {
    "IEMOCAP": {"audio": 1582, "visual": 100, "text": 1024, "speaker": 2, "classes": 6, "graph": 512},
    "MELD": {"audio": 300, "visual": 342, "text": 1024, "speaker": 9, "classes": 7, "graph": 1024},
}
MODALITIES = ("text", "audio", "visual")


def _selected_transform(values, observed, layer):
    """Run an affine map only for observed rows and scatter back."""
    selected = layer(values[observed])
    return selected.new_zeros((*observed.shape, selected.shape[-1])).masked_scatter(
        observed[..., None], selected.reshape(-1))


def _batch_normalize(layer, selected):
    if layer.training and selected.size(0) < 2:
        # At most one observation has no sample variance. Do not fit moments.
        return F.batch_norm(selected, layer.running_mean, layer.running_var, layer.weight, layer.bias,
                            training=False, momentum=0.0, eps=layer.eps)
    return layer(selected)


def _observed_text(model, layers, observed):
    # Match the original [B, T, C] normalization order after removing absent rows.
    if not observed.any():
        return layers[0].new_zeros((*observed.shape, model.gru_l.input_size))
    values = [_batch_normalize(bn, layer.transpose(0, 1)[observed])
              for layer, bn in zip(layers, (model.normBNa, model.normBNb, model.normBNc, model.normBNd))]
    average = (values[0] + values[1] + values[2] + values[3]) / 4
    if model.dataset != "MELD":
        average = model.linear_l(average)
    return average.new_zeros((*observed.shape, average.size(-1))).masked_scatter(observed[..., None],
                                                                                average.reshape(-1))


def _observed_gru(gru, text, observed):
    """Run recurrence only on observed text, retaining original utterance slots."""
    result = text.new_zeros((*observed.shape, 2 * gru.hidden_size))
    lengths = observed.sum(dim=1).tolist()
    if all(length == observed.size(1) for length in lengths):
        return gru(text.transpose(0, 1))[0].transpose(0, 1)
    active = [(index, length) for index, length in enumerate(lengths) if length]
    if not active:
        return result
    packed = pack_sequence([text[index, observed[index]] for index, _ in active], enforce_sorted=False)
    encoded = pad_packed_sequence(gru(packed)[0], batch_first=True)[0]
    for local, (index, length) in enumerate(active):
        result[index, observed[index]] = encoded[local, :length]
    return result


def _inputs(model, batch):
    utterances = batch["umask"].bool()
    lengths = utterances.sum(dim=1).tolist()
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("M³Net requires nonempty dialogues")
    prefix = torch.arange(utterances.size(1), device=utterances.device)[None, :] < torch.as_tensor(
        lengths, device=utterances.device)[:, None]
    if not torch.equal(utterances, prefix):
        raise ValueError("Expected prefix-only padding without removing utterances inside the dialogue")
    validity = {}
    for modality in MODALITIES:
        mask = batch["modality_valid"][modality]
        if mask.dtype != torch.bool or mask.shape != utterances.shape or torch.any(mask & ~utterances):
            raise ValueError(f"Invalid modality mask for {modality}")
        validity[modality] = mask

    dims = DIMS[model.dataset]
    qmask = batch["qmask"]
    if qmask.shape != (*utterances.T.shape, dims["speaker"]):
        raise ValueError("qmask shape does not match Canonical talker width or dialogue coordinates")
    if torch.any(qmask.sum(dim=-1) != utterances.T):
        raise ValueError("qmask must carry a speaker on each real utterance and none on padding")
    layers = batch.get("text_layers")
    if layers is None:
        layers = batch["text"].unbind(dim=2)
    if len(layers) != 4 or any(x.shape != (*utterances.T.shape, dims["text"]) for x in layers):
        raise ValueError("Expected four aligned 1024-dimensional text layers")
    for modality, width in (("audio", model.linear_a.in_features), ("visual", model.linear_v.in_features)):
        if batch[modality].shape != (*utterances.T.shape, width):
            raise ValueError(f"Invalid input dimensions for {modality}")
    return utterances, lengths, qmask, validity, layers


class MaskedM3Net(OfficialModel):
    """Original M³Net layer layout with an explicitly masked V2 forward."""

    def forward(self, batch, *, diagnostics=False):
        utterances, lengths, qmask, validity, layers = _inputs(self, batch)
        text = _observed_gru(self.gru_l, _observed_text(self, layers, validity["text"]), validity["text"])
        audio = _selected_transform(batch["audio"].transpose(0, 1), validity["audio"], self.linear_a)
        visual = _selected_transform(batch["visual"].transpose(0, 1), validity["visual"], self.linear_v)
        flat = {key: value[utterances] for key, value in validity.items()}
        fusion = graph_forward(self.graph_model, audio[utterances], visual[utterances], text[utterances],
                               flat, lengths, qmask, context=batch.get("context"))
        selected = self.smax_fc(F.relu(self.dropout_(fusion)))
        logits = selected.new_zeros((*utterances.shape, selected.size(-1)))
        logits[utterances] = selected
        result = {"logits": logits}
        if diagnostics:
            merged = fusion.new_zeros((*utterances.shape, fusion.size(-1)))
            merged[utterances] = fusion
            result.update(projected={"text": text.transpose(0, 1), "audio": audio.transpose(0, 1),
                                     "visual": visual.transpose(0, 1)},
                          fusion=merged)
        return result


def build_model(dataset, config: Mapping):
    """Construct the published GRU/BN/concat_DHT variant for the selected feature widths."""
    dims = DIMS[dataset]
    dropout = float(config.get("dropout", 0.5 if dataset == "IEMOCAP" else 0.4))
    return MaskedM3Net(
        "GRU", dims["text"], dims["graph"], 150, 100, 100, 100, 512,
        n_speakers=dims["speaker"], max_seq_len=200, window_past=10, window_future=10,
        n_classes=dims["classes"], context_attention="general", dropout=dropout,
        no_cuda=True, graph_type="hyper", graph_construct="direct",
        use_residue=bool(config.get("use_residue", False)), D_m_v=config.get("visual", dims["visual"]),
        D_m_a=dims["audio"],
        modals="avl", att_type="concat_DHT", av_using_lstm=False, dataset=dataset, use_speaker=True,
        use_modal=False, norm="BN", num_L=int(config.get("num_L", 3)),
        num_K=int(config.get("num_K", 4 if dataset=="IEMOCAP" else 3)),
    )


def forward_batch(model, batch, *, diagnostics=False):
    return model(batch, diagnostics=diagnostics)
