"""Official-cache forwards for both hybrid feature experiments."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from downstream_v2 import cmerc_adapter, m3net_adapter
from downstream_v2.cmerc_graph import graph_forward
from official_iemocap_reproduction import adapters as released


@dataclass(frozen=True)
class OfficialCacheAdapter(released.ForwardAdapter):
    def build_model(self, dataset, config):
        if dataset == "IEMOCAP":
            return super().build_model(dataset, config)
        if dataset != "MELD" or config["visual"] != 342:
            raise ValueError("Expected the released MELD 342-dimensional visual layout")
        api = m3net_adapter if self.model == "m3net" else cmerc_adapter
        return api.build_model(dataset, config)

    def forward_batch(self, model, batch):
        if model.dataset == "IEMOCAP":
            return super().forward_batch(model, batch)

        real, lengths, speakers, _, layers = m3net_adapter._inputs(model, batch)
        time, size, width = layers[0].shape
        normalized = []
        for raw, bn in zip(layers, (model.normBNa, model.normBNb, model.normBNc, model.normBNd)):
            flat = raw.transpose(0, 1).reshape(-1, width)
            normalized.append(bn(flat).reshape(size, time, width).transpose(0, 1))
        average = (normalized[0] + normalized[1] + normalized[2] + normalized[3]) / 4
        # The released MELD GRU bypasses linear_l for both model variants.
        text = model.gru_l(average)[0]
        audio = model.linear_a(batch["audio"])
        visual = model.linear_v(batch["visual"])
        observed = {name: real[real] for name in cmerc_adapter.MODALITIES}
        hidden = graph_forward(model.graph_model, audio.transpose(0, 1)[real], visual.transpose(0, 1)[real],
                               text.transpose(0, 1)[real], observed, lengths, speakers,
                               context=batch.get("context"))
        scores = model.smax_fc(F.relu(model.dropout_(hidden)))
        logits = scores.new_zeros((*real.shape, scores.shape[-1]))
        logits[real] = scores
        return {"logits": logits, "hidden": hidden}

    @torch.no_grad()
    def paper_views(self, model, batch):
        if model.dataset == "IEMOCAP":
            return super().paper_views(model, batch)

        previous_mode = model.training
        model.eval()
        try:
            layers = tuple(released._official_means(layer) for layer in batch["text_layers"])
            variants = {
                "text": dict(batch, text_layers=layers, text=torch.stack(layers, dim=-2)),
                "audio": dict(batch, audio=released._official_means(batch["audio"])),
                "visual": dict(batch, visual=released._official_means(batch["visual"])),
                "intra": dict(batch, context="intra"),
                "inter": dict(batch, context="inter"),
            }
            return {name: self.forward_batch(model, variant)["logits"] for name, variant in variants.items()}
        finally:
            model.train(previous_mode)


def adapter(model):
    if model not in ("m3net", "cmerc"):
        raise ValueError("Unknown model")
    return OfficialCacheAdapter(model, compatibility=True)
