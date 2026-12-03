"""Released IEMOCAP forwards and a separately selectable observation-aware control."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from downstream_v2 import cmerc_adapter, m3net_adapter
from downstream_v2.cmerc_graph import graph_forward


_BN_NAMES = ("normBNa", "normBNb", "normBNc", "normBNd")


def official_forward(model, batch):
    """Execute the released BN/GRU/concat_DHT path with the original all-observed graph.

    The upstream layers and learnable edge slots are unchanged. The graph's
    edge-list operations are evaluated algebraically in device-native blocks.
    No validity mask is applied to released observations, including zero visuals.
    """
    real, lengths, speakers, _, layers = m3net_adapter._inputs(model, batch)
    time, size, width = layers[0].shape
    processed = []
    for raw, norm_name in zip(layers, _BN_NAMES):
        norm = getattr(model, norm_name)
        flat = raw.transpose(0, 1).reshape(-1, width)
        processed.append(norm(flat).reshape(size, time, width).transpose(0, 1))
    average = (processed[0] + processed[1] + processed[2] + processed[3]) / 4
    text = model.gru_l(model.linear_l(average))[0]
    audio = model.linear_a(batch["audio"])
    visual = model.linear_v(batch["visual"])
    valid = {name: real[real] for name in cmerc_adapter.MODALITIES}
    hidden = graph_forward(model.graph_model, audio.transpose(0, 1)[real], visual.transpose(0, 1)[real],
                           text.transpose(0, 1)[real], valid, lengths, speakers, context=batch.get("context"))
    scores = model.smax_fc(F.relu(model.dropout_(hidden)))
    logits = scores.new_zeros((*real.shape, scores.shape[-1]))
    logits[real] = scores
    return {"logits": logits, "hidden": hidden}


def _official_means(raw):
    return raw.mean(dim=0, keepdim=True).expand_as(raw)


@torch.no_grad()
def official_paper_views(model, batch):
    """Preserve the released padded mean and fill the complete rectangular axis."""
    train_mode = model.training
    model.eval()
    try:
        text = tuple(_official_means(raw) for raw in batch["text_layers"])
        variants = {
            "text": dict(batch, text_layers=text, text=torch.stack(text, dim=-2)),
            "audio": dict(batch, audio=_official_means(batch["audio"])),
            "visual": dict(batch, visual=_official_means(batch["visual"])),
            "intra": dict(batch, context="intra"),
            "inter": dict(batch, context="inter"),
        }
        return {name: official_forward(model, changed)["logits"] for name, changed in variants.items()}
    finally:
        model.train(train_mode)


def _eligibility(batch, compatibility):
    if not compatibility:
        return batch
    real = batch["umask"].bool()
    return {**batch, "modality_valid": {name: real for name in cmerc_adapter.MODALITIES}}


@dataclass(frozen=True)
class ForwardAdapter:
    model: str
    compatibility: bool

    def build_model(self, dataset, config):
        if dataset != "IEMOCAP" or config.get("visual", 342) != 342:
            raise ValueError("The reproduction requires the released IEMOCAP feature layout")
        api = m3net_adapter if self.model == "m3net" else cmerc_adapter
        # Both forward conditions construct exactly the same underlying modules.
        return api.build_model(dataset, {**config, "visual": 342})

    def forward_batch(self, model, batch):
        if self.compatibility:
            return official_forward(model, batch)
        api = m3net_adapter if self.model == "m3net" else cmerc_adapter
        return api.forward_batch(model, batch)

    def paper_views(self, model, batch):
        if self.compatibility:
            return official_paper_views(model, batch)
        return cmerc_adapter.paper_views(model, batch, forward_fn=self.forward_batch)

    def training_loss(self, model, batch, output, *, teacher=None, views=None):
        if self.model != "cmerc":
            raise ValueError("Only CMERC trains with the released auxiliary objective")
        if views is None:
            if teacher is None:
                raise ValueError("CMERC requires its epoch-start frozen auxiliary weights")
            views = self.paper_views(teacher, batch)
        eligible = _eligibility(batch, self.compatibility)
        return cmerc_adapter.training_loss(model, eligible, output, views=views)

    @torch.no_grad()
    def difficulty_batch(self, model, batch, output):
        views = self.paper_views(model, batch)
        cases = cmerc_adapter._differences(_eligibility(batch, self.compatibility), output["logits"], views)
        modal = sum(gap.sum(1) for gap, _, _ in cases[:3])
        context = sum(gap.sum(1) for gap, _, _ in cases[3:])
        # This is the code's max speaker-slot index plus one, not the number of unique speakers.
        # The selected released score is computed on a single dialogue without padding.
        speakers = batch["qmask"].argmax(-1).max(0).values + 1
        lengths = batch["umask"].sum(1)
        return {"score": (modal + context + speakers) / (speakers + lengths),
                "rank": modal + context, "rank_modal": modal, "rank_context": context}


def adapter(model, forward):
    if model not in ("m3net", "cmerc") or forward not in ("official", "mask", "mask_aware"):
        raise ValueError("Unknown IEMOCAP model or execution condition")
    return ForwardAdapter(model, forward == "official")
