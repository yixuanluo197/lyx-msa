"""Original CMERC model/learning views with explicit V2 observation validity."""
import torch
from torch.nn import functional as F, utils

from model_cm import Model

from .cmerc_graph import erase_missing, graph_forward

MODALITIES = ("text", "audio", "visual")
VIEW_NAMES = (*MODALITIES, "intra", "inter")


def build_model(dataset, config):
    """Instantiate the released non-causal GRU/hyper/concat_DHT architecture."""
    if dataset not in ("IEMOCAP", "MELD"):
        raise ValueError("Unknown Canonical dataset")
    iemocap = dataset == "IEMOCAP"
    dropout = config.get("dropout", 0.5 if iemocap else 0.4)
    model = Model(
        "GRU", 1024, 512 if iemocap else 1024, 150, 100, 100, 100,
        config.get("graph_hidden", 512), 2 if iemocap else 9, 200, 10, 10,
        n_classes=6 if iemocap else 7, graph_type="hyper", graph_construct="direct",
        use_residue=False, D_m_v=config.get("visual", 100 if iemocap else 342), D_m_a=1582 if iemocap else 300,
        dropout=dropout, modals="avl", att_type="concat_DHT", dropout_rec=0.1,
        av_using_lstm=False, dataset=dataset, use_speaker=True, use_modal=False,
        norm="BN", num_L=config.get("num_L", 3), num_K=config.get("num_K", 4 if iemocap else 3),
        causal=False,
    )
    model.v2_coefficients = {
        "rank": config.get("rank_weight", 0.005 if iemocap else 0.002),
        "modal": config.get("mscl_weight", 0.05 if iemocap else 0.15),
        "context": config.get("cscl_weight", 0.05 if iemocap else 0.15),
    }
    return model


def _normalization(norm, x):
    if norm.training and x.shape[0] == 1:
        return F.batch_norm(x, norm.running_mean, norm.running_var, norm.weight, norm.bias,
                            training=False, eps=norm.eps)
    return norm(x)


def _encode_text(model, text_layers, real, observed):
    # Preserve released padded text BatchNorm/BiGRU behavior when every real
    # text observation exists. In a truly missing-text case, BN and BiGRU see
    # only observed text and the encoded results return to their original slots.
    complete = torch.equal(real, observed)
    layers = (model.normBNa, model.normBNb, model.normBNc, model.normBNd)
    if complete:
        normalized = [
            _normalization(norm, erase_missing(raw.transpose(0,1), real).reshape(-1,1024)).reshape(*real.shape,1024)
            for raw, norm in zip(text_layers, layers)
        ]
        text = (normalized[0] + normalized[1] + normalized[2] + normalized[3]) / 4
        text = text.transpose(0,1)
        if model.dataset != "MELD":
            text = model.linear_l(text)
        return model.gru_l(text)[0].transpose(0,1)
    feature_width = model.gru_l.hidden_size * 2
    encoded = text_layers[0].new_zeros((*real.shape, feature_width))
    if not observed.any():
        return encoded
    normalized = [_normalization(norm, raw.transpose(0,1)[observed])
                  for raw, norm in zip(text_layers, layers)]
    text = (normalized[0] + normalized[1] + normalized[2] + normalized[3]) / 4
    if model.dataset != "MELD":
        text = model.linear_l(text)
    lengths = observed.sum(1).tolist()
    flat_segments = text.split([length for length in lengths if length])
    batches = utils.rnn.pad_sequence(flat_segments)
    pack = utils.rnn.pack_padded_sequence(batches,[length for length in lengths if length],enforce_sorted=False)
    unpacked, _ = utils.rnn.pad_packed_sequence(model.gru_l(pack)[0])
    encoded[observed] = torch.cat([unpacked[:length,index] for index,length in enumerate(length for length in lengths if length)])
    return encoded


def _project(layer, values, observed):
    inputs = erase_missing(values.transpose(0,1), observed)
    return erase_missing(layer(inputs), observed)


def forward_batch(model, batch):
    """Return padded [B,T,C] class scores and packed post-graph modality parts."""
    real = batch["umask"].bool()
    observed = {name:batch["modality_valid"][name].bool() & real for name in MODALITIES}
    lengths = real.sum(1).tolist()
    if min(lengths) < 1:
        raise ValueError("CMERC expects nonempty Canonical dialogues")
    text = _encode_text(model,batch["text_layers"],real,observed["text"])
    audio = _project(model.linear_a,batch["audio"],observed["audio"])
    visual = _project(model.linear_v,batch["visual"],observed["visual"])
    info = {name:mask[real] for name,mask in observed.items()}
    hidden = graph_forward(model.graph_model,audio[real],visual[real],text[real],info,lengths,batch["qmask"],
                           context=batch.get("context"))
    scores = model.smax_fc(F.relu(model.dropout_(hidden)))
    logits = scores.new_zeros((*real.shape, scores.shape[-1]))
    logits[real] = scores
    return {"logits":logits,"hidden":hidden,"modality_features":dict(zip(MODALITIES,hidden.chunk(3,dim=-1)))}


def _mean_view(raw, observed):
    witnessed = observed.transpose(0,1)
    total = erase_missing(raw,witnessed).sum(0,keepdim=True)
    count = witnessed.sum(0).clamp_min(1)[None,:,None]
    return erase_missing((total/count).expand_as(raw),witnessed)


@torch.no_grad()
def paper_views(model, batch, forward_fn=forward_batch):
    """Original CMERC mean replacement and two speaker-context comparison views.

    Observation validity is inherited unchanged. A replacement mean uses only
    observed values in that dialogue and is never placed into a missing slot.
    """
    train_mode = model.training
    model.eval()
    try:
        real = batch["umask"].bool()
        valid = batch["modality_valid"]
        layer_means = tuple(_mean_view(raw,valid["text"] & real) for raw in batch["text_layers"])
        altered = {
            "text":dict(batch,text_layers=layer_means,text=torch.stack(layer_means,dim=-2)),
            "audio":dict(batch,audio=_mean_view(batch["audio"],valid["audio"] & real)),
            "visual":dict(batch,visual=_mean_view(batch["visual"],valid["visual"] & real)),
            "intra":dict(batch,context="intra"),
            "inter":dict(batch,context="inter"),
        }
        return {name:forward_fn(model,inputs)["logits"] for name,inputs in altered.items()}
    finally:
        model.train(train_mode)


def true_class_log_probability(logits, labels, valid):
    safe_labels = labels.masked_fill(~valid,0)
    return F.log_softmax(logits,dim=-1).gather(-1,safe_labels.unsqueeze(-1)).squeeze(-1)


def _differences(batch, ordinary, views):
    """Paper hinge comparisons with separate supervised/observation eligibility."""
    labels = batch["labels"]
    active = batch["label_mask"].bool() & batch["umask"].bool()
    base = true_class_log_probability(ordinary,labels,active)
    base_correct = ordinary.argmax(-1) == labels
    matched = []
    for name in VIEW_NAMES:
        allowed = active
        if name in MODALITIES:
            allowed = allowed & batch["modality_valid"][name].bool()
        other_logits = views[name].detach()
        changed = true_class_log_probability(other_logits,labels,allowed)
        gap = torch.where(allowed & (changed >= base),changed-base,0.0)
        labels_view = base_correct & ((other_logits.argmax(-1) != labels) | (base > changed))
        matched.append((gap,labels_view,allowed))
    return matched


def _contrastive(hidden, targets):
    """Released CKSCL's ε, normalization, inverse support, and temperature."""
    count = len(targets)
    if count < 2:
        return hidden.sum() * 0.0
    unit = F.normalize(hidden,dim=-1)
    sim = torch.exp(unit @ unit.T / 0.07)
    off_diagonal = ~torch.eye(count,dtype=torch.bool,device=hidden.device)
    similar = (targets[:,None] == targets[None,:]).to(hidden.dtype) + 1e-7
    similarity = sim * off_diagonal
    odds = (similarity * similar).sum(1)/similarity.sum(1)
    counts = torch.bincount(targets.long(),minlength=2)
    weight = count/counts[targets.long()].to(hidden.dtype)
    return -(odds.log()*weight).mean()


def training_loss(model,batch,output,*,teacher=None,views=None):
    """Original focal/NLL, confidence ranking and two contrastive objectives."""
    from .objectives import classification_loss

    if views is None:
        if teacher is None:
            raise ValueError("CMERC training requires the released epoch-start eval snapshot")
        views = paper_views(teacher,batch)
    logits = output["logits"]
    real = batch["umask"].bool()
    classification = classification_loss(logits,batch["labels"],batch["label_mask"].bool() & real,model.dataset)
    cases = _differences(batch,logits,views)
    margin = sum(gap.sum() for gap,_,_ in cases)
    terms = [_contrastive(output["hidden"][allowed[real]],target[allowed]) for _,target,allowed in cases]
    modal = sum(terms[:3])
    context = sum(terms[3:])
    weight = model.v2_coefficients
    total = classification + weight["rank"]*margin + weight["modal"]*modal + weight["context"]*context
    return {"loss":total,"classification":classification,"rank":margin,"modal_contrast":modal,
            "context_contrast":context}


@torch.no_grad()
def difficulty_batch(model,batch,output,forward_fn=forward_batch):
    """Recalculate the released per-dialogue curriculum difficulty from a new teacher."""
    ordinary = output["logits"]
    cases = _differences(batch,ordinary,paper_views(model,batch,forward_fn))
    rank_modality = sum(gap.sum(1) for gap,_,_ in cases[:3])
    rank_context = sum(gap.sum(1) for gap,_,_ in cases[3:])
    lengths = batch["umask"].sum(1)
    speakers = batch["qmask"].argmax(-1).max(0).values + 1
    result = (rank_modality + rank_context + speakers) / (speakers + lengths)
    return {"score":result,"rank":rank_modality + rank_context,"rank_modal":rank_modality,"rank_context":rank_context}
