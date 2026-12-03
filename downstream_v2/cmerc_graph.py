"""Device-native execution of the released M3Net/CMERC graph with observation masks.

The released hyperedges keep their original slot and parameter indexing. The
released high-frequency gate factors exactly into target and source scalar
projections. Temporal and current-utterance edges then admit block products,
avoiding creation of an edge-by-hidden feature tensor.
"""
import torch
import torch.nn.functional as F


def erase_missing(values, valid):
    """A missing observation is excluded even if its payload is nonzero or NaN."""
    return torch.where(valid.unsqueeze(-1), values, 0.0)


def safe_inverse(values, exponent):
    present = values != 0
    base = torch.where(present, values, 1.0)
    return torch.where(present, base.pow(exponent), 0.0)


def packed_layout(lengths, device, time):
    lengths = torch.as_tensor(lengths, device=device)
    positions = torch.arange(time, device=device)
    real = positions.unsqueeze(0) < lengths.unsqueeze(1)
    offset = lengths.cumsum(0) - lengths
    packed_id = offset[:, None] + positions[None, :]
    return lengths, positions, real, offset, packed_id


def _low_operator(graph, x, valid, lengths, positions, real, offset, packed_id):
    """Original two-pass HypergraphConv with validity-masked incidences."""
    count = x.shape[0]
    edges = count + 3 * len(lengths)
    if edges > graph.hyperedge_weight.numel() or 3 * count > graph.EW_weight.numel():
        raise ValueError("Original hypergraph learned slot capacity exceeded")
    batch = torch.arange(len(lengths), device=x.device)
    modalities = torch.arange(3, device=x.device)
    dialogue_id = batch[:, None].expand_as(real)[real]
    local_pos = positions.expand_as(real)[real]
    # Feature order below is packed utterance × modality. Weight slots remain
    # the original layout of dialogue × modality × local utterance position.
    weight_ids = (3 * offset[dialogue_id, None] + local_pos[:, None]
                  + lengths[dialogue_id, None] * modalities[None, :])
    each_dialogue_edge = offset[dialogue_id] + 3 * dialogue_id
    temporal_edge = each_dialogue_edge[:, None] + modalities[None, :]
    within_edge = (packed_id[real] + 3 * dialogue_id + 3)[:, None].expand(-1, 3)
    weight = graph.hyperedge_weight
    membership = valid.to(x.dtype)
    weighted_nodes = graph.EW_weight[weight_ids] * membership
    degree_edge = x.new_zeros(edges).index_add_(0, temporal_edge.flatten(), weighted_nodes.flatten())
    degree_edge = degree_edge.index_add_(0, within_edge.flatten(), weighted_nodes.flatten())
    scale_edge = safe_inverse(degree_edge, -1)
    degree_node = (weight[temporal_edge] + weight[within_edge]) * membership
    scale_node = safe_inverse(degree_node, -1)
    out = x
    for number in range(1, graph.num_L + 1):
        # Invalid slots contribute neither messages nor normalization mass.
        out = erase_missing(out, valid)
        values = out.flatten(0, 1)
        collected = out.new_zeros((edges, out.shape[-1])).index_add_(0, temporal_edge.flatten(), values)
        collected = collected.index_add_(0, within_edge.flatten(), values) * scale_edge[:, None]
        out = (collected[temporal_edge] + collected[within_edge]) * scale_node[:, :, None]
        layer = getattr(graph, f"hyperconv{number}")
        if layer.use_attention:
            raise ValueError("This adaptation is only for the released attention=False graph")
        if layer.bias is not None:
            out = out + layer.bias
        out = erase_missing(F.leaky_relu(out), valid)
    return out


def _high_operator(graph, x, valid, speakers, real, context):
    """Original highConv gate, normalizations and residual in two edge blocks."""
    b, t = real.shape
    h = x.shape[-1]
    observed = torch.zeros((b, t, 3), dtype=torch.bool, device=x.device)
    observed[real] = valid
    obs_by_modal = observed.transpose(1, 2)
    time_links = obs_by_modal.unsqueeze(-1) & obs_by_modal.unsqueeze(-2)
    time_links = time_links & ~torch.eye(t, dtype=torch.bool, device=x.device)
    if context is not None:
        if context not in ("intra", "inter"):
            raise ValueError("Unknown paper context view")
        same_speaker = (speakers.unsqueeze(-1) == speakers.unsqueeze(-2)).unsqueeze(1)
        # The released intra view removes intra-speaker temporal edges.
        time_links = time_links & (~same_speaker if context == "intra" else same_speaker)
    cross_links = (observed.unsqueeze(-1) & observed.unsqueeze(-2)
                   & ~torch.eye(3, dtype=torch.bool, device=x.device))
    degree = time_links.sum(-1).transpose(1, 2) + cross_links.sum(-1)
    inverse = safe_inverse(degree.to(x.dtype), -0.5)
    scale_t = inverse.transpose(1, 2)
    norm_t = scale_t.unsqueeze(-1) * scale_t.unsqueeze(-2) * time_links
    norm_x = inverse.unsqueeze(-1) * inverse.unsqueeze(-2) * cross_links
    states = x.new_zeros((b, t, 3, h))
    states[real] = x
    for number in range(1, graph.num_K + 1):
        gate = getattr(graph, f"conv{number}").gate
        target_weight, source_weight = gate.weight.split(h, dim=1)
        score_t = F.linear(states, target_weight, gate.bias).squeeze(-1)
        score_s = F.linear(states, source_weight).squeeze(-1)
        temporal_t, temporal_s = score_t.transpose(1, 2), score_s.transpose(1, 2)
        mix_t = torch.tanh(temporal_t.unsqueeze(-1) + temporal_s.unsqueeze(-2)) * norm_t
        mix_x = torch.tanh(score_t.unsqueeze(-1) + score_s.unsqueeze(-2)) * norm_x
        temporal = torch.matmul(mix_t, states.transpose(1, 2)).transpose(1, 2)
        cross = torch.matmul(mix_x, states)
        states = erase_missing(states + temporal + cross, observed)
    return states[real]


def graph_forward(graph, a, v, l, valid, seq_lengths, qmask, context=None):
    """Return graph features in original language/audio/visual concat order."""
    lengths, positions, real, offset, packed_id = packed_layout(seq_lengths, l.device, qmask.shape[0])
    speakers = qmask.transpose(0, 1).argmax(dim=-1)
    if graph.use_speaker:
        l = l + graph.speaker_embeddings(speakers[real])
    if graph.use_position:
        raise ValueError("The released configurations disable positional embeddings")
    nodes = torch.stack((l, a, v), dim=1)
    mask = torch.stack(tuple(valid[name] for name in ("text","audio","visual")), dim=1)
    if graph.use_modal:
        modal_slot = torch.tensor([2,0,1], device=nodes.device)
        nodes = nodes + graph.modal_embeddings(modal_slot)[None, :]
    nodes = erase_missing(nodes, mask)
    x = erase_missing(graph.fc1(nodes), mask)
    low = _low_operator(graph, x, mask, lengths, positions, real, offset, packed_id)
    high = _high_operator(graph, x, mask, speakers, real, context)
    joined = (nodes, low, high) if graph.use_residue else (low, high)
    return torch.cat(joined, dim=-1).flatten(1)
