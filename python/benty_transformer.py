"""Packed Bent-Y attention with symmetry-invariant graph relations."""

from collections import deque
from functools import lru_cache

import torch
from torch.nn import functional as F

from benty import build_topology
from transformer import AttentionBase, NestedBlockBase, scaled_dot_product_attention, unpack_heads


@lru_cache(maxsize=None)
def graph_geometry(pos_len):
    topologies = [build_topology(size) for size in range(7, pos_len + 1, 6)]
    num_tokens = len(topologies[-1].playable)
    gather = torch.zeros(len(topologies), num_tokens, dtype=torch.long)
    reverse = torch.full((len(topologies), pos_len * pos_len), num_tokens, dtype=torch.long)
    features = torch.zeros(len(topologies), num_tokens, num_tokens, 10)
    counts = torch.tensor([len(topology.playable) for topology in topologies])
    for shape, topology in enumerate(topologies):
        points = topology.playable
        compact = {point: index for index, point in enumerate(points)}
        distances = []
        for start in points:
            distance = {start: 0}
            pending = deque([start])
            while pending:
                point = pending.popleft()
                for neighbor in topology.neighbors[point]:
                    if neighbor not in distance:
                        distance[neighbor] = distance[point] + 1
                        pending.append(neighbor)
            distances.append([distance[point] for point in points])
        corners = [next(point for point in points if topology.side_masks[point] == side)
                   for side in (5, 3, 6)]
        corner_distances = [distances[compact[point]] for point in corners]
        diameter = corner_distances[0][compact[corners[1]]]
        for query, point in enumerate(points):
            y, x = divmod(point, topology.tensor_len)
            canvas_point = y * pos_len + x
            gather[shape, query] = canvas_point
            reverse[shape, canvas_point] = query
            for key in range(len(points)):
                distance = distances[query][key]
                pairs = sorted((values[query], values[key]) for values in corner_distances)
                features[shape, query, key] = torch.tensor([
                    1.0 / (1.0 + distance), float(distance == 0),
                    float(distance == 1), float(distance == 2),
                    *(value / diameter for pair in pairs for value in pair),
                ])
    return gather, reverse, features, counts


class GraphPacking(torch.nn.Module):
    """Pack the pointwise network once and restore its spatial output heads."""
    def __init__(self, pos_len):
        super().__init__()
        gather, reverse, features, counts = graph_geometry(pos_len)
        for key, value in (("gather", gather), ("reverse", reverse), ("features", features), ("counts", counts)):
            self.register_buffer(key, value, persistent=False)
        self.register_buffer("token_positions", torch.arange(gather.shape[1]), persistent=False)

    def pack(self, spatial):
        batch, channels, _, _ = spatial.shape
        mask_sum = spatial[:, 0].sum(dim=(1, 2))
        shape = (mask_sum[:, None] == self.counts[None, :]).long().argmax(dim=1)
        indices = self.gather[shape]
        token_mask = self.token_positions[None, :] < self.counts[shape, None]
        packed = spatial.flatten(2).gather(2, indices[:, None, :].expand(-1, channels, -1))
        return (packed * token_mask[:, None, :]).unsqueeze(2), shape

    def unpack(self, outputs, shape, spatial_size):
        return unpack_heads(outputs, self.reverse[shape], *spatial_size)


class GraphAttention(AttentionBase):
    def __init__(self, name, c_main, config):
        super().__init__(name, c_main, config)
        self.norm1 = torch.nn.RMSNorm(c_main, eps=1e-6)
        self.init_projections(c_main)
        self.graph_bias_input = torch.nn.Linear(10, 16, bias=False)
        self.graph_bias_output = torch.nn.Linear(16, self.num_heads, bias=False)

    def add_reg_dict(self, groups):
        super().add_reg_dict(groups)
        groups["normal_attn"].extend((self.graph_bias_input.weight, self.graph_bias_output.weight))

    def forward(self, x, token_mask, features, shape):
        batch, tokens, channels = x.shape
        q, k, v = [value.transpose(1, 2) for value in self.project_qkv(x)]
        bias = self.graph_bias_output(F.silu(self.graph_bias_input(features)))
        bias = bias.permute(0, 3, 1, 2)[shape]
        bias = bias.masked_fill(~token_mask[:, None, None, :], float("-inf"))
        out = scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out_proj(out.transpose(1, 2).reshape(batch, tokens, channels))


class GraphNestedBlock(NestedBlockBase):
    attention_type = GraphAttention

    @property
    def features(self):
        return self.geometry.features

    @property
    def counts(self):
        return self.geometry.counts

    def forward(self, x, mask, mask_sum_hw, mask_sum, extra_outputs, shape=None):
        out = self.normactconvp(x, mask, mask_sum_hw, mask_sum, extra_outputs)
        if shape is None:
            shape = (mask_sum_hw.reshape(-1, 1) == self.counts[None, :]).long().argmax(dim=1)
        seq = out.squeeze(2).transpose(1, 2)
        token_mask = mask.flatten(1).bool()
        seq = self.apply_blocks(seq, token_mask, self.features, shape)
        out = seq.transpose(1, 2).unsqueeze(2)
        return self.normactconvq(out, mask, mask_sum_hw, mask_sum, extra_outputs)
