"""Nested transformer blocks with coordinates for each game's board geometry.

Adapted from KataGo and HZY's KataGo_Transformer. See transformer.LICENSE.
"""
import math

import torch
from torch.nn import functional as F

from katago.train.model_pytorch import NormActConv


class MPSAttention(torch.autograd.Function):
    """Use MPS attention forward and recompute FP32 probabilities for backward."""
    @staticmethod
    def forward(ctx, q, k, v, mask):
        ctx.save_for_backward(q, k, v, mask)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, mask = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5
        qf, kf, vf = q.float(), k.float(), v.float()
        scores = (qf @ kf.transpose(-2, -1)) * scale
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask.float()
        probabilities = torch.softmax(scores, dim=-1)
        grad = grad.float()
        dv = probabilities.transpose(-2, -1) @ grad
        dp = grad @ vf.transpose(-2, -1)
        ds = probabilities * (dp - (dp * probabilities).sum(dim=-1, keepdim=True))
        dq = (ds @ kf) * scale
        dk = (ds.transpose(-2, -1) @ qf) * scale
        dm = ds.sum_to_size(mask.shape).to(mask.dtype) if ctx.needs_input_grad[3] else None
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dm


def scaled_dot_product_attention(q, k, v, attn_mask):
    # Recomputing probabilities pays off for longer board sequences.
    if q.device.type == "mps" and q.shape[-2] >= 128 and torch.is_grad_enabled():
        # The tiled kernel accepts a shared key mask. Additive graph
        # biases need their own gradient and use the dense calculation.
        if (q.dtype == k.dtype == v.dtype == torch.bfloat16
                and q.ndim == 4 and q.shape == k.shape == v.shape and q.shape[-1] == 32
                and attn_mask.dtype == torch.bool and attn_mask.shape == (q.shape[0], 1, 1, q.shape[2])):
            import mps_attention
            if mps_attention.available(q.shape[2], q.shape[1]):
                return mps_attention.TiledAttention.apply(q, k, v, attn_mask)
        return MPSAttention.apply(q, k, v, attn_mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


class PlanarGeometry(torch.nn.Module):
    """Share the board coordinates and token order across the stem, blocks and heads."""
    def __init__(self, pos_len, pack_y):
        super().__init__()
        self.pos_len = pos_len
        positions = torch.arange(pos_len * pos_len)
        x, y = positions % pos_len, positions // pos_len
        self.register_buffer("xy", torch.stack((x, y), dim=1).float(), persistent=False)
        self.register_buffer("indices", positions, persistent=False)
        self.register_buffer("reverse", None, persistent=False)
        self.register_buffer("packed_xy", None, persistent=False)
        if pack_y:
            self.select_points(positions[x + y < pos_len])

    def select_points(self, indices):
        indices = indices.to(self.xy.device)
        self.indices = indices
        self.packed_xy = self.xy[indices]
        self.reverse = indices.new_full((len(self.xy),), len(indices))
        self.reverse[indices] = torch.arange(len(indices), device=indices.device)

    def pack(self, value):
        return value.flatten(2).index_select(2, self.indices).unsqueeze(2)

    def unpack(self, outputs):
        return unpack_heads(outputs, self.reverse, self.pos_len, self.pos_len)


def unpack_heads(outputs, reverse, height, width):
    def restore(value, fill=0.0):
        value = value.flatten(2)
        batch, channels, _ = value.shape
        value = torch.cat((value, value.new_full((batch, channels, 1), fill)), dim=2)
        if reverse.ndim == 1:
            value = value.index_select(2, reverse)
        else:
            value = value.gather(2, reverse[:, None, :].expand(-1, channels, -1))
        return value.reshape(batch, channels, height, width)

    restored = []
    for head in outputs:
        policy = torch.cat((restore(head[0][:, :, :-1], -5000.0).flatten(2), head[0][:, :, -1:]), dim=2)
        restored.append((policy, *head[1:4], *(restore(value) for value in head[4:8]), head[8]))
    return tuple(restored)


def rotary(x, cos, sin):
    """Rotate channel pairs, retaining the projection dtype under autocast."""
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    x0, x1 = pairs.unbind(dim=-1)
    cos = cos.unsqueeze(0).to(dtype=x.dtype)
    sin = sin.unsqueeze(0).to(dtype=x.dtype)
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    return out.reshape_as(x)


class AttentionBase(torch.nn.Module):
    def __init__(self, name, c_main, config):
        super().__init__()
        self.name = name
        self.num_heads = config["transformer_heads"]
        self.num_kv_heads = self.num_heads
        self.q_head_dim = c_main // self.num_heads
        self.v_head_dim = self.q_head_dim

    def init_projections(self, c_main):
        self.q_proj = torch.nn.Linear(c_main, c_main, bias=False)
        self.k_proj = torch.nn.Linear(c_main, c_main, bias=False)
        self.v_proj = torch.nn.Linear(c_main, c_main, bias=False)
        self.out_proj = torch.nn.Linear(c_main, c_main, bias=False)

    def project_qkv(self, x):
        b, s, _ = x.shape
        q, k, v = F.linear(self.norm1(x), torch.cat([
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
        ])).chunk(3, dim=-1)
        return [t.reshape(b, s, self.num_heads, self.q_head_dim) for t in (q, k, v)]

    def add_reg_dict(self, groups):
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            groups["normal_attn"].append(projection.weight)
        groups["noreg"].append(self.norm1.weight)


class Attention(AttentionBase):
    def __init__(self, name, c_main, config):
        super().__init__(name, c_main, config)
        self.init_projections(c_main)
        shape = (self.num_heads, self.q_head_dim // 2, 2)
        freqs = torch.exp(torch.empty(shape).uniform_(math.log(1.0 / 50.0), math.log(1.0)))
        freqs = freqs * (torch.randint(0, 2, shape) * 2 - 1).float()
        self.rope_freqs = torch.nn.Parameter(freqs)
        self.norm1 = torch.nn.RMSNorm(c_main, eps=1e-6)

    def add_reg_dict(self, groups):
        groups["noreg"].append(self.rope_freqs)
        super().add_reg_dict(groups)

    def forward(self, x, mask, xy):
        b, s, _ = x.shape
        h, d = self.num_heads, self.q_head_dim
        q, k, v = self.project_qkv(x)
        angles = xy[:, 0, None, None] * self.rope_freqs[:, :, 0] + xy[:, 1, None, None] * self.rope_freqs[:, :, 1]
        cos, sin = torch.cos(angles), torch.sin(angles)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        out = scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :].bool())
        return self.out_proj(out.transpose(1, 2).reshape(b, s, h * d))


class FeedForward(torch.nn.Module):
    def __init__(self, name, c_main, config):
        super().__init__()
        self.name = name
        self.c_main = c_main
        self.ffn_dim = config["transformer_ffn_channels"]
        self.ffn_linear1 = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
        self.ffn_linear_gate = torch.nn.Linear(c_main, self.ffn_dim, bias=False)
        self.ffn_act = torch.nn.SiLU()
        self.ffn_linear2 = torch.nn.Linear(self.ffn_dim, c_main, bias=False)
        self.norm = torch.nn.RMSNorm(c_main, eps=1e-6)

    def add_reg_dict(self, groups):
        for projection in (self.ffn_linear1, self.ffn_linear_gate, self.ffn_linear2):
            groups["normal"].append(projection.weight)
        groups["noreg"].append(self.norm.weight)

    def forward(self, x):
        weights = torch.cat([self.ffn_linear1.weight, self.ffn_linear_gate.weight])
        value, gate = F.linear(self.norm(x), weights).split(self.ffn_dim, dim=-1)
        return self.ffn_linear2(self.ffn_act(value) * gate)


class NestedBlockBase(torch.nn.Module):
    def __init__(self, name, config, geometry, activation, internal_length=2):
        super().__init__()
        self.name = name
        self.geometry = geometry
        self.norm_kind = config["norm_kind"]
        self.internal_length = internal_length
        c_main, c_mid = config["trunk_num_channels"], config["mid_num_channels"]
        self.normactconvp = NormActConv(name + ".normactconvp", c_main, c_mid, None, config, activation, kernel_size=1, fixup_use_gamma=False)
        self.blockstack = torch.nn.ModuleList()
        for i in range(internal_length):
            self.blockstack.append(self.attention_type(name + ".blockstack.attn" + str(i + 1), c_mid, config))
            self.blockstack.append(FeedForward(name + ".blockstack.ffn" + str(i + 1), c_mid, config))
        self.normactconvq = NormActConv(name + ".normactconvq", c_mid, c_main, None, config, activation, kernel_size=1, fixup_use_gamma=True)

    def initialize(self, fixup_scale):
        if self.norm_kind == "fixup":
            self.normactconvp.initialize(scale=math.pow(fixup_scale, 1.0 / (1.0 + self.internal_length)))
            self.normactconvq.initialize(scale=0.0)
        else:
            self.normactconvp.initialize(scale=1.0, norm_scale=fixup_scale)
            self.normactconvq.initialize(scale=1.0, norm_scale=1.0 / math.sqrt(self.internal_length + 1.0))

    def add_reg_dict(self, groups):
        groups = dict(groups, normal_attn=groups.get("normal_attn", groups["normal"]))
        self.normactconvp.add_reg_dict(groups)
        for block in self.blockstack:
            block.add_reg_dict(groups)
        self.normactconvq.add_reg_dict(groups)

    def set_brenorm_params(self, renorm_avg_momentum, rmax, dmax):
        pass

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        pass

    def apply_blocks(self, seq, token_mask, *geometry):
        for i in range(0, len(self.blockstack), 2):
            attn, ffn = self.blockstack[i:i+2]
            seq = seq + attn(seq, token_mask, *geometry)
            seq = seq + ffn(seq)
        return seq


class NestedBlock(NestedBlockBase):
    attention_type = Attention

    @property
    def packed(self):
        return self.geometry.reverse is not None

    @property
    def indices(self):
        return self.geometry.indices

    @property
    def xy(self):
        return self.geometry.xy

    def forward(self, x, mask, mask_sum_hw, mask_sum, extra_outputs):
        out = self.normactconvp(x, mask, mask_sum_hw, mask_sum, extra_outputs)
        b, c, height, width = out.shape
        seq = out.flatten(2).transpose(1, 2)
        token_mask = mask.flatten(1)
        # Standalone blocks may receive a dense board. The full model packs once at the stem.
        gather = self.packed and height != 1
        if gather:
            seq = seq[:, self.indices]
            token_mask = token_mask[:, self.indices]
        seq = self.apply_blocks(seq, token_mask, self.geometry.packed_xy if self.packed else self.xy)
        seq = seq * token_mask.unsqueeze(-1)
        if gather:
            seq = seq.new_zeros(b, height * width, c).index_copy(1, self.indices, seq)
        out = seq.transpose(1, 2).reshape(b, c, height, width)
        return self.normactconvq(out, mask, mask_sum_hw, mask_sum, extra_outputs)
