#!/usr/bin/python3
import sys
import os
import argparse
import math
import datetime
import logging
import numpy as np

import torch
import torch.nn
from katago.train.model_export import ModelWriter, write_metadata
from katago.train.model_pytorch import RMSNormMask

from katago.train import modelconfigs
from katago.train.model_pytorch import Model, ResBlock, NestedBottleneckResBlock, TransformerAttentionBlock, TransformerFFNBlock, NestedBottleneckTransformerBlock
from katago.train.model_pytorch import compute_attn_logit_dataless_bounds
from katago.train.load_model import load_model

# A transformer FFN hidden channel is pruned when no weight touching it exceeds this in
# absolute value. Training with Muon and weight decay can leave channels at exactly zero on
# every side, and such channels never recover, so this only needs to catch exact zeros.
DEAD_FFN_CHANNEL_MAX_ABS = 1e-15
# Pruned FFN widths are multiples of this, or of the largest power of two dividing the original
# width when that is smaller, so that the inference backends' matrix kernels keep tiling them
# evenly. The OpenCL tensor core path needs a multiple of 32 and the CUDA fused FFN a multiple
# of 8, and larger multiples keep the GEMM tiles full.
FFN_CHANNEL_MULTIPLE = 64


def ffn_width_granularity(ffn_dim):
    """The step between allowed pruned widths for an FFN of width ffn_dim."""
    g = 1
    while g < FFN_CHANNEL_MULTIPLE and ffn_dim % (2 * g) == 0:
        g *= 2
    return g


def ffn_blocks_in_export_order(model):
    """(name, block) for every transformer FFN block, in the order the trunk is written."""
    out = []
    for i, block in enumerate(model.blocks):
        if isinstance(block, TransformerFFNBlock):
            out.append((f"blocks.{i}", block))
        elif hasattr(block, "blockstack"):
            for j, sub in enumerate(block.blockstack):
                if isinstance(sub, TransformerFFNBlock):
                    out.append((f"blocks.{i}.blockstack.{j}", sub))
    return out


def choose_ffn_widths(live_counts, ffn_dim, granularity, scratch_factor):
    """Picks the width each FFN block of original width ffn_dim is pruned to. Each block gets the
    smallest width from a chosen set of allowed widths that still holds its live channels. The
    set is chosen to minimize the total width over the blocks, which is the compute spent on
    dead channels, under a memory bound. The inference backends pool scratch buffers by exact
    size and never free them, so every distinct width in use keeps FFN scratch memory
    proportional to that width, and the sum of the distinct widths is held to at most
    scratch_factor * ffn_dim. ffn_dim itself is always in the set, since the block the OpenCL
    tuner keys on is kept at full width. Widths are multiples of granularity. Returns the list
    of widths, one per entry of live_counts."""
    def round_up(c):
        return max(granularity, math.ceil(c / granularity) * granularity)
    # Only widths that some block would exactly fill, plus ffn_dim, need considering: any other
    # allowed width could be lowered to the next such width without changing any block's
    # assignment or raising the sum.
    cands = sorted(set(round_up(c) for c in live_counts) | {ffn_dim})
    num_cands = len(cands)
    units = [w // granularity for w in cands]
    budget = math.floor(scratch_factor * ffn_dim / granularity + 1e-9)
    if budget < units[-1]:
        raise Exception(f"-prune-ffn-scratch-factor {scratch_factor} does not leave room for the full width {ffn_dim}")
    # count_le[j] is the number of blocks whose live channels fit in cands[j].
    count_le = [sum(1 for c in live_counts if c <= w) for w in cands]
    # best[j][b] is the minimal total width for the blocks fitting in cands[j], using a set of
    # allowed widths whose largest is cands[j] and whose sum is at most b units of granularity.
    # prev holds the next smaller set element, for backtracking.
    inf = float("inf")
    best = [[inf] * (budget + 1) for _ in range(num_cands)]
    prev = [[None] * (budget + 1) for _ in range(num_cands)]
    for j in range(num_cands):
        for b in range(units[j], budget + 1):
            best[j][b] = count_le[j] * cands[j]
            for i in range(j):
                if best[i][b - units[j]] < inf:
                    cost = best[i][b - units[j]] + (count_le[j] - count_le[i]) * cands[j]
                    if cost < best[j][b]:
                        best[j][b] = cost
                        prev[j][b] = i
    allowed = []
    j = num_cands - 1
    b = budget
    while j is not None:
        allowed.append(cands[j])
        j, b = prev[j][b], b - units[j]
    allowed.sort()
    return [next(w for w in allowed if w >= c) for c in live_counts]


def prune_dead_ffn_channels(model, scratch_factor):
    """Removes hidden channels of the transformer FFN blocks whose ffn_linear1 row, gate row and
    ffn_linear2 column are all zero (below DEAD_FFN_CHANNEL_MAX_ABS in absolute value), which
    leaves the model's function unchanged. Each block keeps its live channels in their original
    order plus the lowest-index dead channels needed to reach the width chosen for it by
    choose_ffn_widths. The last FFN block is not pruned at all, because the OpenCL tuner sizes
    its FFN tuning from that block and its tuning file is shared with unpruned exports of the
    same architecture. Returns (channels before, channels after, live channels) summed over the
    blocks."""
    blocks = ffn_blocks_in_export_order(model)
    if len(blocks) == 0:
        logging.info("No transformer FFN blocks, nothing to prune")
        return 0, 0, 0
    dead_masks = []
    for name, block in blocks:
        assert not getattr(block, "use_depthwise_conv", False), f"{name}: pruning an FFN with a depthwise conv is not supported"
        w1 = block.ffn_linear1.weight.detach()
        w2 = block.ffn_linear2.weight.detach()
        dead = (w1.abs().amax(dim=1) < DEAD_FFN_CHANNEL_MAX_ABS) & (w2.abs().amax(dim=0) < DEAD_FFN_CHANNEL_MAX_ABS)
        if block.use_swiglu:
            dead &= block.ffn_linear_gate.weight.detach().abs().amax(dim=1) < DEAD_FFN_CHANNEL_MAX_ABS
        dead_masks.append(dead)

    # Widths are chosen per original width, normally a single group.
    widths = [None] * len(blocks)
    widths[-1] = blocks[-1][1].ffn_dim
    for ffn_dim in sorted(set(block.ffn_dim for _, block in blocks)):
        idx = [i for i, (_, block) in enumerate(blocks) if block.ffn_dim == ffn_dim and widths[i] is None]
        if len(idx) == 0:
            continue
        live_counts = [ffn_dim - int(dead_masks[i].sum().item()) for i in idx]
        chosen = choose_ffn_widths(live_counts, ffn_dim, ffn_width_granularity(ffn_dim), scratch_factor)
        for i, w in zip(idx, chosen):
            widths[i] = w

    total_before = total_after = total_live = 0
    for (name, block), dead, num_keep in zip(blocks, dead_masks, widths):
        ffn_dim = block.ffn_dim
        num_live = ffn_dim - int(dead.sum().item())
        total_before += ffn_dim
        total_after += num_keep
        total_live += num_live
        logging.info(f"{name}: FFN channels {ffn_dim} -> {num_keep}, {num_live} live")
        if num_keep == ffn_dim:
            continue
        live_idx = torch.nonzero(~dead).flatten()
        dead_idx = torch.nonzero(dead).flatten()
        keep = torch.sort(torch.cat([live_idx, dead_idx[:num_keep - num_live]])).values
        w1 = block.ffn_linear1.weight.detach()
        w2 = block.ffn_linear2.weight.detach()
        with torch.no_grad():
            block.ffn_linear1.weight = torch.nn.Parameter(w1[keep].clone())
            block.ffn_linear1.out_features = num_keep
            if block.use_swiglu:
                block.ffn_linear_gate.weight = torch.nn.Parameter(block.ffn_linear_gate.weight.detach()[keep].clone())
                block.ffn_linear_gate.out_features = num_keep
            block.ffn_linear2.weight = torch.nn.Parameter(w2[:, keep].clone())
            block.ffn_linear2.in_features = num_keep
        block.ffn_dim = num_keep
        if getattr(block, "fused_swiglu_kernel", False):
            from katago.train.fused_swiglu import is_supported_shape
            block.fused_swiglu_kernel = is_supported_shape(block.c_main, num_keep)
    distinct = sorted(set(widths))
    logging.info(
        f"Pruned dead FFN channels: {total_before} -> {total_after} hidden channels over {len(blocks)} FFN blocks "
        f"({total_live} live), distinct widths {distinct} summing to {sum(distinct)}"
    )
    return total_before, total_after, total_live


@torch.no_grad()
def check_cuda_mma_pv_bound(model, ignore_limit):
    # Match flashAttentionMmaSupportsShape and FMMA_BLOCK_KV in cudaflashmma.cuh.
    # Each unnormalized softmax weight is in [0,1]. Only the sum within a single
    # tile is accumulated in FP16; the running sum across tiles is FP32.
    tile_size = 64
    limit = 60000  # Leave room below FP16's 65504 for rounding in projection and accumulation.
    bounds = []
    for block in model.modules():
        if not isinstance(block, TransformerAttentionBlock):
            continue
        if block.q_head_dim != block.v_head_dim or block.q_head_dim not in (32, 64):
            continue
        if block.num_heads > 65535 or block.num_heads * block.num_kv_heads > 2**31 - 1:
            continue
        # Before RMSNorm's learned scale, each token has L2 norm <= sqrt(C).
        # Fold gamma into each V projection row, then bound its dot product by Cauchy-Schwarz.
        rows = block.v_proj.weight.double() * block.norm1.weight.double()
        max_value = math.sqrt(block.c_main) * torch.linalg.vector_norm(rows, dim=1).max().item()
        bound = tile_size * max_value
        if not math.isfinite(bound):
            raise ValueError(f"Nonfinite PV tile bound for layer {block.name}. Check its V and RMSNorm weights.")
        bounds.append((bound, block.name))

    if bounds:
        worst, name = max(bounds)
        logging.info(f"Data-free CUDA MMA PV tile bound, max over {len(bounds)} layers: {name}={worst:.8g}")
        if worst > limit:
            msg = (f"Layer {name}'s bound of {worst:.8g} exceeds the PV tile limit of {limit} for "
                   f"FP16 CUDA MMA attention. Use -ignore-attn-pv-bound to export anyway.")
            if ignore_limit:
                logging.warning("WARNING (-ignore-attn-pv-bound): " + msg)
            else:
                raise ValueError(msg)


#Command and args-------------------------------------------------------------------

description = """
Export neural net weights to file for KataGo engine.
"""

parser = argparse.ArgumentParser(description=description)
parser.add_argument('-checkpoint', help='Checkpoint to test', required=False)
parser.add_argument('-export-random-initialized-model', help='Instead of loading a checkpoint, export a freshly random-initialized model of the given model config name (e.g. b15c512h8nbttflrs-fson-silu-rsnh)', required=False)
parser.add_argument('-export-dir', help='model file dir to save to', required=True)
parser.add_argument('-model-name', help='name to record in model file', required=True)
parser.add_argument('-filename-prefix', help='filename prefix to save to within dir', required=True)
parser.add_argument('-use-swa', help='Use SWA model', action="store_true", required=False)
parser.add_argument('-export-14-as-15', help='Export model version 14 as 15', action="store_true", required=False)
parser.add_argument('-export-15-or-16-as-17', help='Export model version 15 or 16 as 17', action="store_true", required=False)
parser.add_argument('-attn-logit-bound-limit', help='Refuse to export if the data-free attention logit bound of any layer is above this. For CUDA MMA attention with FP16 accumulation, 65504/sqrt(q head dim) is the scaled logit corresponding to the largest finite raw dot product. The default leaves room below that.', type=float, default=7500.0, required=False)
parser.add_argument('-ignore-attn-logit-bound', help='Export anyway when the attention logit bound limit is exceeded', action="store_true", required=False)
parser.add_argument('-ignore-attn-pv-bound', help='Export anyway when a finite CUDA FP16 attention PV tile bound exceeds the limit', action="store_true")
parser.add_argument('-prune-dead-ffn-channels', help='Leave out transformer FFN hidden channels whose weights are all zero, to improve performance', action="store_true", required=False)
parser.add_argument('-prune-ffn-scratch-factor', help='With -prune-dead-ffn-channels, the sum of the distinct FFN widths in use may be at most this multiple of the original width. Inference backends keep scratch memory for each distinct width, so this bounds the growth of that memory (default 2.0)', type=float, default=2.0, required=False)
args = vars(parser.parse_args())


def main(args):
    checkpoint_file = args["checkpoint"]
    export_random_initialized_model = args["export_random_initialized_model"]
    export_dir = args["export_dir"]
    model_name = args["model_name"]
    filename_prefix = args["filename_prefix"]
    use_swa = args["use_swa"]
    export_14_as_15 = args["export_14_as_15"]
    export_15_or_16_as_17 = args["export_15_or_16_as_17"]

    if (checkpoint_file is None) == (export_random_initialized_model is None):
        raise Exception("Exactly one of -checkpoint or -export-random-initialized-model must be specified")
    if export_random_initialized_model is not None and use_swa:
        raise Exception("-use-swa cannot be used with -export-random-initialized-model")

    os.makedirs(export_dir,exist_ok=True)

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(stream=sys.stdout),
            logging.FileHandler(export_dir + "/log.txt"),
        ],
    )
    np.set_printoptions(linewidth=150)

    logging.info(str(sys.argv))

    # LOAD MODEL ---------------------------------------------------------------------
    if export_random_initialized_model is not None:
        if export_random_initialized_model not in modelconfigs.config_of_name:
            raise Exception(f"Unknown model config name: {export_random_initialized_model}")
        model_config = modelconfigs.config_of_name[export_random_initialized_model]
        logging.info(f"Exporting freshly random-initialized model with config: {export_random_initialized_model}")
        logging.info(str(model_config))
        model = Model(model_config, pos_len=19)
        model.initialize()
        model.to("cpu")
        swa_model = None
        other_state_dict = {}
    else:
        model, swa_model, other_state_dict = load_model(checkpoint_file, use_swa, device="cpu", verbose=True)
    model_config = model.config

    # ATTN LOGIT BOUND GUARD -------------------------------------------------------
    # The CUDA MMA attention path with FP16 accumulation forms the raw QK dot product before
    # scaling. The norm bound also covers partial sums, since sum(abs(q_i * k_i)) <= ||q|| ||k||.
    # The largest representable raw sum corresponds to a scaled logit of
    # 65504/sqrt(q head dim), which is about 11600 for head dim 32 and 8200 for head dim 64.
    # Other backends mask off-board keys by adding -3e4, so logits must also stay well below 3e4.
    # See compute_attn_logit_dataless_bounds for the derivation and its tightness.
    model_to_export = swa_model if swa_model is not None else model

    if args["prune_dead_ffn_channels"]:
        prune_dead_ffn_channels(model_to_export, args["prune_ffn_scratch_factor"])

    attn_logit_bounds = compute_attn_logit_dataless_bounds(model_to_export)
    if len(attn_logit_bounds) > 0:
        top = sorted(attn_logit_bounds.items(), key=lambda kv: -kv[1])[:5]
        logging.info(
            f"Data-free attention logit bound, max over {len(attn_logit_bounds)} layers: "
            + ", ".join(f"{n}={v:.0f}" for n, v in top)
        )
        worst_name, worst = top[0]
        if worst > args["attn_logit_bound_limit"]:
            msg = (
                f"Attention logit bound of layer {worst_name} is {worst:.0f}, exceeding the export limit "
                f"{args['attn_logit_bound_limit']:.0f}. In CUDA MMA attention with FP16 accumulation, the raw "
                f"dot product reaches the FP16 limit at scaled logit magnitudes of about 11600 for head dim 32 "
                f"and 8200 for head dim 64. Backends using a -3e4 mask also need logits well below 3e4. "
                f"This bound is computed from the weights alone and is usually several times larger than the "
                f"logits that occur in practice. train.py -attn-logit-penalty-cap penalizes the logits that "
                f"occur in practice, so it lowers this bound only indirectly. "
                f"Use -ignore-attn-logit-bound to export anyway."
            )
            if args["ignore_attn_logit_bound"]:
                logging.warning("WARNING (-ignore-attn-logit-bound): " + msg)
            else:
                raise Exception(msg)

    check_cuda_mma_pv_bound(model_to_export, args["ignore_attn_pv_bound"])

    # WRITING MODEL ----------------------------------------------------------------
    extension = ".bin"
    mode = "wb"
    f = open(export_dir + "/" + filename_prefix + extension, mode)
    writer = ModelWriter(f)
    writeln = writer.writeln
    write_weights = writer.write_weights
    write_transformer_norm = writer.write_transformer_norm
    write_matmul = writer.write_matmul
    write_matbias = writer.write_matbias
    write_activation = writer.write_activation
    write_conv_weight = writer.write_conv_weight

    # Ignore what's in the config if less than 11 since a lot of testing models
    # are on old version but actually have various new architectures.
    version = max(model_config["version"],11)
    true_version = version
    # Hack to be able to export version 14 as version 15
    if version == 14 and export_14_as_15:
        version = 15
    elif export_14_as_15:
        raise Exception("export_14_as_15 specified but version was " + str(version))

    # Configs that use rmsnorm for trunk tip that claim version 15 or 16 automatically get upgraded
    # to version 17. Version 17 is a model format change that supports a strict superset of version 15 and 16,
    # representing q value predictions by outputting the expected policy outputs (2 or 4), having a few more
    # slots for unused params to allow for flexibility without future version bumps
    # Version 15 and/or 16 was used to train some experimental transformer with trunk tip rmsnorm
    # that we want to still be able to export and run, so we autoupgrade to version 17 for exporting them.
    if (version == 15 or version == 16) and export_15_or_16_as_17:
        version = 17
    elif export_15_or_16_as_17:
        raise Exception("export_15_or_16_as_17 specified but version was " + str(version))
    elif version == 15 or version == 16:
        if model.trunk_final_rmsnorm:
            logging.warn("Autoupgrading v15 or v16 model to v17 due to trunk rmsnorm")
            version = 17
        elif model_config.get("always_compute_pass_alive_under_suicide_rules"):
            logging.warn("Autoupgrading v15 or v16 model to v17 due to always_compute_pass_alive_under_suicide_rules")
            version = 17
        elif model_config.get("exclude_territory_adjacent_to_atari"):
            logging.warn("Autoupgrading v15 or v16 model to v17 due to exclude_territory_adjacent_to_atari")
            version = 17

    if model_config.get("always_compute_pass_alive_under_suicide_rules") and version < 17:
        raise Exception(
            "always_compute_pass_alive_under_suicide_rules is set but model would be exported as version "
            + str(version) + " < 17, which can technically represent it but we're not outputting in practice"
        )
    if model_config.get("exclude_territory_adjacent_to_atari") and version < 17:
        raise Exception(
            "exclude_territory_adjacent_to_atari is set but model would be exported as version "
            + str(version) + " < 17, which can technically represent it but we're not outputting in practice"
        )

    writeln(model_name)
    writeln(version)
    writeln(modelconfigs.get_num_bin_input_features(model_config))
    writeln(modelconfigs.get_num_global_input_features(model_config))

    writer.write_output_scales(model, explicit=version > 12)

    if version >= 15:
        if model.metadata_encoder is not None:
            writeln(model.metadata_encoder.meta_encoder_version)
        else:
            writeln(0)

        # preferPassAliveUnderSuicideRules: 1 if the model expects pass-alive area input features
        # to be computed as if multi-stone suicide were always legal, regardless of the actual
        # suicide rule. Only version 17+ engines parse nonzero values here (checked above).
        if model_config.get("always_compute_pass_alive_under_suicide_rules"):
            writeln(1)
        else:
            writeln(0)
        # preferExcludeTerritoryAdjacentToAtari: 1 if the model expects territory scoring with
        # TaxRule NONE to exclude empty points adjacent to chains in atari (rules version 3),
        # both for adjudication and for its territory input features.
        if model_config.get("exclude_territory_adjacent_to_atari"):
            writeln(1)
        else:
            writeln(0)
        # Write some dummy placeholders for future features
        writeln(0)
        writeln(0)
        writeln(0)
        writeln(0)
        writeln(0)


    def write_transformer_attention_block(name,block):
        assert not getattr(block, 'use_qk_norm', False), \
            f"{name}: QK normalization is not yet supported for export"
        assert not getattr(block, 'use_gab', False), \
            f"{name}: GAB attention bias is not yet supported for export"
        assert not getattr(block, 'use_tab', False), \
            f"{name}: TAB attention bias is not yet supported for export"
        assert not getattr(block, 'inline_registers', False), \
            f"{name}: Inline registers are not yet supported for export"
        assert getattr(block, 'num_rw_registers', 0) == 0, \
            f"{name}: RW registers are not yet supported for export"

        writeln("transformer_attention_block")
        writeln(name)
        writeln(block.num_heads)
        writeln(block.num_kv_heads)
        writeln(block.q_head_dim)
        writeln(block.v_head_dim)
        writeln(1 if block.use_rope else 0)
        writeln(1 if block.learnable_rope else 0)

        write_transformer_norm(name+".norm1", block.norm1)
        write_matmul(name+".q_proj", block.q_proj.weight)
        write_matmul(name+".k_proj", block.k_proj.weight)
        write_matmul(name+".v_proj", block.v_proj.weight)
        write_matmul(name+".out_proj", block.out_proj.weight)

        if block.use_rope:
            if block.learnable_rope:
                # rope_freqs: (num_kv_heads, q_head_dim//2, 2)
                writeln(name+".rope_freqs")
                freqs = block.rope_freqs.detach()
                writeln(freqs.shape[0])  # num_kv_heads
                writeln(freqs.shape[1])  # num_pairs
                writeln(freqs.shape[2])  # 2 (omega_x, omega_y)
                write_weights(freqs)
            else:
                # Non-learnable: write theta so C++ can recompute
                writeln(name+".rope_theta")
                writeln(block.rope_theta)

    def write_transformer_ffn_block(name,block):
        assert not getattr(block, 'use_depthwise_conv', False), \
            f"{name}: FFN depthwise conv is not yet supported for export"
        assert not getattr(block, 'inline_registers', False), \
            f"{name}: Inline registers are not yet supported for export"
        assert getattr(block, 'num_rw_registers', 0) == 0, \
            f"{name}: RW registers are not yet supported for export"

        writeln("transformer_ffn_block")
        writeln(name)
        writeln(block.c_main)
        writeln(block.ffn_dim)
        writeln(1 if block.use_swiglu else 0)

        write_transformer_norm(name+".norm", block.norm)
        write_matmul(name+".ffn_linear1", block.ffn_linear1.weight)
        if block.use_swiglu:
            write_matmul(name+".ffn_linear_gate", block.ffn_linear_gate.weight)
        write_matmul(name+".ffn_linear2", block.ffn_linear2.weight)

    def write_block(name,block):
        if isinstance(block,ResBlock):
            writer.write_res_block(name, block)
        elif isinstance(block,NestedBottleneckResBlock):
            assert block.internal_length == len(block.blockstack)
            writer.write_nested_block(name, block, write_block)
        elif isinstance(block,TransformerAttentionBlock):
            write_transformer_attention_block(name, block)
        elif isinstance(block,TransformerFFNBlock):
            write_transformer_ffn_block(name, block)
        elif isinstance(block,NestedBottleneckTransformerBlock):
            assert len(block.blockstack) == 2 * block.internal_length
            writer.write_nested_block(name, block, write_block)
        else:
            assert False, f"This kind of block is not supported for export right now: {type(block)}"

    def write_policy_head(name,policyhead):
        num_outputs = None
        if version >= 17:
            channels = policyhead.conv2p.weight.shape[0]
            assert channels in (6, 8)
            num_outputs = 2 if channels == 6 else 4
        writer.write_policy_layers(name, policyhead, num_outputs=num_outputs)

        # Write the this-move prediction and the optimistic policy prediction
        if version <= 11:
            assert policyhead.conv2p.weight.shape[0] == 4
            write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0],), dim=0))
            assert policyhead.linear_pass.weight.shape[0] == 4
            write_matmul(name+".linear_pass", torch.stack((policyhead.linear_pass.weight[0],), dim=0))
            assert policyhead.linear_pass.bias is None
        elif version <= 14:
            assert policyhead.conv2p.weight.shape[0] == 6
            write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5]), dim=0))
            assert policyhead.linear_pass.weight.shape[0] == 6
            write_matmul(name+".linear_pass", torch.stack((policyhead.linear_pass.weight[0], policyhead.linear_pass.weight[5]), dim=0))
            assert policyhead.linear_pass.bias is None
        elif version == 15 and true_version == 14:
            assert policyhead.conv2p.weight.shape[0] == 6
            write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5]), dim=0))
            assert policyhead.linear_pass.weight.shape[0] == 6
            linear_pass_stack = [policyhead.linear_pass.weight[0], policyhead.linear_pass.weight[5]]
            c_p1 = int(policyhead.linear_g.weight.shape[0])
            for _ in range(c_p1-2):
                linear_pass_stack.append(torch.zeros_like(linear_pass_stack[0]))
            write_matmul(name+".linear_pass", torch.stack(linear_pass_stack, dim=0))
            assert policyhead.linear_pass.bias is None
            write_matbias(name+".linear_pass_bias", torch.tensor([0.0]*c_p1,dtype=torch.float32,device="cpu"))
            write_activation(name+".act_pass", torch.nn.Identity())
            write_matmul(name+".linear_pass2", torch.tensor([[1.0,0.0]+[0.0]*(c_p1-2),[0.0,1.0]+[0.0]*(c_p1-2)],dtype=torch.float32,device="cpu"))
        elif version <= 15 or policyhead.conv2p.weight.shape[0] == 6:
            assert policyhead.conv2p.weight.shape[0] == 6
            write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5]), dim=0))
            write_matmul(name+".linear_pass", policyhead.linear_pass.weight)
            write_matbias(name+".linear_pass_bias", policyhead.linear_pass.bias)
            write_activation(name+".act_pass", policyhead.act_pass)
            assert policyhead.linear_pass2.weight.shape[0] == 6
            write_matmul(name+".linear_pass2", torch.stack((policyhead.linear_pass2.weight[0], policyhead.linear_pass2.weight[5]), dim=0))
            assert policyhead.linear_pass2.bias is None
        else:
            assert policyhead.conv2p.weight.shape[0] == 8
            write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5], policyhead.conv2p.weight[6], policyhead.conv2p.weight[7]), dim=0))
            write_matmul(name+".linear_pass", policyhead.linear_pass.weight)
            write_matbias(name+".linear_pass_bias", policyhead.linear_pass.bias)
            write_activation(name+".act_pass", policyhead.act_pass)
            assert policyhead.linear_pass2.weight.shape[0] == 8
            write_matmul(name+".linear_pass2", torch.stack((policyhead.linear_pass2.weight[0], policyhead.linear_pass2.weight[5], policyhead.linear_pass2.weight[6], policyhead.linear_pass2.weight[7]), dim=0))
            assert policyhead.linear_pass2.bias is None

        assert policyhead.conv2p.bias is None


    def write_model(model):
        norm_kind = None
        if version >= 15:
            norm_kind = 0
            if model.trunk_final_rmsnorm:
                assert isinstance(model.norm_trunkfinal, RMSNormMask)
                assert model.norm_trunkfinal.cgroup_size is None, "Grouped spatial RMSNorm is not supported for export"
                assert version >= 17
                norm_kind = 1  # RMSNormLayerDesc records whether the norm is spatial.
        if model.metadata_encoder is not None:
            assert version >= 15
        writer.write_trunk(model, write_block, norm_kind=norm_kind, metadata_encoder=model.metadata_encoder)
        write_policy_head("model.policy_head",model.policy_head)
        writer.write_value_head("model.value_head", model.value_head, has_options=version >= 17)

    if swa_model is not None:
        logging.info("Writing SWA model")
        write_model(swa_model)
    else:
        logging.info("Writing model")
        write_model(model)
    f.close()

    write_metadata(export_dir, other_state_dict)

    logging.info("Exported at: ")
    logging.info(str(datetime.datetime.utcnow()) + " UTC")

    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main(args)
