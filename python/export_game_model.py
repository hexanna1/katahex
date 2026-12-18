#!/usr/bin/python3
import sys
import os
import argparse
import datetime
import logging

import torch
from katago.train.model_export import ModelWriter, write_metadata

from katago.train import modelconfigs
from katago.train.model_pytorch import NestedBottleneckResBlock, ResBlock
from transformer import AttentionBase, FeedForward, NestedBlockBase
from load_model import load_model

#Command and args-------------------------------------------------------------------

description = """
Export neural net weights to file for KataGo engine.
"""

parser = argparse.ArgumentParser(description=description)
parser.add_argument('-checkpoint', help='Checkpoint to test', required=True)
parser.add_argument('-export-dir', help='model file dir to save to', required=True)
parser.add_argument('-model-name', help='name to record in model file', required=True)
parser.add_argument('-filename-prefix', help='filename prefix to save to within dir', required=True)
parser.add_argument('-use-swa', help='Use SWA model', action="store_true", required=False)


def export_model(model, swa_model, other_state_dict, args):
    export_dir = args["export_dir"]
    model_name = args["model_name"]
    filename_prefix = args["filename_prefix"]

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
    logging.info(str(sys.argv))

    if swa_model is not None:
        model = swa_model
        logging.info("Writing SWA model")
    else:
        logging.info("Writing model")

    # Spatial normalization is encoded by the native trunk descriptor.
    spatial_rmsnorm = model.trunk_final_rmsnorm and model.norm_trunkfinal.spatial

    def write_attention(name, block):
        graph_attention = hasattr(block, "graph_bias_input")
        writer.writeln("transformer_graph_attention_block" if graph_attention else "transformer_attention_block")
        writer.writeln(name)
        for value in [block.num_heads, block.num_kv_heads, block.q_head_dim, block.v_head_dim,
                      0 if graph_attention else 1, 0 if graph_attention else 1]:
            writer.writeln(value)
        writer.write_transformer_norm(name+".norm1", block.norm1)
        for key in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            writer.write_matmul(name+"."+key, getattr(block, key).weight)
        if graph_attention:
            writer.write_matmul(name+".graph_bias_input", block.graph_bias_input.weight)
            writer.write_matmul(name+".graph_bias_output", block.graph_bias_output.weight)
        else:
            writer.writeln(name+".rope_freqs")
            for value in block.rope_freqs.shape:
                writer.writeln(value)
            writer.write_weights(block.rope_freqs)

    def write_ffn(name, block):
        writer.writeln("transformer_ffn_block")
        writer.writeln(name)
        for value in [block.c_main, block.ffn_dim, 1]:
            writer.writeln(value)
        writer.write_transformer_norm(name+".norm", block.norm)
        for key in ["ffn_linear1", "ffn_linear_gate", "ffn_linear2"]:
            writer.write_matmul(name+"."+key, getattr(block, key).weight)

    def write_block(name, block):
        if isinstance(block, AttentionBase):
            write_attention(name, block)
        elif isinstance(block, FeedForward):
            write_ffn(name, block)
        elif isinstance(block, ResBlock):
            writer.write_res_block(name, block)
        elif isinstance(block, (NestedBottleneckResBlock, NestedBlockBase)):
            writer.write_nested_block(name, block, write_block)
        else:
            raise TypeError(f"Unsupported block: {type(block)}")

    def write_policy_head(name, policyhead):
        writer.write_policy_layers(name, policyhead, num_outputs=2 if spatial_rmsnorm else None)
        # Write the native policy output channels.
        if spatial_rmsnorm:
            regular = policyhead.conv2p.weight[0]
            writer.write_conv_weight(name+".conv2p", torch.stack((regular, regular), dim=0))
            # Factor the linear pass prediction through the policy head's hidden width.
            pass_projection = torch.zeros_like(policyhead.linear_g.weight)
            pass_projection[0] = policyhead.linear_pass.weight[0]
            pass_readout = pass_projection.new_zeros((2, pass_projection.shape[0]))
            pass_readout[:,0] = 1.0
            writer.write_matmul(name+".linear_pass", pass_projection)
            writer.write_matbias(name+".linear_pass_bias", pass_projection.new_zeros(pass_projection.shape[0]))
            writer.write_activation(name+".act_pass", torch.nn.Identity())
            writer.write_matmul(name+".linear_pass2", pass_readout)
        else:
            writer.write_conv_weight(name+".conv2p", policyhead.conv2p.weight[:1])
            writer.write_matmul(name+".linear_pass", policyhead.linear_pass.weight[:1])
        assert policyhead.linear_pass.bias is None
        assert policyhead.conv2p.bias is None

    with open(os.path.join(export_dir, filename_prefix + ".bin"), "wb") as f:
        writer = ModelWriter(f)
        writer.writeln(model_name)
        writer.writeln(17 if spatial_rmsnorm else 11)
        writer.writeln(modelconfigs.get_num_bin_input_features(model.config))
        writer.writeln(modelconfigs.get_num_global_input_features(model.config))
        writer.write_output_scales(model, explicit=spatial_rmsnorm)
        if spatial_rmsnorm:
            for _ in range(8):
                writer.writeln(0)
        writer.write_trunk(model, write_block, norm_kind=1 if spatial_rmsnorm else None)
        write_policy_head("model.policy_head", model.policy_head)
        writer.write_value_head("model.value_head", model.value_head, has_options=spatial_rmsnorm)

    write_metadata(export_dir, other_state_dict)

    logging.info("Exported at: ")
    logging.info(datetime.datetime.now(datetime.timezone.utc))

    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    args = vars(parser.parse_args())
    model, swa_model, state = load_model(args["checkpoint"], args["use_swa"], device="cpu", verbose=True)
    export_model(model, swa_model, state, args)
