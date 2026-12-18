#!/usr/bin/python3
import sys
import os
import argparse
import datetime
import logging
import numpy as np

import torch
from katago.train.model_export import ModelWriter, write_metadata

import modelconfigs
from model_pytorch import ResBlock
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
    np.set_printoptions(linewidth=150)

    logging.info(str(sys.argv))

    model_config = model.config

    # WRITING MODEL ----------------------------------------------------------------
    f = open(os.path.join(export_dir, filename_prefix + ".bin"), "wb")
    writer = ModelWriter(f)

    # Spatial normalization is encoded by the native trunk descriptor.
    spatial_rmsnorm = model_config.get("trunk_final_rmsnorm", False) and model_config.get("trunk_rmsnorm_spatial", False)
    version = 17 if spatial_rmsnorm else max(model_config["version"],11)

    writer.writeln(model_name)
    writer.writeln(version)
    writer.writeln(modelconfigs.get_num_bin_input_features(model_config))
    writer.writeln(modelconfigs.get_num_global_input_features(model_config))

    if version <= 12 or (version >= 101 and version <= 199):
        assert model.td_score_multiplier == 20.0
        assert model.scoremean_multiplier == 20.0
        assert model.scorestdev_multiplier == 20.0
        assert model.lead_multiplier == 20.0
        assert model.variance_time_multiplier == 40.0
        assert model.shortterm_value_error_multiplier == 0.25
        assert model.shortterm_score_error_multiplier == 30.0
    else:
        writer.writeln(model.td_score_multiplier)
        writer.writeln(model.scoremean_multiplier)
        writer.writeln(model.scorestdev_multiplier)
        writer.writeln(model.lead_multiplier)
        writer.writeln(model.variance_time_multiplier)
        writer.writeln(model.shortterm_value_error_multiplier)
        writer.writeln(model.shortterm_score_error_multiplier)

    if version >= 15 and not (version >= 101 and version <= 199):
        # Write some dummy placeholders for future features
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)
        writer.writeln(0)


    def write_spatial_rmsnorm(name, norm):
        writer.writeln(name)
        writer.writeln(norm.c_in)
        writer.writeln(norm.eps)
        writer.writeln(1)
        writer.writeln(0)
        writer.write_weights(norm.gamma)
        writer.write_weights(norm.beta)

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

    def write_block(name,block):
        if hasattr(block, "q_proj"):
            write_attention(name, block)
            return
        if hasattr(block, "ffn_linear1"):
            write_ffn(name, block)
            return

        if isinstance(block,ResBlock) and block.normactconv1.c_gpool is None:
            assert block.normactconv2.c_gpool is None
            writer.writeln("ordinary_block")
            writer.writeln(name)
            writer.write_normactconv(name+".normactconv1", block.normactconv1)
            writer.write_normactconv(name+".normactconv2", block.normactconv2)
        elif isinstance(block,ResBlock) and block.normactconv1.c_gpool is not None:
            assert block.normactconv2.c_gpool is None
            writer.writeln("gpool_block")
            writer.writeln(name)
            writer.write_normactconv(name+".normactconv1", block.normactconv1)
            writer.write_normactconv(name+".normactconv2", block.normactconv2)
        elif hasattr(block, "blockstack") and hasattr(block, "normactconvp"):
            writer.writeln("nested_bottleneck_block")
            writer.writeln(name)
            writer.writeln(len(block.blockstack))
            writer.write_normactconv(name+".normactconvp", block.normactconvp)
            for i,subblock in enumerate(block.blockstack):
                write_block(name+".blockstack."+str(i),subblock)
            writer.write_normactconv(name+".normactconvq", block.normactconvq)
        else:
            assert False, "This kind of block is not supported for export right now"

    def write_trunk(name,model):
        writer.writeln("trunk")
        writer.writeln(len(model.blocks))
        writer.writeln(model.c_trunk)
        writer.writeln(model.c_mid)
        writer.writeln(model.c_mid-model.c_gpool)
        writer.writeln(model.c_gpool)
        writer.writeln(model.c_gpool)
        if version >= 15 and not(version >= 101 and version <= 199):
            # Trunk normalization kind followed by unused descriptor options.
            writer.writeln(1 if spatial_rmsnorm else 0)
            writer.writeln(0)
            writer.writeln(0)
            writer.writeln(0)
            writer.writeln(0)
            writer.writeln(0)

        writer.write_conv("model.conv_spatial", model.conv_spatial)
        writer.write_matmul("model.linear_global", model.linear_global.weight)
        assert model.linear_global.bias is None

        for i,block in enumerate(model.blocks):
            write_block("model.blocks."+str(i), block)
        if spatial_rmsnorm:
            write_spatial_rmsnorm("model.norm_trunkfinal", model.norm_trunkfinal)
        elif model.trunk_normless:
            writer.write_biasmask("model.norm_trunkfinal", model.norm_trunkfinal)
        else:
            writer.write_bn("model.norm_trunkfinal", model.norm_trunkfinal)
        writer.write_activation("model.act_trunkfinal", model.act_trunkfinal)

    def write_policy_head(name,policyhead):
        writer.writeln(name)
        if spatial_rmsnorm:
            writer.writeln(2)
            writer.writeln(0)
            writer.writeln(0)
            writer.writeln(0)
        writer.write_conv(name+".conv1p", policyhead.conv1p)
        writer.write_conv(name+".conv1g", policyhead.conv1g)
        writer.write_biasmask(name+".biasg", policyhead.biasg)
        writer.write_activation(name+".actg", policyhead.actg)
        writer.write_matmul(name+".linear_g", policyhead.linear_g.weight)
        assert policyhead.linear_g.bias is None
        writer.write_biasmask(name+".bias2", policyhead.bias2)
        writer.write_activation(name+".act2", policyhead.act2)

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
        elif version <= 11 or (version >= 101 and version <= 199):
            assert policyhead.conv2p.weight.shape[0] == 4
            writer.write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0],), dim=0))
            assert policyhead.linear_pass.weight.shape[0] == 4
            writer.write_matmul(name+".linear_pass", torch.stack((policyhead.linear_pass.weight[0],), dim=0))
            assert policyhead.linear_pass.bias is None
        elif version <= 14:
            assert policyhead.conv2p.weight.shape[0] == 6
            writer.write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5]), dim=0))
            assert policyhead.linear_pass.weight.shape[0] == 6
            writer.write_matmul(name+".linear_pass", torch.stack((policyhead.linear_pass.weight[0], policyhead.linear_pass.weight[5]), dim=0))
            assert policyhead.linear_pass.bias is None
        else:
            assert policyhead.conv2p.weight.shape[0] == 6
            writer.write_conv_weight(name+".conv2p", torch.stack((policyhead.conv2p.weight[0], policyhead.conv2p.weight[5]), dim=0))
            writer.write_matmul(name+".linear_pass", policyhead.linear_pass.weight)
            writer.write_matbias(name+".linear_pass_bias", policyhead.linear_pass.bias)
            writer.write_activation(name+".act_pass", policyhead.act_pass)
            assert policyhead.linear_pass2.weight.shape[0] == 6
            writer.write_matmul(name+".linear_pass2", torch.stack((policyhead.linear_pass2.weight[0], policyhead.linear_pass2.weight[5]), dim=0))
            assert policyhead.linear_pass2.bias is None

        assert policyhead.conv2p.bias is None


    def write_value_head(name, valuehead):
        writer.writeln(name)
        if spatial_rmsnorm:
            writer.writeln(0)
            writer.writeln(0)
            writer.writeln(0)
        writer.write_conv(name+".conv1", valuehead.conv1)
        writer.write_biasmask(name+".bias1", valuehead.bias1)
        writer.write_activation(name+".act1", valuehead.act1)
        writer.write_matmul(name+".linear2", valuehead.linear2.weight)
        writer.write_matbias(name+".bias2", valuehead.linear2.bias)
        writer.write_activation(name+".act2", valuehead.act2)
        writer.write_matmul(name+".linear_valuehead", valuehead.linear_valuehead.weight)
        writer.write_matbias(name+".bias_valuehead", valuehead.linear_valuehead.bias)

        # For now, only output the scoremean and scorestdev and lead and vtime channels
        w = valuehead.linear_miscvaluehead.weight[0:4]
        b = valuehead.linear_miscvaluehead.bias[0:4]
        # Grab the shortterm channels
        w2 = valuehead.linear_moremiscvaluehead.weight[0:2]
        b2 = valuehead.linear_moremiscvaluehead.bias[0:2]
        w = torch.cat((w,w2),dim=0)
        b = torch.cat((b,b2),dim=0)
        writer.write_matmul(name+".linear_miscvaluehead", w)
        writer.write_matbias(name+".bias_miscvaluehead", b)

        writer.write_conv(name+".conv_ownership",valuehead.conv_ownership)

    def write_model(model):
        write_trunk("model",model)
        write_policy_head("model.policy_head",model.policy_head)
        write_value_head("model.value_head",model.value_head)

    if swa_model is not None:
        logging.info("Writing SWA model")
        write_model(swa_model)
    else:
        logging.info("Writing model")
        write_model(model)
    f.close()

    write_metadata(export_dir, other_state_dict)

    logging.info("Exported at: ")
    logging.info(datetime.datetime.now(datetime.timezone.utc))

    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    args = vars(parser.parse_args())
    model, swa_model, state = load_model(args["checkpoint"], args["use_swa"], device="cpu", verbose=True)
    export_model(model, swa_model, state, args)
