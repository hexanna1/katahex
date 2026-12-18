"""Binary layer and training metadata writers shared by the engine exporters."""

import json
import os
import struct

import numpy as np
import torch


class ModelWriter:
    def __init__(self, file):
        self.file = file

    def writeln(self, s):
        self.file.write((str(s)+"\n").encode(encoding="ascii",errors="backslashreplace"))

    def write_weights(self, weights):
        # Little endian
        reshaped = np.reshape(weights.detach().numpy(),[-1])
        num_weights = len(reshaped)
        self.file.write(b"@BIN@")
        self.file.write(struct.pack(f'<{num_weights}f',*reshaped))
        self.file.write(b"\n")

    def write_conv_weight(self, name, convweight):
        (out_channels, in_channels, diamy, diamx) = convweight.shape
        dilation = 1
        self.writeln(name)
        self.writeln(diamy) #y
        self.writeln(diamx) #x
        self.writeln(in_channels)
        self.writeln(out_channels)
        self.writeln(dilation) #y
        self.writeln(dilation) #x
        # Torch order is oc,ic,y,x
        # Desired output order is y,x,ic,oc
        self.write_weights(torch.permute(convweight,(2,3,1,0)))

    def write_conv(self, name, conv):
        assert conv.bias is None
        self.write_conv_weight(name, conv.weight)

    def write_bn(self, name, normmask):
        self.writeln(name)

        self.writeln(normmask.c_in)
        epsilon = 1e-20
        self.writeln(epsilon)
        has_gamma_or_scale = normmask.scale is not None or normmask.gamma is not None
        has_beta = True
        self.writeln(1 if has_gamma_or_scale else 0)
        self.writeln(1 if has_beta else 0)

        if hasattr(normmask,"running_mean") and normmask.running_mean is not None:
            assert normmask.is_using_batchnorm
            assert normmask.running_mean.shape == (normmask.c_in,)
            self.write_weights(normmask.running_mean)
        else:
            assert not normmask.is_using_batchnorm
            self.write_weights(torch.zeros(normmask.c_in, dtype=torch.float))

        if hasattr(normmask,"running_std") and normmask.running_std is not None:
            assert normmask.is_using_batchnorm
            assert normmask.running_std.shape == (normmask.c_in,)
            self.write_weights(torch.maximum(torch.tensor(1e-20), normmask.running_std * normmask.running_std - epsilon))
        else:
            assert not normmask.is_using_batchnorm
            self.write_weights((1.0-epsilon) * torch.ones(normmask.c_in, dtype=torch.float))

        # Gamma can be parameterized as an offset from unit scale.
        gamma = normmask.gamma
        if gamma is not None and getattr(normmask, "gamma_weight_decay_center_1", False):
            gamma = gamma + 1.0

        if normmask.scale is not None:
            if normmask.gamma is not None:
                assert normmask.gamma.shape == (1, normmask.c_in, 1, 1)
                assert has_gamma_or_scale
                self.write_weights(normmask.scale * gamma)
            else:
                assert has_gamma_or_scale
                self.write_weights(normmask.scale * torch.ones(normmask.c_in, dtype=torch.float, device="cpu"))
        else:
            if normmask.gamma is not None:
                assert normmask.gamma.shape == (1, normmask.c_in, 1, 1)
                assert has_gamma_or_scale
                self.write_weights(gamma)
            else:
                assert not has_gamma_or_scale
                pass

        assert normmask.beta.shape == (1, normmask.c_in, 1, 1)
        self.write_weights(normmask.beta)

    def write_biasmask(self, name, biasmask):
        self.writeln(name)

        self.writeln(biasmask.c_in)
        epsilon = 1e-20
        self.writeln(epsilon)
        has_gamma_or_scale = biasmask.scale is not None
        has_beta = True
        self.writeln(1 if has_gamma_or_scale else 0)
        self.writeln(1 if has_beta else 0)

        self.write_weights(torch.zeros(biasmask.c_in, dtype=torch.float))
        self.write_weights((1.0-epsilon) * torch.ones(biasmask.c_in, dtype=torch.float))

        if biasmask.scale is not None:
            self.write_weights(biasmask.scale * torch.ones(biasmask.c_in, dtype=torch.float, device="cpu"))

        assert biasmask.beta.shape == (1, biasmask.c_in, 1, 1)
        self.write_weights(biasmask.beta)

    def write_activation(self, name, activation):
        self.writeln(name)
        if isinstance(activation,torch.nn.ReLU):
            self.writeln("ACTIVATION_RELU")
        elif isinstance(activation,torch.nn.Mish):
            self.writeln("ACTIVATION_MISH")
        elif isinstance(activation,torch.nn.SiLU):
            self.writeln("ACTIVATION_SILU")
        elif isinstance(activation,torch.nn.Identity):
            self.writeln("ACTIVATION_IDENTITY")
        else:
            assert False, f"Activation not supported for export: {activation}"


    def write_matmul(self, name, linearweight):
        self.writeln(name)
        (out_channels,in_channels) = linearweight.shape
        self.writeln(in_channels)
        self.writeln(out_channels)
        # Torch order is oc,ic
        # Desired output order is ic,oc
        self.write_weights(torch.permute(linearweight,(1,0)))

    def write_matbias(self, name, linearbias):
        self.writeln(name)
        (out_channels,) = linearbias.shape
        self.writeln(out_channels)
        self.write_weights(linearbias)

    def write_normactconv(self, name, normactconv):
        self.write_bn(name+".norm", normactconv.norm)
        self.write_activation(name+".act", normactconv.act)
        if normactconv.c_gpool is None:
            assert normactconv.convpool is None
            if normactconv.conv1x1 is None:
                self.write_conv(name+".conv", normactconv.conv)
            else:
                # Torch conv order is oc,ic,h,w
                # We want to add the 1x1 conv to the center of the h,w
                h,w = (normactconv.conv.weight.shape[2],normactconv.conv.weight.shape[3])
                assert h % 2 == 1, "Conv1x1 can't be merged with even-sized convolution kernel"
                assert w % 2 == 1, "Conv1x1 can't be merged with even-sized convolution kernel"
                combined_conv = normactconv.conv.weight.detach().clone()
                combined_conv[:,:,h//2:h//2+1,w//2:w//2+1] += normactconv.conv1x1.weight
                assert normactconv.conv.bias is None
                assert normactconv.conv1x1.bias is None
                self.write_conv_weight(name+".conv", combined_conv)
        else:
            assert normactconv.convpool is not None
            assert normactconv.conv1x1 is None
            self.write_conv(name+".convpool.conv1r", normactconv.convpool.conv1r)
            self.write_conv(name+".convpool.conv1g", normactconv.convpool.conv1g)
            self.write_bn(name+".convpool.normg", normactconv.convpool.normg)
            self.write_activation(name+".convpool.actg", normactconv.convpool.actg)
            self.write_matmul(name+".convpool.linear_g", normactconv.convpool.linear_g.weight)
            assert normactconv.convpool.linear_g.bias is None

    def write_transformer_norm(self, name, rmsnorm):
        """Write an inline RMSNorm (torch.nn.RMSNorm) used inside transformer blocks.
        These are simpler than the trunk-final RMSNormMask: just a weight vector, no bias, no spatial modes."""
        self.writeln(name)
        num_channels = rmsnorm.weight.shape[0]
        self.writeln(num_channels)
        self.writeln(rmsnorm.eps)
        self.write_weights(rmsnorm.weight)

    def write_output_scales(self, model, *, explicit):
        scales = (
            model.td_score_multiplier, model.scoremean_multiplier, model.scorestdev_multiplier,
            model.lead_multiplier, model.variance_time_multiplier, model.shortterm_value_error_multiplier,
            model.shortterm_score_error_multiplier,
        )
        if explicit:
            for value in scales:
                self.writeln(value)
        else:
            assert scales == (20.0, 20.0, 20.0, 20.0, 40.0, 0.25, 30.0)

    def write_res_block(self, name, block):
        assert block.normactconv2.c_gpool is None
        self.writeln("ordinary_block" if block.normactconv1.c_gpool is None else "gpool_block")
        self.writeln(name)
        self.write_normactconv(name+".normactconv1", block.normactconv1)
        self.write_normactconv(name+".normactconv2", block.normactconv2)

    def write_nested_block(self, name, block, write_block):
        self.writeln("nested_bottleneck_block")
        self.writeln(name)
        self.writeln(len(block.blockstack))
        self.write_normactconv(name+".normactconvp", block.normactconvp)
        for i,subblock in enumerate(block.blockstack):
            write_block(name+".blockstack."+str(i), subblock)
        self.write_normactconv(name+".normactconvq", block.normactconvq)

    def write_rmsnorm(self, name,rmsnormmask):
        self.writeln(name)
        self.writeln(rmsnormmask.c_in)
        self.writeln(rmsnormmask.eps)
        self.writeln(1 if rmsnormmask.spatial else 0)
        cgroup_size = rmsnormmask.cgroup_size if rmsnormmask.cgroup_size is not None else 0
        self.writeln(cgroup_size)
        if not rmsnormmask.spatial:
            # Non-spatial: weight comes from torch.nn.RMSNorm
            assert rmsnormmask.norm is not None
            assert rmsnormmask.norm.weight.shape == (rmsnormmask.c_in,)
            self.write_weights(rmsnormmask.norm.weight)
        else:
            # Spatial: weight comes from self.gamma
            assert rmsnormmask.gamma.shape == (rmsnormmask.c_in,)
            self.write_weights(rmsnormmask.gamma)
        assert rmsnormmask.beta.shape == (rmsnormmask.c_in,)
        self.write_weights(rmsnormmask.beta)

    def write_metadata_encoder(self, name,encoder):
        self.writeln(name)
        self.writeln(encoder.c_input)
        # Torch order is oc,ic. Flatten feature mask into the first mul
        self.write_matmul(name+".mul1", encoder.linear1.weight * encoder.feature_mask.reshape((1,-1)))
        self.write_matbias(name+".bias1", encoder.linear1.bias)
        self.write_activation(name+".act1", encoder.act1)
        self.write_matmul(name+".mul2", encoder.linear2.weight)
        self.write_matbias(name+".bias2", encoder.linear2.bias)
        self.write_activation(name+".act2", encoder.act2)
        self.write_matmul(name+".mul3", encoder.out_scale * encoder.linear_output_to_trunk.weight)
        assert encoder.linear_output_to_trunk.bias is None

    def write_trunk(self, model, write_block, *, norm_kind=None, metadata_encoder=None):
        self.writeln("trunk")
        self.writeln(len(model.blocks))
        self.writeln(model.c_trunk)
        self.writeln(model.c_mid)
        self.writeln(model.c_mid-model.c_gpool)
        self.writeln(model.c_gpool)
        self.writeln(model.c_gpool)
        if norm_kind is not None:
            self.writeln(norm_kind)
            for _ in range(5):
                self.writeln(0)

        self.write_conv("model.conv_spatial", model.conv_spatial)
        self.write_matmul("model.linear_global", model.linear_global.weight)
        assert model.linear_global.bias is None
        if metadata_encoder is not None:
            self.write_metadata_encoder("model.sgf_metadata_encoder",metadata_encoder)

        for i,block in enumerate(model.blocks):
            write_block("model.blocks."+str(i), block)
        if model.trunk_final_rmsnorm:
            self.write_rmsnorm("model.norm_trunkfinal", model.norm_trunkfinal)
        elif model.trunk_normless:
            self.write_biasmask("model.norm_trunkfinal", model.norm_trunkfinal)
        else:
            self.write_bn("model.norm_trunkfinal", model.norm_trunkfinal)
        self.write_activation("model.act_trunkfinal", model.act_trunkfinal)

    def write_policy_layers(self, name, policyhead, *, num_outputs=None):
        self.writeln(name)
        if num_outputs is not None:
            self.writeln(num_outputs)
            for _ in range(3):
                self.writeln(0)
        self.write_conv(name+".conv1p", policyhead.conv1p)
        self.write_conv(name+".conv1g", policyhead.conv1g)
        self.write_biasmask(name+".biasg", policyhead.biasg)
        self.write_activation(name+".actg", policyhead.actg)
        self.write_matmul(name+".linear_g", policyhead.linear_g.weight)
        assert policyhead.linear_g.bias is None
        self.write_biasmask(name+".bias2", policyhead.bias2)
        self.write_activation(name+".act2", policyhead.act2)

    def write_value_head(self, name, valuehead, *, has_options):
        self.writeln(name)
        if has_options:
            for _ in range(3):
                self.writeln(0)
        self.write_conv(name+".conv1", valuehead.conv1)
        self.write_biasmask(name+".bias1", valuehead.bias1)
        self.write_activation(name+".act1", valuehead.act1)
        self.write_matmul(name+".linear2", valuehead.linear2.weight)
        self.write_matbias(name+".bias2", valuehead.linear2.bias)
        self.write_activation(name+".act2", valuehead.act2)
        self.write_matmul(name+".linear_valuehead", valuehead.linear_valuehead.weight)
        self.write_matbias(name+".bias_valuehead", valuehead.linear_valuehead.bias)

        # For now, only output the scoremean and scorestdev and lead and vtime channels
        w = valuehead.linear_miscvaluehead.weight[0:4]
        b = valuehead.linear_miscvaluehead.bias[0:4]
        # Grab the shortterm channels
        w2 = valuehead.linear_moremiscvaluehead.weight[0:2]
        b2 = valuehead.linear_moremiscvaluehead.bias[0:2]
        w = torch.cat((w,w2),dim=0)
        b = torch.cat((b,b2),dim=0)
        self.write_matmul(name+".linear_miscvaluehead", w)
        self.write_matbias(name+".bias_miscvaluehead", b)

        self.write_conv(name+".conv_ownership",valuehead.conv_ownership)


def write_metadata(export_dir, other_state_dict):
    def stats(metrics):
        return {
            field: {k: v for k, v in metrics[field].items() if "sopt" not in k and "lopt" not in k}
            for field in ("sums", "weights")
        }

    state = other_state_dict.get("train_state", {})
    data = {key: state[key] for key in ("global_step_samples", "total_num_data_rows") if key in state}
    if "running_metrics" in other_state_dict:
        metrics = other_state_dict["running_metrics"]
        assert set(metrics) == {"sums", "weights"}
        data["extra_stats"] = stats(metrics)
        val = other_state_dict.get("last_val_metrics", {})
        if "sums" in val and "weights" in val:
            data["extra_stats"]["last_val_metrics"] = stats(val)
    with open(os.path.join(export_dir, "metadata.json"), "w") as f:
        json.dump(data, f)
