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
        if normactconv.c_gpool is None:
            assert normactconv.convpool is None
            if normactconv.conv1x1 is None:
                self.write_bn(name+".norm", normactconv.norm)
                self.write_activation(name+".act", normactconv.act)
                self.write_conv(name+".conv", normactconv.conv)
            else:
                self.write_bn(name+".norm", normactconv.norm)
                self.write_activation(name+".act", normactconv.act)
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
            self.write_bn(name+".norm", normactconv.norm)
            self.write_activation(name+".act", normactconv.act)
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


def write_metadata(export_dir, other_state_dict):
    with open(os.path.join(export_dir,"metadata.json"),"w") as f:
        train_state = other_state_dict.get("train_state", {})
        data = {}
        if "global_step_samples" in train_state:
            data["global_step_samples"] = train_state["global_step_samples"]
        if "total_num_data_rows" in train_state:
            data["total_num_data_rows"] = train_state["total_num_data_rows"]
        if "running_metrics" in other_state_dict:
            assert sorted(list(other_state_dict["running_metrics"].keys())) == ["sums", "weights"]
            data["extra_stats"] = {
                "sums": { key: value for (key,value) in other_state_dict["running_metrics"]["sums"].items() if "sopt" not in key and "lopt" not in key },
                "weights": { key: value for (key,value) in other_state_dict["running_metrics"]["weights"].items() if "sopt" not in key and "lopt" not in key },
            }
            if "last_val_metrics" in other_state_dict and "sums" in other_state_dict["last_val_metrics"] and "weights" in other_state_dict["last_val_metrics"]:
                data["extra_stats"]["last_val_metrics"] = {
                    "sums": { key: value for (key,value) in other_state_dict["last_val_metrics"]["sums"].items() if "sopt" not in key and "lopt" not in key },
                    "weights": { key: value for (key,value) in other_state_dict["last_val_metrics"]["weights"].items() if "sopt" not in key and "lopt" not in key },
                }
        json.dump(data,f)
