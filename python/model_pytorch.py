from typing import Dict, List

import torch

from katago.train import modelconfigs
from katago.train.model_pytorch import ModelBase


class Model(ModelBase):
    def __init__(self, config: modelconfigs.ModelConfig, pos_len: int):
        super().__init__(config, pos_len)
        self.blocks = torch.nn.ModuleList()
        self.graph_packing = None
        self.planar = None
        for block_config in self.block_kind:
            block_name = block_config[0]
            block_kind = block_config[1]
            use_gpool_this_block = False
            if block_kind.endswith("gpool"):
                use_gpool_this_block = True
                block_kind = block_kind[:-5]

            if block_kind == "bottlenest2":
                self.blocks.append(self._nested_bottleneck(block_name, 2, use_gpool_this_block))
            elif block_kind == "bottlenest2transformerropesg":
                from transformer import NestedBlock, PlanarGeometry
                if self.planar is None:
                    self.planar = PlanarGeometry(pos_len, config["board_shape"] == "y" and config["packed_attention"])
                self.blocks.append(NestedBlock(block_name, config, self.planar, self.activation))
            elif block_kind == "bottlenest2transformergraphsg":
                from benty_transformer import GraphNestedBlock, GraphPacking
                if self.graph_packing is None:
                    self.graph_packing = GraphPacking(pos_len)
                self.blocks.append(GraphNestedBlock(block_name, config, self.graph_packing, self.activation))
            else:
                assert False, f"Unknown block kind: {block_config[1]}"

        self._build_heads()

    def initialize(self):
        with torch.no_grad():
            self._initialize_inputs()
            self._initialize_blocks()
            self._initialize_heads()

    def add_reg_dict(self, reg_dict:Dict[str,List]):
        reg_dict["normal"] = []
        reg_dict["normal_gamma"] = []
        reg_dict["output"] = []
        reg_dict["noreg"] = []
        reg_dict["output_noreg"] = []
        if self.config.get("separate_attention_decay", False):
            reg_dict["normal_attn"] = []

        self._add_trunk_reg_dict(reg_dict, "normal")
        self._add_head_reg_dict(reg_dict)

    # Returns a tuple of tuples of outputs
    # The outer tuple indexes different sets of heads, such as if the net also computes intermediate heads.
    #   0 is the main output, 1 is intermediate.
    # The inner tuple ranges over the outputs of a set of heads (policy, value, etc).
    def forward(self, input_spatial, input_global):
        block_args = {}
        if self.graph_packing is not None:
            spatial_size = input_spatial.shape[-2:]
            input_spatial, graph_shape = self.graph_packing.pack(input_spatial)
            block_args["shape"] = graph_shape

        mask = input_spatial[:, 0:1, :, :].contiguous()
        mask_sum_hw = torch.sum(mask,dim=(2,3),keepdim=True)
        mask_sum = torch.sum(mask)

        x_spatial = self.conv_spatial(input_spatial)
        x_global = self.linear_global(input_global).unsqueeze(-1).unsqueeze(-1)
        out = x_spatial + x_global
        packed = self.planar is not None and self.planar.reverse is not None
        if packed:
            out = self.planar.pack(out)
            mask = self.planar.pack(mask)

        def heads(x, norm, activation, policy_head, value_head):
            x = activation(norm(x, mask, mask_sum_hw, mask_sum))
            policy = policy_head(x, mask, mask_sum_hw, mask_sum, extra_outputs=None)
            values = value_head(x, mask, mask_sum_hw, mask_sum, input_global, extra_outputs=None)
            return (policy, *values)

        for i, block in enumerate(self.blocks):
            out = out + block(out, mask, mask_sum_hw, mask_sum, extra_outputs=None, **block_args)
            if self.has_intermediate_head and i + 1 == self.intermediate_head_blocks:
                intermediate = heads(
                    out, self.norm_intermediate_trunkfinal, self.act_intermediate_trunkfinal,
                    self.intermediate_policy_head, self.intermediate_value_head,
                )

        main = heads(out, self.norm_trunkfinal, self.act_trunkfinal, self.policy_head, self.value_head)
        outputs = (main, intermediate) if self.has_intermediate_head else (main,)

        if packed:
            return self.planar.unpack(outputs)
        if self.graph_packing is not None:
            return self.graph_packing.unpack(outputs, graph_shape, spatial_size)
        return outputs
