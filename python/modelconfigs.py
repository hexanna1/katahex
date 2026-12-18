from typing import Any, Dict

ModelConfig = Dict[str, Any]


def get_num_bin_input_features(config: ModelConfig):
    return 22


def get_num_global_input_features(config: ModelConfig):
    return 19


def cnn(blocks, channels, gpool_channels, pool_every, scorebeliefs, v2_size):
    return {
        "version": 11, "norm_kind": "fixscaleonenorm", "bnorm_use_gamma": True,
        "bnorm_epsilon": 0.0001, "bnorm_running_avg_momentum": 0.001,
        "initial_conv_1x1": False, "use_repvgg_linear": True,
        "trunk_num_channels": channels, "mid_num_channels": channels // 2,
        "gpool_num_channels": gpool_channels,
        "use_attention_pool": False, "num_attention_pool_heads": 4,
        "block_kind": [
            [f"rconv{i}", "bottlenest2gpool" if i % pool_every == 0 else "bottlenest2"]
            for i in range(1, blocks + 1)
        ],
        "has_intermediate_head": True, "intermediate_head_blocks": blocks,
        "trunk_normless": True,
        "p1_num_channels": 32, "g1_num_channels": 32, "v1_num_channels": 32,
        "sbv2_num_channels": 64, "num_scorebeliefs": scorebeliefs, "v2_size": v2_size,
    }


config_of_name = {
    "b5c192nbt-fson-rvgl-bnh": cnn(5, 192, 32, pool_every=2, scorebeliefs=6, v2_size=80),
    "b10c256nbt-fson-rvgl-bnh": cnn(10, 256, 64, pool_every=3, scorebeliefs=8, v2_size=96),
}

config_of_name["b4c256h4nbttflrs-y"] = {
    "version": 11, "norm_kind": "fixscaleonenorm", "bnorm_use_gamma": True,
    "bnorm_epsilon": 0.0001, "bnorm_running_avg_momentum": 0.001,
    "initial_conv_1x1": False, "gamma_weight_decay_center_1": True,
    "trunk_num_channels": 256, "mid_num_channels": 128, "gpool_num_channels": 32,
    "transformer_ffn_channels": 384, "transformer_heads": 4, "transformer_kv_heads": 4,
    "learnable_rope": True, "activation": "silu",
    "trunk_final_rmsnorm": True, "trunk_rmsnorm_spatial": True,
    "separate_attention_decay": True,
    "block_kind": [[f"block{i+1}", "bottlenest2transformerropesg"] for i in range(4)],
    "p1_num_channels": 32, "g1_num_channels": 32, "v1_num_channels": 32,
    "sbv2_num_channels": 64, "num_scorebeliefs": 6, "v2_size": 80,
    "board_shape": "y", "packed_attention": True,
}

config_of_name["b4c256h4nbttflrs-hex"] = {
    **config_of_name["b4c256h4nbttflrs-y"],
    "board_shape": "hex", "packed_attention": False,
}

config_of_name["b6c320h5nbttflrs-hex"] = {
    **config_of_name["b4c256h4nbttflrs-hex"],
    "trunk_num_channels": 320, "mid_num_channels": 160,
    "transformer_ffn_channels": 448, "transformer_heads": 5, "transformer_kv_heads": 5,
    "block_kind": [[f"block{i+1}", "bottlenest2transformerropesg"] for i in range(6)],
}

config_of_name["b4c256h4nbttflrs-yavalath"] = {
    **config_of_name["b4c256h4nbttflrs-y"],
    "board_shape": "yavalath", "packed_attention": False,
}


config_of_name["b4c256h4nbtgraph-fson-silu-rsnh"] = {
    **config_of_name["b4c256h4nbttflrs-y"],
    "board_shape": "bentY", "initial_conv_1x1": True,
    "learnable_rope": False, "packed_attention": True,
    "block_kind": [[f"block{i+1}", "bottlenest2transformergraphsg"] for i in range(4)],
}
