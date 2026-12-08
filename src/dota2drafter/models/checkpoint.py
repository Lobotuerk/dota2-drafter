"""Metadata shared by training checkpoints and inference entry points."""

import math


def model_config(model) -> dict[str, int]:
    network = getattr(model, "match_network", model)
    decoder = getattr(network, "transformer_decoder", None)
    return {"nhead": decoder.layers[0].self_attn.num_heads} if decoder is not None else {}


def attention_heads(checkpoint: dict, configured: int | None) -> int:
    heads = checkpoint.get("model_config", {}).get("nhead", configured)
    if not isinstance(heads, int) or heads < 1:
        raise ValueError("Checkpoint is missing a valid attention head count. Supply --nhead.")
    return heads


def value_temperature(checkpoint: dict) -> float:
    value = float(checkpoint.get("temperature", checkpoint.get("calibrated_temperature", 1.0)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Checkpoint value temperature must be positive and finite")
    return value


def model_weights(checkpoint: dict) -> dict:
    return checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint))


def inference_dimensions(weights: dict) -> dict[str, int]:
    dimensions = {}
    if "match_network.h_gnn" in weights:
        dimensions["num_heroes"] = weights["match_network.h_gnn"].size(0) - 1
    if "player_network.mlp.0.weight" in weights:
        dimensions["player_input_dim"] = weights["player_network.mlp.0.weight"].size(1)
    patch_key = "match_network.joint_embedding.w_patch.weight"
    if patch_key in weights:
        dimensions["num_patches"] = weights[patch_key].size(0)
    prefix = "match_network.transformer_decoder.layers."
    linear_key = prefix + "0.linear1.weight"
    if linear_key in weights:
        dimensions["dim_feedforward"], dimensions["d_model"] = weights[linear_key].shape
    layers = [int(key[len(prefix):].split(".", 1)[0]) for key in weights if key.startswith(prefix)]
    if layers:
        dimensions["num_layers"] = max(layers) + 1
    return dimensions
