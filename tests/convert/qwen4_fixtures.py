"""A tiny Qwen4 (`qwen4_moe`) checkpoint in HF format for converter tests.

Every tensor family of the real checkpoint is present at small sizes: two blocks (a Gated
DeltaNet block carrying the PLE and a full-attention block with the QSA indexer), fused expert
tensors, hyper-connection mixers, PLE shards plus hash buffers, an MTP layer and a Vision tower.
"""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from tools.convert.qwen4 import ple_hash_constants

H, S, R = 16, 2, 4
VOCAB = 8
EXPERTS, TOP_K, EXPERT_WIDTH, SHARED_WIDTH = 3, 2, 8, 4
PLE_DIM, SHARDS = 8, 4


def config() -> dict:
    text = {
        "hidden_size": H,
        "vocab_size": VOCAB,
        "num_hidden_layers": 2,
        "max_position_embeddings": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "rope_parameters": {
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": True,
            "rope_type": "default",
        },
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": EXPERT_WIDTH,
        "shared_expert_intermediate_size": SHARED_WIDTH,
        "output_gate_type": "sigmoid",
        "eos_token_id": 3,
        "hc_count": S,
        "hc_lowrank": R,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 4,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 20,
        "make_ngram_vocab_size_divisible_by": 8,
        "ple_layer_ids": [1],
        "ple_embed_dim": PLE_DIM,
        "ple_conv_kernel_size": 4,
        "split_ngram_parts": SHARDS,
        "mtp_num_hidden_layers": 1,
        "mtp": {"layer_types": ["full_attention"], "num_hidden_layers": 1},
    }
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text,
        "vision_config": {
            "depth": 1,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_heads": 2,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
            "num_position_embeddings": 4,
        },
    }


def ple_geometry(raw: dict | None = None) -> dict:
    raw = config()["text_config"] if raw is None else raw
    return ple_hash_constants({**raw, "vocab_size": VOCAB}, 0)


class _Random:
    def __init__(self, seed: int = 7):
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, *shape, scale=1.0):
        return (torch.randn(*shape, generator=self.generator) * scale).to(torch.bfloat16)


def _hyper(tensors, prefix, rand, *, inject=True):
    tensors[prefix + "hc_norm.weight"] = rand(S * H, scale=0.1)
    tensors[prefix + "input_mix_weight_down.weight"] = rand(R, S * H)
    tensors[prefix + "input_mix_weight_up.weight"] = rand(S * H, R)
    if inject:
        tensors[prefix + "block_inject_weight.weight"] = rand(S, S * H)


def _moe(tensors, prefix, rand):
    tensors[prefix + "mlp.gate.weight"] = rand(EXPERTS, H)
    tensors[prefix + "mlp.experts.gate_up_proj"] = rand(EXPERTS, 2 * EXPERT_WIDTH, H)
    tensors[prefix + "mlp.experts.down_proj"] = rand(EXPERTS, H, EXPERT_WIDTH)
    tensors[prefix + "mlp.shared_expert.gate_proj.weight"] = rand(SHARED_WIDTH, H)
    tensors[prefix + "mlp.shared_expert.up_proj.weight"] = rand(SHARED_WIDTH, H)
    tensors[prefix + "mlp.shared_expert.down_proj.weight"] = rand(H, SHARED_WIDTH)
    tensors[prefix + "mlp.shared_expert_gate.weight"] = rand(1, H)


def _attention(tensors, prefix, rand):
    tensors[prefix + "self_attn.q_proj.weight"] = rand(2 * 2 * 8, H)
    tensors[prefix + "self_attn.k_proj.weight"] = rand(8, H)
    tensors[prefix + "self_attn.v_proj.weight"] = rand(8, H)
    tensors[prefix + "self_attn.o_proj.weight"] = rand(H, 16)
    tensors[prefix + "self_attn.q_norm.weight"] = rand(8, scale=0.1)
    tensors[prefix + "self_attn.k_norm.weight"] = rand(8, scale=0.1)
    index = prefix + "self_attn.indexer."
    tensors[index + "index_qk_proj.weight"] = rand(3 * 4, H)
    tensors[index + "q_layernorm.weight"] = rand(4, scale=0.1)
    tensors[index + "k_layernorm.weight"] = rand(4, scale=0.1)


def tensors(*, table_scale: float = 0.05) -> dict[str, torch.Tensor]:
    rand = _Random()
    out: dict[str, torch.Tensor] = {}
    lm = "model.language_model."
    out[lm + "embed_tokens.weight"] = rand(VOCAB, H)
    out["lm_head.weight"] = rand(VOCAB, H)
    _hyper(out, lm + "hyper_connection_mixer.", rand, inject=False)
    # Layer 0: Gated DeltaNet + PLE.
    p = lm + "layers.0."
    la = p + "linear_attn."
    out[la + "A_log"] = torch.randn(2, generator=rand.generator)
    out[la + "dt_bias"] = torch.randn(2, generator=rand.generator)
    out[la + "conv1d.weight"] = rand(16, 1, 3)
    out[la + "in_proj_a.weight"] = rand(2, H)
    out[la + "in_proj_b.weight"] = rand(2, H)
    out[la + "in_proj_qkv.weight"] = rand(16, H)
    out[la + "in_proj_z.weight"] = rand(8, H)
    out[la + "norm.weight"] = rand(4)
    out[la + "out_proj.weight"] = rand(H, 8)
    _moe(out, p, rand)
    _hyper(out, p + "attn_hyper_connection.", rand)
    _hyper(out, p + "mlp_hyper_connection.", rand)
    ple = p + "ple."
    out[ple + "conv1d.weight"] = rand(S * H, 1, 4)
    out[ple + "key_proj.weight"] = rand(S * H, PLE_DIM)
    out[ple + "value_proj.weight"] = rand(H, PLE_DIM)
    for norm in ("norm_key", "norm_query", "norm_conv"):
        out[ple + norm + ".weight"] = rand(S * H, scale=0.1)
    geometry = ple_geometry()
    emb = ple + "ple_embedding."
    out[emb + "layer_multipliers"] = torch.tensor(geometry["multipliers"])
    out[emb + "ngram_heads_vocab_sizes"] = torch.tensor(geometry["head_vocab_sizes"])
    out[emb + "ngram_heads_offsets"] = torch.tensor(geometry["head_offsets"])
    rows = geometry["table_rows"] // SHARDS
    width = PLE_DIM // 4
    for shard in range(SHARDS):
        out[emb + f"ngram_embedding.shard_{shard}.weight"] = rand(
            rows, width, scale=table_scale
        )
    # Layer 1: gated attention + QSA indexer.
    p = lm + "layers.1."
    _attention(out, p, rand)
    _moe(out, p, rand)
    _hyper(out, p + "attn_hyper_connection.", rand)
    _hyper(out, p + "mlp_hyper_connection.", rand)
    # MTP draft layer.
    out["mtp.fc_embedding.weight"] = rand(H, H)
    out["mtp.fc_hidden.weight"] = rand(H, H)
    out["mtp.pre_fc_norm_embedding.weight"] = rand(H, scale=0.1)
    out["mtp.pre_fc_norm_hidden.weight"] = rand(S * H, scale=0.1)
    _hyper(out, "mtp.hyper_connection_mixer.", rand, inject=False)
    p = "mtp.layers.0."
    _attention(out, p, rand)
    _moe(out, p, rand)
    _hyper(out, p + "attn_hyper_connection.", rand)
    _hyper(out, p + "mlp_hyper_connection.", rand)
    # Vision tower.
    v = "model.visual."
    out[v + "patch_embed.proj.weight"] = rand(8, 3, 1, 2, 2)
    out[v + "patch_embed.proj.bias"] = rand(8)
    out[v + "pos_embed.weight"] = rand(4, 8)
    b = v + "blocks.0."
    for norm in ("norm1", "norm2"):
        out[b + norm + ".weight"] = rand(8)
        out[b + norm + ".bias"] = rand(8)
    out[b + "attn.qkv.weight"] = rand(24, 8)
    out[b + "attn.qkv.bias"] = rand(24)
    out[b + "attn.proj.weight"] = rand(8, 8)
    out[b + "attn.proj.bias"] = rand(8)
    out[b + "mlp.linear_fc1.weight"] = rand(12, 8)
    out[b + "mlp.linear_fc1.bias"] = rand(12)
    out[b + "mlp.linear_fc2.weight"] = rand(8, 12)
    out[b + "mlp.linear_fc2.bias"] = rand(8)
    out[v + "merger.norm.weight"] = rand(8)
    out[v + "merger.norm.bias"] = rand(8)
    out[v + "merger.linear_fc1.weight"] = rand(32, 32)
    out[v + "merger.linear_fc1.bias"] = rand(32)
    out[v + "merger.linear_fc2.weight"] = rand(H, 32)
    out[v + "merger.linear_fc2.bias"] = rand(H)
    return out


def write_checkpoint(path: Path, *, config_value=None, tensor_values=None) -> Path:
    """Write the checkpoint (two safetensors files with an index) and its resources."""
    path.mkdir(parents=True)
    config_value = config() if config_value is None else config_value
    tensor_values = tensors() if tensor_values is None else tensor_values
    (path / "config.json").write_text(json.dumps(config_value))
    names = sorted(tensor_values)
    halves = (names[: len(names) // 2], names[len(names) // 2 :])
    weight_map = {}
    for index, group in enumerate(halves):
        file = f"model-0000{index + 1}-of-00002.safetensors"
        save_file({name: tensor_values[name].contiguous() for name in group}, path / file)
        weight_map.update({name: file for name in group})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    vision = config_value["vision_config"]
    processor = {
        "patch_size": vision["patch_size"],
        "temporal_patch_size": vision["temporal_patch_size"],
        "merge_size": vision["spatial_merge_size"],
    }
    for role, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
        "preprocessor_config.json": processor,
        "video_preprocessor_config.json": processor,
    }.items():
        (path / role).write_text(json.dumps(value))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return path
