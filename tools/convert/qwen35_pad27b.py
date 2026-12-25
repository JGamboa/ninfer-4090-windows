"""Zero-pad a Qwen3.5-4B checkpoint to the Qwen3.6/3.8-27B shapes (text only).

NInfer's dense routes exist for the 27B widths. The padded checkpoint computes what the 4B
computes, and converts with the ``qwen3_6_27b`` recipe:

* padded attention and GDN heads and MLP channels read zero weights and write zero columns, so
  the padded residual channels stay zero through every layer;
* real widths (2560, 4096, 9216) are multiples of 64, so no quantization group mixes real and
  padded values;
* an RMSNorm over the padded width divides by an rms that is 1/sqrt(2) of the real one, so the
  residual-width norms are scaled by 1/sqrt(2). Their stored weights are zero-centred (the
  applied scale is 1 + weight), rounded to BF16. The norm epsilon (1e-6) is the only other
  difference.

usage: python -m tools.convert.qwen35_pad27b SOURCE_DIR OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SOURCE = dict(hidden_size=2560, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
              linear_num_key_heads=16, linear_key_head_dim=128, linear_num_value_heads=32,
              linear_value_head_dim=128, intermediate_size=9216)
TARGET = dict(SOURCE, hidden_size=5120, num_attention_heads=24, linear_num_value_heads=48,
              intermediate_size=17408)

H, TH = SOURCE["hidden_size"], TARGET["hidden_size"]
NORM_SCALE = math.sqrt(H / TH)


def heads(count: int, groups: int, wide: int, width: int) -> torch.Tensor:
    """Where each real head's channels go when its group grows.

    Query heads share a KV head, and GDN value heads share a key head, by consecutive groups
    (head // group_size), so the added heads go at the end of each group, never at the end of
    the axis.
    """
    real, padded = count // groups, wide // groups
    order = torch.tensor([g * padded + h for g in range(groups) for h in range(real)])
    return (order[:, None] * width + torch.arange(width)).flatten()


QUERY = heads(16, 4, 24, 256)  # attention query heads over 4 KV heads
QUERY_GATE = heads(16, 4, 24, 512)  # q_proj rows: per head 256 query then 256 gate
VALUE_HEADS = heads(32, 16, 48, 1)  # GDN value heads over 16 key heads
VALUE = heads(32, 16, 48, 128)
KEY_ROWS = torch.arange(4096)  # GDN query and key rows keep their place
QKV = torch.cat((KEY_ROWS, KEY_ROWS.numel() + VALUE))

# name suffix -> (source shape, padded shape, {axis: destination of each source index}).
# An axis without an entry keeps its place; zeros fill everything else.
SHAPES = {
    "embed_tokens.weight": ((248320, H), (248320, TH), {}),
    "self_attn.q_proj.weight": ((8192, H), (12288, TH), {0: QUERY_GATE}),
    "self_attn.k_proj.weight": ((1024, H), (1024, TH), {}),
    "self_attn.v_proj.weight": ((1024, H), (1024, TH), {}),
    "self_attn.o_proj.weight": ((H, 4096), (TH, 6144), {1: QUERY}),
    "linear_attn.A_log": ((32,), (48,), {0: VALUE_HEADS}),
    "linear_attn.dt_bias": ((32,), (48,), {0: VALUE_HEADS}),
    "linear_attn.conv1d.weight": ((8192, 1, 4), (10240, 1, 4), {0: QKV}),
    "linear_attn.in_proj_a.weight": ((32, H), (48, TH), {0: VALUE_HEADS}),
    "linear_attn.in_proj_b.weight": ((32, H), (48, TH), {0: VALUE_HEADS}),
    "linear_attn.in_proj_qkv.weight": ((8192, H), (10240, TH), {0: QKV}),
    "linear_attn.in_proj_z.weight": ((4096, H), (6144, TH), {0: VALUE}),
    "linear_attn.out_proj.weight": ((H, 4096), (TH, 6144), {1: VALUE}),
    "mlp.gate_proj.weight": ((9216, H), (17408, TH), {}),
    "mlp.up_proj.weight": ((9216, H), (17408, TH), {}),
    "mlp.down_proj.weight": ((H, 9216), (TH, 17408), {}),
}
# Norms inside a head keep their width.
UNCHANGED = re.compile(r"(self_attn\.[qk]_norm|linear_attn\.norm)\.weight$")
RESIDUAL_NORM = re.compile(r"(^norm|input_layernorm|post_attention_layernorm)\.weight$")
PREFIX = "model.language_model."


def pad(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if UNCHANGED.search(name):
        return tensor.clone()
    if RESIDUAL_NORM.search(name):
        if tuple(tensor.shape) != (H,):
            raise ValueError(f"{name}: unexpected shape {tuple(tensor.shape)}")
        out = torch.zeros(TH, dtype=tensor.dtype)
        out[:H] = ((1.0 + tensor.to(torch.float64)) * NORM_SCALE - 1.0).to(tensor.dtype)
        return out
    for suffix, (source, target, placement) in SHAPES.items():
        if name.endswith(suffix):
            if tuple(tensor.shape) != source:
                raise ValueError(f"{name}: shape {tuple(tensor.shape)}, expected {source}")
            for axis, extent in enumerate(source):
                index = placement.get(axis, torch.arange(extent))
                shape = list(tensor.shape)
                shape[axis] = target[axis]
                tensor = torch.zeros(shape, dtype=tensor.dtype).index_copy_(axis, index, tensor)
            return tensor
    raise ValueError(f"{name}: no padding rule")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    config = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    text = config["text_config"]
    for key, value in SOURCE.items():
        if text.get(key) != value:
            raise ValueError(f"text_config.{key} is {text.get(key)}, expected {value}")
    args.output.mkdir(parents=True, exist_ok=False)

    text.update(TARGET)
    padded = {key: value for key, value in config.items() if key not in ("vision_config", "text_config")}
    padded.update(text)
    padded["architectures"] = ["Qwen3_5ForCausalLM"]
    padded["tie_word_embeddings"] = config.get("tie_word_embeddings", text.get("tie_word_embeddings"))
    (args.output / "config.json").write_text(json.dumps(padded, indent=2), encoding="utf-8")

    weight_map: dict[str, str] = {}
    shards = sorted(args.source.glob("*.safetensors"))
    for number, shard in enumerate(shards, 1):
        tensors = {}
        with safe_open(shard, "pt") as reader:
            for key in reader.keys():
                if key.startswith(PREFIX):
                    name = key[len(PREFIX):]
                    tensors["model." + name] = pad(name, reader.get_tensor(key))
        if not tensors:
            continue
        filename = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensors, args.output / filename, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, filename))
        print(f"{filename}: {len(tensors)} tensors", flush=True)
    (args.output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8")

    for name in ("tokenizer.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy2(args.source / name, args.output / name)
    # The engine requires the Qwen prefix semantics spelled out; an export may omit add_bos_token.
    tokenizer = json.loads((args.source / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tokenizer.setdefault("add_bos_token", False) or tokenizer.get("add_prefix_space", True):
        raise ValueError("tokenizer_config.json does not have Qwen prefix semantics")
    (args.output / "tokenizer_config.json").write_text(
        json.dumps(tokenizer, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
