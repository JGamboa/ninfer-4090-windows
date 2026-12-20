"""Muse Glimmer DFlash2 drafter conversion: the `dflash2` component of the Muse artifact.

Synthetic checkpoint with the real drafter geometry rules (D128, 32/8 heads, two taps of width 16,
selector rank 256) at toy hidden/vocabulary sizes. The byte contract follows the Qwen DFlash2
precedent: fq4 matrices are exact imports (packed codes + packed scale/offset words), convolution,
selector and norms are the source BF16 bytes, the context K/V parameters share the K/V bytes.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

from safetensors.torch import save_file
import pytest
import torch

from tools.artifact.layouts import fq4_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts

from .test_muse_glimmer import (
    D,
    H,
    I,
    VOCAB,
    _convert,
    _fq4_tensors,
    _write_checkpoint,
)

HEADS_D, KV_D = 32, 8  # the drafter attention geometry is fixed
LAYERS_D = 2
TAPS = [0, 1]  # target block ids of the toy target (2 layers)
RANK = 256
FQ4 = "fq4_g256_fp16"


def _drafter_config(**override) -> dict:
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": LAYERS_D,
        "num_attention_heads": HEADS_D,
        "num_key_value_heads": KV_D,
        "head_dim": D,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": VOCAB,
        "max_position_embeddings": 4096,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": False,
        "num_target_layers": 2,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 7,
            "target_layer_ids": TAPS,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": RANK,
            "selector_top_k": 16,
        },
        "sliding_window": 2048,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * LAYERS_D,
    }
    config.update(override)
    return config


def _write_drafter(root: Path, **override) -> dict:
    rng = torch.Generator().manual_seed(17)
    tensors = {}
    tensors.update(_fq4_tensors(rng, "fc", H, len(TAPS) * H))
    tensors["hidden_norm.weight"] = torch.randn(H, generator=rng).to(torch.bfloat16)
    tensors["norm.weight"] = torch.randn(H, generator=rng).to(torch.bfloat16)
    groups = H // 16
    for i in range(LAYERS_D):
        p = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[p + norm + ".weight"] = torch.randn(H, generator=rng).to(torch.bfloat16)
        for norm in ("q_norm", "k_norm"):
            tensors[p + "self_attn." + norm + ".weight"] = torch.randn(D, generator=rng).to(
                torch.bfloat16
            )
        for module, n, k in (
            ("self_attn.q_proj", HEADS_D * D, H),
            ("self_attn.k_proj", KV_D * D, H),
            ("self_attn.v_proj", KV_D * D, H),
            ("self_attn.o_proj", H, HEADS_D * D),
            ("mlp.gate_proj", I, H),
            ("mlp.up_proj", I, H),
            ("mlp.down_proj", H, I),
        ):
            tensors.update(_fq4_tensors(rng, p + module, n, k))
        for branch in ("attention_conv", "mlp_conv"):
            tensors[p + branch + ".base_kernel"] = torch.randn(2, 2, H, generator=rng).to(
                torch.bfloat16
            )
            tensors[p + branch + ".kernel_projection.weight"] = torch.randn(
                4 * groups, H, generator=rng
            ).to(torch.bfloat16)
    tensors["candidate_selector.hidden_projection.weight"] = torch.randn(RANK, H, generator=rng).to(
        torch.bfloat16
    )
    for role in ("predecessor_codebook", "successor_codebook"):
        tensors["candidate_selector." + role] = torch.randn(VOCAB, RANK, generator=rng).to(
            torch.bfloat16
        )
    save_file(tensors, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps(_drafter_config(**override)))
    return tensors


def _prepare(tmp_path: Path, **override):
    source = tmp_path / "src"
    source.mkdir()
    text_tensors = _write_checkpoint(source)
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    tensors = _write_drafter(drafter, **override)
    return source, drafter, text_tensors, tensors


def _convert_both(source, drafter, output, *extra):
    return _convert(
        source, output, "--components", "text,dflash2", "--source", f"dflash2={drafter}", *extra
    )


def test_drafter_component_bytes_and_records(tmp_path):
    source, drafter, _, tensors = _prepare(tmp_path)
    output = tmp_path / "muse_dflash2.ninfer"
    result = _convert_both(source, drafter, output, "--name", "muse-dflash2-test")
    assert result.returncode == 0, result.stderr
    with Artifact(output) as artifact:
        directory = artifact.directory
        assert set(directory.components) == {"text", "dflash2"}
        record = directory.components["dflash2"]
        assert record["target"] == "text"
        config = record["config"]
        assert config["architectures"] == ["DFlash2DraftModel"]
        assert config["rope_parameters"] == {"rope_theta": 500000.0}
        assert config["rms_norm_eps"] == pytest.approx(1e-5)
        assert config["layer_types"] == ["sliding_attention"] * LAYERS_D
        assert config["sliding_window"] == 2048
        draft = config["dflash_config"]
        assert draft["target_layer_ids"] == TAPS and draft["mask_token_id"] == 7
        assert (draft["conv_kernel_size"], draft["conv_group_size"]) == (2, 16)
        assert (draft["selector_rank"], draft["selector_top_k"]) == (RANK, 16)
        assert draft["embedding_norm"] is False

        def single(name):
            (part,) = binding_parts(directory.bindings[name], artifact.by_id)
            return part

        # BF16 tensors are the source bytes.
        for name, source_name in [
            ("dflash2/context_norm", "hidden_norm.weight"),
            ("dflash2/final_norm", "norm.weight"),
            ("dflash2/candidate_selector/hidden_projection", "candidate_selector.hidden_projection.weight"),
            ("dflash2/candidate_selector/predecessor_codebook", "candidate_selector.predecessor_codebook"),
            ("dflash2/candidate_selector/successor_codebook", "candidate_selector.successor_codebook"),
            ("dflash2/layers/1/input_norm", "layers.1.input_layernorm.weight"),
            ("dflash2/layers/0/attention/query_norm", "layers.0.self_attn.q_norm.weight"),
            ("dflash2/layers/1/attention/key_norm", "layers.1.self_attn.k_norm.weight"),
            ("dflash2/layers/0/attention_conv/base_kernel", "layers.0.attention_conv.base_kernel"),
            ("dflash2/layers/1/mlp_conv/base_kernel", "layers.1.mlp_conv.base_kernel"),
            ("dflash2/layers/1/mlp_conv/kernel_projection", "layers.1.mlp_conv.kernel_projection.weight"),
        ]:
            part = single(name)
            obj = artifact.object(part[0])
            assert obj.format == "bf16", name
            assert tuple(obj.shape) == tuple(tensors[source_name].shape), name
            assert artifact.read_object(part[0]) == tensors[source_name].view(torch.int16).numpy().tobytes(), name

        # fq4 matrices: code plane == weight_packed, group words == scale | offset << 16.
        for name, module in [
            ("dflash2/feature_projection", "fc"),
            ("dflash2/layers/1/attention/output", "layers.1.self_attn.o_proj"),
            ("dflash2/layers/0/mlp/down", "layers.0.mlp.down_proj"),
        ]:
            parent, begin, end = single(name)
            obj = artifact.object(parent)
            assert obj.format == FQ4, name
            packed = tensors[module + ".weight_packed"]
            n, k = packed.shape[0], packed.shape[1] * 2
            g = fq4_geometry(FQ4, obj.shape)
            row0 = begin // k
            payload = artifact.read_object(parent)
            codes = payload[row0 * g.code_row_bytes : (row0 + n) * g.code_row_bytes]
            assert codes == packed.numpy().tobytes(), name
            scale, offset = tensors[module + ".weight_scale"], tensors[module + ".weight_offset"]
            for r in (0, n - 1):
                for gr in range(k // 256):
                    (word,) = struct.unpack_from(
                        "<I", payload, g.scale_plane_offset + ((row0 + r) * g.groups_per_row + gr) * 4
                    )
                    s = int(scale[r, gr].view(torch.int16)) & 0xFFFF
                    o = int(offset[r, gr].view(torch.int16)) & 0xFFFF
                    assert word == s | (o << 16), (name, r, gr)

        # q/k/v share one parent; context_key/value are the same bytes as key/value.
        q, kk, v = (single(f"dflash2/layers/0/attention/{r}") for r in ("query", "key", "value"))
        assert q[0] == kk[0] == v[0]
        assert single("dflash2/layers/0/attention/context_key") == kk
        assert single("dflash2/layers/0/attention/context_value") == v
        assert single("dflash2/layers/0/mlp/gate")[0] == single("dflash2/layers/0/mlp/up")[0]

        uses = {(u["parameter"], u["input"]): u["activation_policy"] for u in directory.uses}
        assert uses[("text/output_head", "dflash2/final_hidden")] == "AllowA8"
        assert uses[("dflash2/feature_projection", "dflash2/target_features")] == "AllowA8"
        assert uses[("dflash2/layers/0/attention/context_key", "dflash2/context_input")] == "AllowA8"
        assert uses[("dflash2/layers/0/attention/query", "dflash2/layers/0/query_projection_input")] == "AllowA8"
        assert uses[("dflash2/layers/1/mlp/down", "dflash2/layers/1/mlp_product")] == "AllowA8"
        assert ("dflash2/layers/0/attention_conv/kernel_projection",
                "dflash2/layers/0/attention_conv_input") in uses
        assert uses[("dflash2/candidate_selector/hidden_projection", "dflash2/final_hidden")] != "AllowA8"


def test_text_only_artifact_is_unchanged_by_the_drafter_support(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    _write_checkpoint(source)
    result = _convert(source, tmp_path / "text.ninfer")
    assert result.returncode == 0, result.stderr
    with Artifact(tmp_path / "text.ninfer") as artifact:
        assert set(artifact.directory.components) == {"text"}
        assert not any(n.startswith("dflash2/") for n in artifact.directory.bindings)


def test_drafter_requires_its_source(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    _write_checkpoint(source)
    result = _convert(source, tmp_path / "x.ninfer", "--components", "text,dflash2")
    assert result.returncode != 0 and "dflash2" in result.stderr


@pytest.mark.parametrize(
    "override, message",
    [
        ({"layer_types": ["sliding_attention", "full_attention"]}, "sliding_attention"),
        ({"num_attention_heads": 16}, "geometry"),
        ({"hidden_size": H * 2}, "hidden_size"),
        ({"dflash_config": {**_drafter_config()["dflash_config"], "mask_token_id": VOCAB}}, "mask token"),
        ({"dflash_config": {**_drafter_config()["dflash_config"], "target_layer_ids": [0, 5]}}, "target_layer_ids"),
    ],
)
def test_drafter_config_is_validated(tmp_path, override, message):
    source, drafter, _, _ = _prepare(tmp_path, **override)
    result = _convert_both(source, drafter, tmp_path / "bad.ninfer")
    assert result.returncode != 0 and message in result.stderr, result.stderr
