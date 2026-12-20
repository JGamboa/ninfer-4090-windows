"""Muse Glimmer INT4 conversion: fq4 format registration, codec and a synthetic checkpoint."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from safetensors.torch import load_file, save_file
import pytest
import torch

from tools.artifact.codecs.fq4 import (
    decode_fq4_words,
    dequantize_fq4,
    encode_fq4,
    pack_fq4_codes,
    pack_fq4_words,
    unpack_fq4_codes,
)
from tools.artifact.layouts import encoded_size, fq4_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer

FQ4 = "fq4_g256_fp16"
PREFIX = muse_glimmer.FILE_PREFIX
H, I, HEADS, KV, D, LAYERS, VOCAB = 256, 512, 2, 1, 128, 2, 32


def _fq4_tensors(rng, name, n, k):
    """Random packed codes and group planes, as a checkpoint stores one module."""
    packed = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.int32).to(torch.uint8)
    scale = (torch.rand(n, k // 256, generator=rng) * 0.05 + 1e-3).to(torch.float16)
    offset = (torch.rand(n, k // 256, generator=rng) * 3 - 9).to(torch.float16)
    return {
        name + ".weight_packed": packed,
        name + ".weight_scale": scale,
        name + ".weight_offset": offset,
    }


def _write_checkpoint(root: Path) -> dict:
    rng = torch.Generator().manual_seed(5)
    tensors = {}
    text = "model.language_model."
    tensors.update(_fq4_tensors(rng, text + "embed_tokens", VOCAB, H))
    tensors.update(_fq4_tensors(rng, "lm_head", VOCAB, H))
    tensors[text + "norm.weight"] = torch.randn(H, generator=rng).to(torch.bfloat16)
    for i in range(LAYERS):
        p = f"{text}layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[p + norm + ".weight"] = torch.randn(H, generator=rng).to(torch.bfloat16)
        for module, n, k in (
            ("self_attn.q_proj", HEADS * D, H),
            ("self_attn.k_proj", KV * D, H),
            ("self_attn.v_proj", KV * D, H),
            ("self_attn.gate_proj", HEADS * D, H),
            ("self_attn.o_proj", H, HEADS * D),
            ("mlp.gate_proj", I, H),
            ("mlp.up_proj", I, H),
            ("mlp.down_proj", H, I),
        ):
            tensors.update(_fq4_tensors(rng, p + module, n, k))
    # A vision tensor in the last shard must be ignored by the text conversion.
    vision = {"model.vision_tower.layers.0.attn.q_proj.weight_packed": torch.zeros(4, 8, dtype=torch.uint8)}
    names = sorted(tensors)
    first = {k: tensors[k] for k in names[: len(names) // 2]}
    second = {k: tensors[k] for k in names[len(names) // 2 :]}
    save_file(first, str(root / "model-00001-of-00003.safetensors"))
    save_file(second, str(root / "model-00002-of-00003.safetensors"))
    save_file(vision, str(root / "model-00003-of-00003.safetensors"))
    weight_map = {k: "model-00001-of-00003.safetensors" for k in first}
    weight_map.update({k: "model-00002-of-00003.safetensors" for k in second})
    weight_map.update({k: "model-00003-of-00003.safetensors" for k in vision})
    (root / (PREFIX + "model.safetensors.index.json")).write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    theta = [500000.0, 0]
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV,
            "head_dim": D,
            "vocab_size": VOCAB,
            "max_position_embeddings": 4096,
            "hidden_activation": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": theta,
            "sliding_window": 64,
            "rms_norm_eps": 1e-05,
            "post_norm_eps": 1e-08,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
        },
    }
    (root / (PREFIX + "config.json")).write_text(json.dumps(config))
    (root / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {f"t{i}": i for i in range(VOCAB)}}})
    )
    (root / "tokenizer_config.json").write_text("{}")
    (root / "generation_config.json").write_text('{"top_k": 64}')
    (root / (PREFIX + "chat_template.jinja")).write_text("{{ messages }}")
    return tensors


def _f16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


# ---- format, layout and codec -------------------------------------------------------------------


def test_fq4_layout_known_bytes_and_alignment():
    g = fq4_geometry(FQ4, (3, 512))
    assert (g.code_row_bytes, g.scale_row_bytes, g.code_plane_bytes) == (256, 8, 768)
    assert (g.scale_plane_offset, g.scale_plane_bytes, g.payload_bytes) == (768, 24, 792)
    assert encoded_size("fq4_row_k256_v1", FQ4, (3, 512)) == 792
    # The scale plane moves to the next 256-byte boundary when the code plane is not aligned.
    g = fq4_geometry(FQ4, (5, 256))
    assert (g.code_plane_bytes, g.scale_plane_offset, g.payload_bytes) == (640, 768, 788)
    with pytest.raises(ValueError):
        fq4_geometry(FQ4, (4, 128))
    with pytest.raises(ValueError):
        encoded_size("row_split_k128_v1", FQ4, (4, 256))


def test_fq4_codec_round_trip_and_independent_decode():
    rng = torch.Generator().manual_seed(3)
    n, k = 4, 512
    tensors = _fq4_tensors(rng, "m", n, k)
    packed = tensors["m.weight_packed"]
    words = pack_fq4_words(tensors["m.weight_scale"], tensors["m.weight_offset"])
    payload = encode_fq4(packed, words, (n, k))
    g = fq4_geometry(FQ4, (n, k))
    assert len(payload) == g.payload_bytes
    # Byte-level layout: the code plane is the checkpoint's bytes and the group word is little
    # endian scale | offset << 16.
    assert payload[: g.code_plane_bytes] == packed.numpy().tobytes()
    assert set(payload[g.code_plane_bytes : g.scale_plane_offset]) <= {0}
    row, group = 2, 1
    (word,) = struct.unpack_from(
        "<I", payload, g.scale_plane_offset + (row * g.groups_per_row + group) * 4
    )
    assert _f16(word & 0xFFFF) == float(tensors["m.weight_scale"][row, group])
    assert _f16(word >> 16) == float(tensors["m.weight_offset"][row, group])
    got_packed, got_words = decode_fq4_words(payload, (n, k))
    assert torch.equal(got_packed, packed) and torch.equal(got_words, words)
    assert torch.equal(pack_fq4_codes(unpack_fq4_codes(packed)), packed)
    # Scalar oracle of the checkpoint's dequantization expression.
    dense = dequantize_fq4(payload, (n, k))
    for r, c in ((0, 0), (1, 1), (3, 255), (3, 256), (2, 511)):
        byte = int(packed[r, c // 2])
        q = byte >> 4 if c & 1 else byte & 15
        scale = torch.tensor(float(tensors["m.weight_scale"][r, c // 256]), dtype=torch.float32)
        offset = torch.tensor(float(tensors["m.weight_offset"][r, c // 256]), dtype=torch.float32)
        assert dense[r, c] == (torch.tensor(float(q)) + offset) * scale


def test_fq4_codec_rejects_invalid_words():
    packed = torch.zeros(1, 128, dtype=torch.uint8)
    scale = torch.zeros(1, 1, dtype=torch.float16)  # scale 0 is outside the format
    offset = torch.zeros(1, 1, dtype=torch.float16)
    with pytest.raises(ValueError):
        encode_fq4(packed, pack_fq4_words(scale, offset), (1, 256))
    with pytest.raises(ValueError):
        pack_fq4_codes(torch.full((1, 4), 16, dtype=torch.uint8))


# ---- conversion of a synthetic checkpoint -------------------------------------------------------


def _convert(source: Path, output: Path, *extra: str):
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [
            sys.executable, "-B", "-m", "tools.convert",
            "--model", str(source),
            "--recipe", "muse_glimmer_1_5_int4",
            "--out", str(output),
            "--device", "cpu",
            "--rows-per-chunk", "7",
            *extra,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def _expected_encoded(tensors, module, rows):
    """Independent expected payload rows of one module from the raw source tensors."""
    packed = tensors[module + ".weight_packed"][rows[0] : rows[1]]
    scale = tensors[module + ".weight_scale"][rows[0] : rows[1]]
    offset = tensors[module + ".weight_offset"][rows[0] : rows[1]]
    words = [
        [
            int(scale[r, g].view(torch.int16)) & 0xFFFF
            | (int(offset[r, g].view(torch.int16)) & 0xFFFF) << 16
            for g in range(scale.shape[1])
        ]
        for r in range(scale.shape[0])
    ]
    return packed.numpy().tobytes(), words


def test_convert_synthetic_checkpoint_bytes_and_records(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    tensors = _write_checkpoint(source)
    output = tmp_path / "muse.ninfer"
    result = _convert(source, output, "--name", "muse-test")
    assert result.returncode == 0, result.stderr
    with Artifact(output) as artifact:
        directory = artifact.directory
        assert set(directory.components) == {"text"}
        config = directory.components["text"]["config"]
        assert config["architectures"] == ["MuseGlimmerForCausalLM"]
        assert config["layer_rope_theta"] == [500000.0, 0.0]
        assert config["layer_types"] == ["sliding_attention", "full_attention"]
        assert (config["post_norm_eps"], config["rms_norm_eps"]) == (1e-08, 1e-05)
        assert config["output_multiplier"] == 0.19611613513818404
        assert config["final_logit_softcapping"] == 20.0 and config["qk_scale_factor"] == 3.87
        resources = directory.components["text"]["resources"]
        assert artifact.read_object(resources["chat_template.jinja"]) == b"{{ messages }}"
        assert artifact.read_object(resources["generation_config.json"]) == b'{"top_k": 64}'

        modules = {
            "text/token_embedding": "model.language_model.embed_tokens",
            "text/output_head": "lm_head",
        }
        shapes = {"text/token_embedding": (VOCAB, H), "text/output_head": (VOCAB, H)}
        for i in range(LAYERS):
            p = f"text/layers/{i}/"
            s = f"model.language_model.layers.{i}."
            for role, module, shape in (
                ("attention/query", "self_attn.q_proj", (HEADS * D, H)),
                ("attention/key", "self_attn.k_proj", (KV * D, H)),
                ("attention/value", "self_attn.v_proj", (KV * D, H)),
                ("attention/gate", "self_attn.gate_proj", (HEADS * D, H)),
                ("attention/output", "self_attn.o_proj", (H, HEADS * D)),
                ("mlp/gate", "mlp.gate_proj", (I, H)),
                ("mlp/up", "mlp.up_proj", (I, H)),
                ("mlp/down", "mlp.down_proj", (H, I)),
            ):
                modules[p + role] = s + module
                shapes[p + role] = shape
        parents = {}
        for name, module in modules.items():
            n, k = shapes[name]
            (part,) = binding_parts(directory.bindings[name], artifact.by_id)
            parent_id, begin, end = part
            assert (end - begin) == n * k and begin % k == 0
            parents[name] = parent_id
            obj = artifact.object(parent_id)
            assert obj.format == FQ4 and obj.layout == "fq4_row_k256_v1"
            g = fq4_geometry(FQ4, obj.shape)
            payload = artifact.read_object(parent_id)
            row0 = begin // k
            codes, words = _expected_encoded(tensors, module, (0, n))
            got_codes = payload[row0 * g.code_row_bytes : (row0 + n) * g.code_row_bytes]
            assert got_codes == codes, name
            for r in range(n):
                for gr in range(k // 256):
                    (word,) = struct.unpack_from(
                        "<I",
                        payload,
                        g.scale_plane_offset + ((row0 + r) * g.groups_per_row + gr) * 4,
                    )
                    assert word == words[r][gr], (name, r, gr)
        # Parents per layer: q/k/v/gate, o, gate/up, down.
        for i in range(LAYERS):
            p = f"text/layers/{i}/"
            attention = {parents[p + "attention/" + r] for r in ("query", "key", "value", "gate")}
            assert len(attention) == 1
            assert artifact.object(attention.pop()).shape == (2 * HEADS * D + 2 * KV * D, H)
            assert parents[p + "mlp/gate"] == parents[p + "mlp/up"]
            assert artifact.object(parents[p + "mlp/gate"]).shape == (2 * I, H)
            starts = [
                binding_parts(directory.bindings[p + "attention/" + r], artifact.by_id)[0][1] // H
                for r in ("query", "key", "value", "gate")
            ]
            assert starts == [0, HEADS * D, HEADS * D + KV * D, HEADS * D + 2 * KV * D]
        assert len(set(parents.values())) == 2 + LAYERS * 4 and len(
            {v for k, v in parents.items() if "layers" not in k}
        ) == 2

        # Norms: BF16 words equal to the source bit for bit.
        norms = {"text/final_norm": "model.language_model.norm.weight"}
        for i in range(LAYERS):
            for role, source_name in (
                ("input_norm", "input_layernorm"),
                ("post_attention_norm", "post_attention_layernorm"),
                ("pre_feedforward_norm", "pre_feedforward_layernorm"),
                ("post_feedforward_norm", "post_feedforward_layernorm"),
            ):
                norms[f"text/layers/{i}/{role}"] = (
                    f"model.language_model.layers.{i}.{source_name}.weight"
                )
        for name, source_name in norms.items():
            (part,) = binding_parts(directory.bindings[name], artifact.by_id)
            obj = artifact.object(part[0])
            assert obj.format == "bf16" and obj.shape == (H,)
            assert artifact.read_object(part[0]) == tensors[source_name].view(torch.int16).numpy().tobytes()

        # Uses: every projection input grants A8; the embedding has none.
        uses = {(u["parameter"], u["input"]): u["activation_policy"] for u in directory.uses}
        assert not any(k[0] == "text/token_embedding" for k in uses)
        assert uses[("text/output_head", "text/final_hidden")] == "AllowA8"
        for i in range(LAYERS):
            p = f"text/layers/{i}/"
            for role in ("query", "key", "value", "gate"):
                assert uses[(p + "attention/" + role, p + "mixer_input")] == "AllowA8"
            assert uses[(p + "attention/output", p + "attention/gated_output")] == "AllowA8"
            for role in ("gate", "up"):
                assert uses[(p + "mlp/" + role, p + "ffn_input")] == "AllowA8"
            assert uses[(p + "mlp/down", p + "mlp/product")] == "AllowA8"
        assert all(v == "AllowA8" for k, v in uses.items())
        assert len(uses) == 1 + LAYERS * (4 + 1 + 2 + 1)
        assert directory.metadata == {"name": "muse-test"}


def test_recipe_rejects_a16_only_fq4(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    _write_checkpoint(source)
    recipe = tmp_path / "recipe.py"
    recipe.write_text(
        "from tools.convert.muse_glimmer import muse_glimmer_1_5_int4\n"
        "def configure(model, recipe, sources):\n"
        "    muse_glimmer_1_5_int4(model, recipe, sources)\n"
        "    recipe.assign('text/layers/0/mlp/down', activation_policy='A16Only')\n"
    )
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tools.convert", "--model", str(source),
         "--recipe", str(recipe), "--out", str(tmp_path / "bad.ninfer"), "--device", "cpu"],
        cwd=root, capture_output=True, text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode != 0 and "requires INT8 activations" in result.stderr


def test_vision_component_is_not_mapped_yet(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    _write_checkpoint(source)
    result = _convert(source, tmp_path / "v.ninfer", "--components", "text,vision")
    assert result.returncode != 0 and "vision encoder" in result.stderr


def test_bf16_dequantized_values_equal_checkpoint_expression(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    tensors = _write_checkpoint(source)
    from tools.convert.sources.safetensors import SafetensorsSource

    with muse_glimmer.MuseSource(source) as store:
        logical = muse_glimmer.fq4_source(
            store, "model.language_model.layers.1.mlp.down_proj", (H, I)
        )
        values = logical.values(5 * I + 3, 9 * I + 100)
    m = "model.language_model.layers.1.mlp.down_proj"
    q = unpack_fq4_codes(tensors[m + ".weight_packed"]).float().reshape(H, I // 256, 256)
    expected = (
        (q + tensors[m + ".weight_offset"].float()[..., None])
        * tensors[m + ".weight_scale"].float()[..., None]
    ).reshape(-1).to(torch.bfloat16)
    assert torch.equal(values, expected[5 * I + 3 : 9 * I + 100])


# ---- the real artifact (opt-in: MUSE_SOURCE=<checkpoint dir> MUSE_ARTIFACT=<.ninfer>) -----------


@pytest.mark.skipif(
    not (os.environ.get("MUSE_SOURCE") and os.environ.get("MUSE_ARTIFACT")),
    reason="set MUSE_SOURCE and MUSE_ARTIFACT to verify a converted Muse artifact",
)
def test_real_artifact_matches_source_shards():
    import numpy as np
    from safetensors import safe_open

    source = Path(os.environ["MUSE_SOURCE"])
    weight_map = json.loads(
        (source / (PREFIX + "model.safetensors.index.json")).read_text()
    )["weight_map"]
    handles = {}

    def tensor(name):
        file = weight_map[name]
        if file not in handles:
            handles[file] = safe_open(str(source / file), framework="pt")
        value = handles[file].get_tensor(name)
        return value.view(torch.int16).numpy() if value.dtype == torch.bfloat16 else value.numpy()

    def module_of(name):
        if name == "text/token_embedding":
            return "model.language_model.embed_tokens"
        if name == "text/output_head":
            return "lm_head"
        layer, role = name.split("/layers/")[1].split("/", 1)
        mapped = {
            "attention/query": "self_attn.q_proj", "attention/key": "self_attn.k_proj",
            "attention/value": "self_attn.v_proj", "attention/gate": "self_attn.gate_proj",
            "attention/output": "self_attn.o_proj", "mlp/gate": "mlp.gate_proj",
            "mlp/up": "mlp.up_proj", "mlp/down": "mlp.down_proj",
        }[role]
        return f"model.language_model.layers.{layer}.{mapped}"

    checked = {"fq4": 0, "bf16": 0}
    with Artifact(os.environ["MUSE_ARTIFACT"]) as artifact:
        config = artifact.directory.components["text"]["config"]
        for name, binding in artifact.directory.bindings.items():
            (parent_id, begin, end), = binding_parts(binding, artifact.by_id)
            obj = artifact.object(parent_id)
            if obj.format == "bf16":
                if name == "text/final_norm":
                    source_name = "model.language_model.norm.weight"
                else:
                    layer, role = name.split("/layers/")[1].split("/", 1)
                    source_name = f"model.language_model.layers.{layer}." + {
                        "input_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
                        "pre_feedforward_norm": "pre_feedforward_layernorm",
                        "post_feedforward_norm": "post_feedforward_layernorm",
                    }[role] + ".weight"
                expected = tensor(source_name)
                assert artifact.read_object(parent_id) == expected.tobytes(), name
                checked["bf16"] += 1
                continue
            module = module_of(name)
            packed = tensor(module + ".weight_packed")
            scale = tensor(module + ".weight_scale").view(np.uint16).astype(np.uint32)
            offset = tensor(module + ".weight_offset").view(np.uint16).astype(np.uint32)
            words = scale | (offset << 16)
            n, k = packed.shape[0], packed.shape[1] * 2
            g = fq4_geometry(FQ4, obj.shape)
            assert obj.shape[1] == k and begin % k == 0 and end - begin == n * k, name
            row0 = begin // k
            payload = artifact.read_object(parent_id)
            code_plane = np.frombuffer(payload, np.uint8, g.code_plane_bytes).reshape(g.n, k // 2)
            word_plane = np.frombuffer(
                payload, np.uint32, g.n * g.groups_per_row, g.scale_plane_offset
            ).reshape(g.n, g.groups_per_row)
            assert np.array_equal(code_plane[row0 : row0 + n], packed), name
            assert np.array_equal(word_plane[row0 : row0 + n], words), name
            assert not payload[g.code_plane_bytes : g.scale_plane_offset].strip(b"\0"), name
            checked["fq4"] += 1
        assert checked == {"fq4": 52 * 8 + 2, "bf16": 52 * 4 + 1}
        assert config["num_hidden_layers"] == 52 and config["vocab_size"] == 202048


@pytest.mark.skipif(
    not os.environ.get("MUSE_CPP_TEST"),
    reason="set MUSE_CPP_TEST to the built ninfer_muse_artifact_test executable",
)
def test_cpp_artifact_contract_on_synthetic_checkpoint(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    _write_checkpoint(source)
    output = tmp_path / "muse.ninfer"
    assert _convert(source, output).returncode == 0
    result = subprocess.run(
        [os.environ["MUSE_CPP_TEST"], str(output), str(source)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK muse artifact" in result.stdout
