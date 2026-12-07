from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
from safetensors.torch import save_file
import pytest
import torch

from tools.artifact.codecs.direct import decode_direct
from tools.artifact.codecs.iq4_nl import decode_iq4_nl_words, dequantize_iq4_nl_words
from tools.artifact.formats import decode_e4m3fn_word
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import official_recipes
from tools.convert import qwen4
from tools.convert.__main__ import main as convert_main
from tools.convert.pipeline import convert
from tools.convert.quantization import fp8_row, fp8_tensor
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

from . import qwen4_fixtures as fx

# transformers modeling_qwen4_moe (_build_layer_multipliers, _find_nth_prime_after) evaluated at
# the real Qwen/Qwen4-35B-A3B configuration for sorted PLE layer indices 0 and 1.
REAL_RAW = {
    "vocab_size": 248320,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10_000_000,
    "make_ngram_vocab_size_divisible_by": 512,
    "seed": 1234,
}
REAL_HASH = {
    0: {
        "multipliers": [23703573157769, 20109073645365, 8052911324071],
        "first_sizes": [10000019, 10000079, 10000103],
        "last_size": 10000339,
        "last_offset": 150002747,
        "table_rows": 160003584,
    },
    1: {
        "multipliers": [3352040966061, 19752442147475, 10742103100073],
        "first_sizes": [10000349, 10000357, 10000363],
        "last_size": 10000651,
        "last_offset": 150007203,
        "table_rows": 160008192,
    },
}


@pytest.mark.parametrize("index", [0, 1])
def test_ple_hash_constants_match_the_transformers_reference(index):
    result = qwen4.ple_hash_constants(REAL_RAW, index)
    expected = REAL_HASH[index]
    assert result["multipliers"] == expected["multipliers"]
    assert result["head_vocab_sizes"][:3] == expected["first_sizes"]
    assert result["head_vocab_sizes"][-1] == expected["last_size"]
    assert result["head_offsets"][-1] == expected["last_offset"]
    assert result["table_rows"] == expected["table_rows"]
    assert len(result["head_vocab_sizes"]) == 16
    # The real table: 128 shards of ceil(rows / 128) rows by ple_embed_dim / 16 columns.
    assert result["table_rows"] % 128 == 0


def test_real_config_parses_to_the_runtime_architecture():
    real = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 40,
            "max_position_embeddings": 1048576,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(40)
            ],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "output_gate_type": "sigmoid",
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 128,
            "mtp_num_hidden_layers": 1,
        },
    }
    config = qwen4.text_config(real)
    assert config["architectures"] == ["Qwen4MoeForCausalLM"]
    assert config["rope_parameters"]["mrope_section"] == [11, 11, 10]
    [layer] = config["ple_layers"]
    assert layer["layer"] == 1
    assert layer["table_rows"] == REAL_HASH[0]["table_rows"]
    assert layer["multipliers"] == REAL_HASH[0]["multipliers"]


def test_config_rejects_other_mathematics():
    base = fx.config()
    for key, value in (
        ("output_gate_type", "silu"),
        ("norm_topk_prob", False),
        ("indexer_kv_heads", 2),
        ("ple_layer_ids", [2]),  # the PLE block must be linear attention
        ("ple_layer_ids", [3]),
        ("eos_token_id", [3]),
    ):
        bad = deepcopy(base)
        bad["text_config"][key] = value
        with pytest.raises(ValueError):
            qwen4.text_config(bad)
    bad = deepcopy(base)
    bad["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    with pytest.raises(ValueError):
        qwen4.text_config(bad)


def _values(model, name):
    parameter = model.parameters[name]
    return parameter.source.values().reshape(parameter.shape)


def test_mapping_follows_the_checkpoint_layout(tmp_path):
    checkpoint = fx.tensors()
    fx.write_checkpoint(tmp_path / "ckpt", tensor_values=checkpoint)
    lm = "model.language_model."
    with SafetensorsSource(tmp_path / "ckpt") as source:
        model = qwen4.build_model(source, components=("text", "mtp", "vision"))
        config = model.config
        assert config["model_type"] == "qwen4_moe_text"
        [record] = config["ple_layers"]
        assert record["table_shards"] == fx.SHARDS
        assert "num_experts" in config and config["hc_count"] == fx.S

        # Fused experts: expert-major gate/up halves and down slices of the stored tensors.
        gate_up = checkpoint[lm + "layers.1.mlp.experts.gate_up_proj"]
        down = checkpoint[lm + "layers.1.mlp.experts.down_proj"]
        w = fx.EXPERT_WIDTH
        for e in range(fx.EXPERTS):
            p = f"text/layers/1/moe/experts/{e}/"
            assert torch.equal(_values(model, p + "gate"), gate_up[e, :w].float().bfloat16())
            assert torch.equal(_values(model, p + "up"), gate_up[e, w:].float().bfloat16())
            assert torch.equal(_values(model, p + "down"), down[e])
        # Gated attention query/gate interleave per head.
        q_proj = checkpoint[lm + "layers.1.self_attn.q_proj.weight"].reshape(2, 2, 8, fx.H)
        assert torch.equal(_values(model, "text/layers/1/attention/query"), q_proj[:, 0].reshape(16, fx.H))
        assert torch.equal(_values(model, "text/layers/1/attention/gate"), q_proj[:, 1].reshape(16, fx.H))
        # The QSA indexer projection splits into four query heads then one key head.
        index = checkpoint[lm + "layers.1.self_attn.indexer.index_qk_proj.weight"]
        assert torch.equal(_values(model, "text/layers/1/attention/index_query"), index[:8])
        assert torch.equal(_values(model, "text/layers/1/attention/index_key"), index[8:])
        # Gated DeltaNet axes and the transposed depthwise convolutions.
        qkv = checkpoint[lm + "layers.0.linear_attn.in_proj_qkv.weight"]
        assert torch.equal(_values(model, "text/layers/0/gdn/query"), qkv[:4])
        assert torch.equal(_values(model, "text/layers/0/gdn/key"), qkv[4:8])
        assert torch.equal(_values(model, "text/layers/0/gdn/value"), qkv[8:])
        conv = checkpoint[lm + "layers.0.linear_attn.conv1d.weight"]
        assert torch.equal(_values(model, "text/layers/0/gdn/convolution"), conv[:, 0, :].T)
        ple_conv = checkpoint[lm + "layers.0.ple.conv1d.weight"]
        assert torch.equal(
            _values(model, "text/layers/0/ple/convolution"), ple_conv[:, 0, :].T
        )
        # Norms are stored as the checkpoint's zero-centred (1 + w) weights, not folded.
        assert torch.equal(
            _values(model, "text/layers/0/mixer_residual/norm"),
            checkpoint[lm + "layers.0.attn_hyper_connection.hc_norm.weight"],
        )
        assert torch.equal(
            _values(model, "text/layers/1/attention/query_norm"),
            checkpoint[lm + "layers.1.self_attn.q_norm.weight"],
        )
        # Hyper-connection mixers: block and final.
        assert model.parameters["text/layers/1/ffn_residual/inject"].shape == (fx.S, fx.S * fx.H)
        assert "text/final_residual/inject" not in model.parameters
        assert model.parameters["text/final_residual/down"].inputs == ("text/final_residual/normalized_input",)
        # Qwen4 blocks carry no input/post-attention norm and the model no final_norm.
        assert not any(n.endswith(("/input_norm", "/post_attention_norm")) for n in model.parameters)
        assert "text/final_norm" not in model.parameters
        # PLE shards are mapped raw FP8 rows; the scale is its own BF16 value.
        shards = [model.parameters[f"text/layers/0/ple/table/{i}"] for i in range(fx.SHARDS)]
        assert all(s.direct_format == "fp8_e4m3fn" and s.mapped and not s.projection for s in shards)
        assert shards[0].shape == (fx.ple_geometry()["table_rows"] // fx.SHARDS, 2)
        assert model.parameters["text/layers/0/ple/table_scale"].shape == (1,)
        # MTP names and inputs.
        assert model.parameters["mtp/hidden_norm"].shape == (fx.S * fx.H,)
        assert model.parameters["mtp/embedding_projection"].inputs == ("mtp/normalized_embedding",)
        assert model.parameters["text/output_head"].inputs == ("text/final_hidden", "mtp/final_hidden")
        assert "mtp/final_residual/up" in model.parameters
        assert "vision/patch_embedding" in model.parameters


@pytest.mark.parametrize(
    "mutate, message",
    [
        ("multipliers", "differs from config-derived hash"),
        ("offsets", "differs from config-derived hash"),
        ("dtype", "expected BF16"),
        ("rows", "expected BF16"),
        ("parts", "n-gram table shards"),
    ],
)
def test_ple_table_checks_hash_buffers_and_shard_geometry(tmp_path, mutate, message):
    checkpoint = fx.tensors()
    config = fx.config()
    emb = "model.language_model.layers.0.ple.ple_embedding."
    if mutate == "multipliers":
        checkpoint[emb + "layer_multipliers"] = checkpoint[emb + "layer_multipliers"] + 2
    elif mutate == "offsets":
        checkpoint[emb + "ngram_heads_offsets"] = checkpoint[emb + "ngram_heads_offsets"] + 1
    elif mutate == "dtype":
        name = emb + "ngram_embedding.shard_1.weight"
        checkpoint[name] = checkpoint[name].float()
    elif mutate == "rows":
        name = emb + "ngram_embedding.shard_3.weight"
        checkpoint[name] = checkpoint[name][:-1]
    else:
        config["text_config"]["split_ngram_parts"] = 8
    fx.write_checkpoint(tmp_path / "ckpt", config_value=config, tensor_values=checkpoint)
    with SafetensorsSource(tmp_path / "ckpt") as source:
        with pytest.raises(ValueError, match=message):
            qwen4.build_model(source)


def test_buffers_are_optional_but_checked_when_present(tmp_path):
    checkpoint = fx.tensors()
    emb = "model.language_model.layers.0.ple.ple_embedding."
    for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        del checkpoint[emb + name]
    fx.write_checkpoint(tmp_path / "ckpt", tensor_values=checkpoint)
    with SafetensorsSource(tmp_path / "ckpt") as source:
        qwen4.build_model(source)


# --- per-tensor FP8 quantization -------------------------------------------------------------


def _all_bf16() -> torch.Tensor:
    words = torch.arange(0x10000, dtype=torch.int32).to(torch.int16)
    values = words.view(torch.bfloat16)
    return values[torch.isfinite(values)]


@pytest.mark.parametrize("scale_value", [1.0, 0.0625, 3.0])
def test_quantizer_matches_the_exact_e4m3fn_rounding_oracle(scale_value):
    # Every finite BF16 value, bounded to the E4M3FN range of the scale, against the
    # searchsorted nearest-even oracle of the row quantizer (an independent implementation).
    scale = torch.tensor([scale_value], dtype=torch.bfloat16)
    s32 = float(scale.float()[0])
    values = _all_bf16()
    values = values[values.float().abs() <= 448.0 * s32]
    words = fp8_tensor.quantize_fp8_scaled(values, scale).view(torch.uint8).numpy()
    quotient = (values.float().numpy() / np.float32(s32)).astype(np.float32)
    quotient = np.clip(quotient, -448.0, 448.0)
    expected = fp8_row._round_e4m3fn_rne(quotient)
    zero = quotient == 0
    # Signed zero keeps its sign in torch; the oracle records the sign bit the same way.
    assert np.array_equal(words[~zero], expected[~zero])
    assert np.array_equal(words[zero] & 0x7F, expected[zero] & 0x7F)


def test_quantizer_is_exact_on_representable_values_and_bounded_otherwise():
    words = torch.arange(256, dtype=torch.uint8)
    words = words[(words & 0x7F) != 0x7F]
    scale = torch.tensor([0.5], dtype=torch.bfloat16)
    decoded = torch.tensor([decode_e4m3fn_word(int(w)) for w in words], dtype=torch.float32)
    exact = (decoded * 0.5).to(torch.bfloat16)
    assert torch.equal(
        fp8_tensor.quantize_fp8_scaled(exact, scale).view(torch.uint8), words
    )
    # Away from the subnormal range the relative error is at most half an ulp (2^-4).
    generator = torch.Generator().manual_seed(3)
    values = (torch.randn(4096, generator=generator) * 0.1).to(torch.bfloat16)
    shared = fp8_tensor.SharedScale([_source(values)])
    s = shared.value()
    out = fp8_tensor.quantize_fp8_scaled(values, s)
    back = out.float() * s.float()
    big = values.float().abs() > float(s.float()) * 2.0**-6
    assert bool(((back - values.float()).abs()[big] <= values.float().abs()[big] * 2.0**-4).all())
    assert float(back.abs().max()) <= float(values.float().abs().max()) * (1 + 2.0**-4)


def _source(values):
    from tools.convert.sources.logical import array_source

    return array_source(values, "test")


@pytest.mark.parametrize("amax", [1e-30, 0.0123, 1.0, 448.0, 5.0e4, 3.0e38])
def test_scale_never_saturates_and_is_tight(amax):
    scale = fp8_tensor.bf16_ceil_scale(amax)
    s = float(scale.float()[0])
    assert s * 448.0 >= amax
    previous = float((scale.view(torch.int16) - 1).view(torch.bfloat16).float()[0])
    assert previous * 448.0 < amax
    assert torch.isfinite(scale).all()


def test_scale_of_an_all_zero_group_is_one_and_nonfinite_values_are_rejected():
    assert float(fp8_tensor.bf16_ceil_scale(0.0).float()[0]) == 1.0
    with pytest.raises(ValueError):
        fp8_tensor.bf16_ceil_scale(float("inf"))
    bad = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fp8_tensor.SharedScale([_source(bad)]).value()


def test_shared_scale_streams_bounded_chunks(monkeypatch):
    seen = []
    values = torch.arange(1, 101, dtype=torch.float32).to(torch.bfloat16)

    def read(begin, end):
        seen.append(end - begin)
        return values[begin:end]

    from tools.convert.sources.logical import LogicalSource

    source = LogicalSource((100,), "stream", read)
    scale = fp8_tensor.SharedScale([source, source], chunk_elements=16).value()
    assert max(seen) <= 16 and sum(seen) == 200
    assert float(scale.float()[0]) * 448.0 >= 100.0


# --- end-to-end conversion -------------------------------------------------------------------


def _convert(tmp_path, components, *, max_file_bytes=32_000_000_000, **checkpoint):
    source = fx.write_checkpoint(tmp_path / "ckpt", **checkpoint)
    out = tmp_path / "out.ninfer"
    convert_main(
        [
            "--model", str(source),
            "--recipe", "qwen4_35b_a3b",
            "--components", components,
            "--out", str(out),
            "--device", "cpu",
            "--rows-per-chunk", "3",
            "--max-file-bytes", str(max_file_bytes),
        ]
    )
    return out, source


def _parent(artifact, name):
    parts = binding_parts(artifact.directory.bindings[name], artifact.by_id)
    return parts


def test_conversion_assigns_formats_and_streams_the_ple_table(tmp_path, monkeypatch):
    reads = []
    real = SafetensorsSource.read_flat

    def tracking(self, name, begin=0, end=None):
        out = real(self, name, begin, end)
        if "ngram_embedding" in name:
            reads.append(out.numel())
        return out

    monkeypatch.setattr(SafetensorsSource, "read_flat", tracking)
    monkeypatch.setattr(fp8_tensor, "CHUNK_ELEMENTS", 16)
    out, source = _convert(tmp_path, "text,mtp,vision")
    # No read of the table exceeds the streaming chunk (a shard is 60 elements).
    assert reads and max(reads) <= 16
    checkpoint = fx.tensors()
    with Artifact(out) as artifact:
        components = artifact.directory.components
        assert set(components) == {"text", "mtp", "vision"}
        assert components["text"]["config"]["architectures"] == ["Qwen4MoeForCausalLM"]
        assert components["mtp"]["config"]["architectures"] == ["Qwen4MoeMTP"]

        def fmt(name):
            return {artifact.object(object_id).format for object_id, *_ in _parent(artifact, name)}

        assert fmt("text/token_embedding") == {"q8_g32_fp16"}
        assert fmt("text/output_head") == {"q6_g64_fp16"}
        assert fmt("text/layers/1/moe/experts/2/gate") == {"q4_g64_fp16"}
        assert fmt("text/layers/1/moe/experts/2/up") == {"q4_g64_fp16"}
        assert fmt("text/layers/1/moe/experts/2/down") == {"q5_g64_fp16"}
        assert fmt("text/layers/1/attention/query") == {"q8_g32_fp16"}
        assert fmt("text/layers/0/gdn/output") == {"q8_g32_fp16"}
        assert fmt("text/layers/0/moe/shared/down") == {"q8_g32_fp16"}
        # The hyper-connection `down`/`up` mixers are Q8; `inject` stays BF16.
        for name in (
            "text/layers/0/mixer_residual/down",
            "mtp/layers/0/mixer_residual/down",
            "mtp/final_residual/down",
        ):
            assert fmt(name) == {"q8_g32_fp16"}, name
        for name in (
            "text/layers/1/ffn_residual/inject",
            "text/final_residual/up",
            "text/layers/1/attention/index_query",
            "text/layers/0/ple/key_projection",
            "text/layers/0/moe/router",
            "text/layers/0/gdn/a_projection",
            "text/layers/1/attention/query_norm",
            "mtp/layers/0/attention/index_key",
            "mtp/layers/0/ffn_residual/inject",
        ):
            assert fmt(name) == {"bf16"}, name
        assert fmt("mtp/layers/0/moe/experts/0/gate") == {"q4_g64_fp16"}
        # The MTP stem projections have no Q8 Linear route.
        assert fmt("mtp/embedding_projection") == {"bf16"}
        assert fmt("mtp/hidden_projection") == {"bf16"}
        assert fmt("mtp/layers/0/attention/output") == {"q8_g32_fp16"}

        # The table: raw FP8 shards first, each in one object, then the BF16 scale.
        geometry = fx.ple_geometry()
        rows = geometry["table_rows"] // fx.SHARDS
        shard_objects = []
        for i in range(fx.SHARDS):
            [(object_id, begin, end)] = _parent(artifact, f"text/layers/0/ple/table/{i}")
            obj = artifact.object(object_id)
            assert (obj.format, obj.layout, tuple(obj.shape)) == ("fp8_e4m3fn", "contiguous_le_v1", (rows, 2))
            shard_objects.append(obj)
        first_weight = min(o.offset for o in artifact.objects if o.kind == "tensor")
        assert min(o.offset for o in shard_objects) == first_weight
        [(scale_id, _, _)] = _parent(artifact, "text/layers/0/ple/table_scale")
        scale = decode_direct(artifact.read_object(scale_id), "bf16", (1,))
        emb = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_"
        source_table = torch.cat([checkpoint[f"{emb}{i}.weight"] for i in range(fx.SHARDS)])
        assert torch.equal(scale, fp8_tensor.bf16_ceil_scale(float(source_table.float().abs().max())))
        s = float(scale.float()[0])
        decoded = torch.cat(
            [
                decode_direct(artifact.read_object(o.id), "fp8_e4m3fn", o.shape).float()
                for o in shard_objects
            ]
        ) * s
        tolerance = source_table.float().abs() * 2.0**-4 + s * 2.0**-10
        assert bool(((decoded - source_table.float()).abs() <= tolerance).all())
        # The same words as the quantizer applied to the whole table at once.
        expected = fp8_tensor.quantize_fp8_scaled(source_table, scale)
        got = torch.cat(
            [decode_direct(artifact.read_object(o.id), "fp8_e4m3fn", o.shape) for o in shard_objects]
        )
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))

        # Direct parameters are bit-exact BF16 (norms are not folded).
        name = "text/layers/1/attention/query_norm"
        [(object_id, begin, end)] = _parent(artifact, name)
        flat = decode_direct(artifact.read_object(object_id), "bf16", artifact.object(object_id).shape).reshape(-1)
        assert torch.equal(
            flat[begin:end], checkpoint["model.language_model.layers.1.self_attn.q_norm.weight"]
        )


def test_a_mapped_object_must_lie_within_one_container_file():
    from types import SimpleNamespace

    from tools.convert.model import Model, Parameter
    from tools.convert.pipeline import _check_mapped
    from tools.convert.sources.logical import array_source

    source = array_source(torch.zeros(4), "zeros")
    model = Model(
        {"text": {"config": {}}},
        parameters={
            "mapped": Parameter("mapped", (4,), source, mapped=True),
            "plain": Parameter("plain", (4,), source),
        },
    )
    files = [SimpleNamespace(payload_bytes=1000), SimpleNamespace(payload_bytes=1000)]

    def writer(offset, size):
        obj = SimpleNamespace(id="weight/000000", offset=offset, bytes=size)
        return SimpleNamespace(
            directory=SimpleNamespace(files=files), by_id={obj.id: obj}
        )

    bindings = {
        "mapped": {"object": "weight/000000"},
        "plain": {"object": "weight/000000"},
    }
    _check_mapped(model, bindings, writer(0, 1000))  # exactly the first file
    _check_mapped(model, bindings, writer(1000, 1000))  # exactly the second
    with pytest.raises(ValueError, match="crosses a container-file boundary"):
        _check_mapped(model, bindings, writer(900, 200))
    # A parameter without in-place mapping may cross files.
    del model.parameters["mapped"]
    _check_mapped(model, bindings, writer(900, 200))


def test_conversion_without_the_ple_quantizer_does_not_store_unscaled_words(tmp_path):
    source = fx.write_checkpoint(tmp_path / "ckpt")
    with SafetensorsSource(source) as base:
        model = qwen4.build_model(base)
        recipe = Recipe(model)
        with pytest.raises(ValueError, match="quantize_ple_tables"):
            convert(model, recipe, tmp_path / "x.ninfer", device="cpu")


def test_ple_iq4_nl_override_stores_the_table_as_blocks_with_a_unit_scale(tmp_path, monkeypatch):
    # IQ4_NL blocks are 32 values, so the table width (PLE_DIM / 4 heads) must be 32.
    monkeypatch.setattr(fx, "PLE_DIM", 128)
    source = fx.write_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out.ninfer"
    convert_main(
        [
            "--model", str(source),
            "--recipe", "qwen4_35b_a3b",
            "--override", "tools/convert/qwen4_ple_iq4_override.py",
            "--components", "text",
            "--out", str(out),
            "--device", "cpu",
            "--rows-per-chunk", "3",
        ]
    )
    checkpoint = fx.tensors()
    rows = fx.ple_geometry()["table_rows"] // fx.SHARDS
    emb = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_"
    with Artifact(out) as artifact:
        shards = []
        for i in range(fx.SHARDS):
            [(object_id, _, _)] = _parent(artifact, f"text/layers/0/ple/table/{i}")
            obj = artifact.object(object_id)
            assert (obj.format, obj.layout, tuple(obj.shape)) == (
                "iq4_nl_g32_fp16", "iq4_nl_row_v1", (rows, 32),
            )
            assert obj.bytes == rows * 18
            codes, scales = decode_iq4_nl_words(artifact.read_object(object_id), obj.shape)
            decoded = dequantize_iq4_nl_words(codes, scales)
            source_rows = checkpoint[f"{emb}{i}.weight"].float()
            # The stored words reproduce the source to the quantizer's accuracy: the error of a
            # row is a fraction of its RMS (a 4-bit nonlinear code, about 0.08 relative).
            error = (decoded - source_rows).pow(2).mean(dim=1).sqrt()
            norm = source_rows.pow(2).mean(dim=1).sqrt()
            assert float((error / norm).median()) < 0.15
            shards.append(obj)
        first_weight = min(o.offset for o in artifact.objects if o.kind == "tensor")
        assert min(o.offset for o in shards) == first_weight
        [(scale_id, _, _)] = _parent(artifact, "text/layers/0/ple/table_scale")
        scale = decode_direct(artifact.read_object(scale_id), "bf16", (1,))
        assert torch.equal(scale, torch.ones(1, dtype=torch.bfloat16))


def test_a8_override_grants_the_permission_without_changing_a_format(tmp_path):
    from pathlib import Path

    source = fx.write_checkpoint(tmp_path / "ckpt")
    override = Path(official_recipes.__file__).with_name("qwen4_a8_override.py")
    out = tmp_path / "a8.ninfer"
    convert_main(
        [
            "--model", str(source),
            "--recipe", "qwen4_35b_a3b",
            "--override", str(override),
            "--components", "text",
            "--out", str(out),
            "--device", "cpu",
            "--rows-per-chunk", "3",
        ]
    )
    with Artifact(out) as artifact:
        policies = {use["parameter"]: use.get("activation_policy") for use in artifact.directory.uses}
    granted = {
        "text/layers/1/attention/query",
        "text/layers/1/attention/output",
        "text/layers/0/gdn/query",
        "text/layers/0/gdn/z",
        "text/layers/0/gdn/output",
        "text/layers/1/moe/experts/2/gate",
        "text/layers/1/moe/experts/2/up",
        "text/layers/1/moe/experts/2/down",
    }
    for name in granted:
        assert policies[name] == "AllowA8", name
    # The shared expert, hyper-connection mixers, routers and PLE stay A16.
    for name in (
        "text/layers/0/moe/shared/down",
        "text/layers/0/mixer_residual/down",
        "text/layers/0/moe/router",
        "text/layers/0/gdn/a_projection",
    ):
        assert policies[name] != "AllowA8", name


def _expert_down_formats(tmp_path, override_name, protected=None):
    from pathlib import Path

    source = fx.write_checkpoint(tmp_path / "ckpt")
    override = Path(official_recipes.__file__).with_name(override_name)
    if protected is not None:
        # An override that protects the given layers through the shared assignment helper.
        override = tmp_path / "protect_override.py"
        override.write_text(
            "from tools.convert.qwen4_expertdq4_override import assign_q4_down\n"
            "def configure(model, recipe, sources):\n"
            f"    assign_q4_down(model, recipe, frozenset({set(protected)!r}))\n"
        )
    out = tmp_path / "dq4.ninfer"
    convert_main(
        [
            "--model", str(source),
            "--recipe", "qwen4_35b_a3b",
            "--override", str(override),
            "--components", "text,mtp",
            "--out", str(out),
            "--device", "cpu",
            "--rows-per-chunk", "3",
        ]
    )
    with Artifact(out) as artifact:

        def fmt(name):
            return {artifact.object(object_id).format for object_id, *_ in _parent(artifact, name)}

        formats = {layer: fmt(f"text/layers/{layer}/moe/experts/2/down") for layer in (0, 1)}
        formats["mtp"] = fmt("mtp/layers/0/moe/experts/2/down")
        formats["gate"] = fmt("text/layers/1/moe/experts/2/gate")
        formats["shared"] = fmt("text/layers/1/moe/shared/down")
        return formats


def test_expert_down_q4_default_override_takes_the_unprotected_layers_to_q4(tmp_path):
    # The fixture has no layer 34, 38 or 39, so every text layer takes Q4; the MTP layer is untouched.
    formats = _expert_down_formats(tmp_path, "qwen4_expertdq4_override.py")
    assert formats[0] == formats[1] == {"q4_g64_fp16"}
    assert formats["mtp"] == {"q5_g64_fp16"}


def test_expert_down_q4_override_assigns_q4_except_protected_layers(tmp_path):
    formats = _expert_down_formats(tmp_path, "qwen4_expertdq4_override.py", protected={1})
    assert formats[0] == {"q4_g64_fp16"}
    # A protected layer keeps the official format (Q5 here; the official Q6 layers are 34/38/39).
    assert formats[1] == {"q5_g64_fp16"}
    assert formats["mtp"] == {"q5_g64_fp16"}
    assert formats["gate"] == {"q4_g64_fp16"}
    assert formats["shared"] == {"q8_g32_fp16"}


def test_expert_down_q4_all_override_takes_every_text_layer_to_q4(tmp_path):
    formats = _expert_down_formats(tmp_path, "qwen4_expertdq4_all_override.py")
    assert formats[0] == formats[1] == {"q4_g64_fp16"}
    assert formats["mtp"] == {"q5_g64_fp16"}
    assert formats["shared"] == {"q8_g32_fp16"}
