# Derived from sybrix/qwen3.8-flash-next-ninfer@a2fd69b (Apache-2.0): tools/convert/qwen4_exp.py.
# Changes: reads the Qwen4MoeForConditionalGeneration checkpoint (BF16 PLE shards without a stored
# scale, fused expert tensors, 256 experts, seed and norm_topk_prob taken from the transformers
# defaults when absent from config.json); PLE table shards are BF16 sources quantized to raw FP8
# by the recipe and flagged for in-place mapping; shard geometry is checked against the runtime's
# row-split rule; no Vision MLP padding.
"""Qwen4-35B-A3B (`qwen4_moe`) adapter: mathematical config and logical parameters.

The mathematics equal Qwen4Exp (transformers modeling_qwen4_moe and modeling_qwen4_exp define the
same 43 classes): Qwen3.5-shaped Gated DeltaNet, gated attention and sparse MoE under four-stream
hyper-connections, query-sparse attention indexers on the full-attention layers and a hashed
n-gram per-layer embedding (PLE). Text, the MTP draft layer and the Qwen3.5 Vision tower map to
the logical parameter names of the Qwen4Exp runtime. Checkpoint names and quantization
assignments: see `official_recipes.qwen4_35b_a3b`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

from .model import Model, Parameter
from .qwen3_5 import _Builder, _fixed, _positive, text_config as qwen3_5_text_config
from .qwen3_5 import vision_config as qwen3_5_vision_config
from .quantization.fp8_tensor import SharedScale
from .methods import fp8_shared_scale_value, fp8_shared_scale_words
from .resources import load_resources
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
# Runtime identity resolved by src/models/registry.cpp (Architecture::Qwen4Moe).
RUNTIME_ARCHITECTURE = "Qwen4MoeForCausalLM"
RUNTIME_MODEL_TYPE = "qwen4_moe_text"
TEXT_PREFIX = "model.language_model."

# transformers configuration_qwen4_moe defaults for fields real checkpoints may leave out.
DEFAULT_SEED = 1234

# Splitmix/prime construction of the PLE hash constants (transformers modeling_qwen4_moe).
_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
_MULTIPLIER_2 = 0x94D049BB133111EB
_LAYER_PRIME = 10007
_MAX_LONG = (1 << 63) - 1


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _MULTIPLIER_1) & _MASK64
    value = ((value ^ (value >> 27)) * _MULTIPLIER_2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def ple_hash_constants(raw: dict, ple_index: int) -> dict:
    """The n-gram hash multipliers, per-head prime vocabularies and offsets of one PLE layer.

    ``ple_index`` is the position of the layer in the sorted ``ple_layer_ids``. Each of the
    ``(ngram_size - 1) * heads_per_ngram`` heads takes the next prime after the previous head
    (the first head of layer 0 the first prime above ``ngram_vocab_size_base - 1``); the combined
    table is padded to a multiple of ``make_ngram_vocab_size_divisible_by`` rows.
    """

    vocab, order, heads = raw["vocab_size"], raw["ngram_size"], raw["heads_per_ngram"]
    half_bound = max(1, _MAX_LONG // max(vocab, 1) // 2)
    base_seed = raw.get("seed", DEFAULT_SEED) + _LAYER_PRIME * ple_index
    multipliers = [
        2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(order)
    ]
    ngram_heads = (order - 1) * heads
    sizes, offsets, total, prime = [], [], 0, raw["ngram_vocab_size_base"] - 1
    for _ in range(ple_index * ngram_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    for _ in range(ngram_heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        sizes.append(prime)
        offsets.append(total)
        total += prime
    divisor = raw["make_ngram_vocab_size_divisible_by"]
    return {
        "multipliers": multipliers,
        "head_vocab_sizes": sizes,
        "head_offsets": offsets,
        "table_rows": -(-total // divisor) * divisor,
    }


def text_config(source: dict) -> dict:
    architectures = source.get("architectures")
    if architectures != [ARCHITECTURE]:
        raise ValueError(f"unsupported Qwen4 architecture {architectures!r}")
    raw = source.get("text_config")
    if not isinstance(raw, dict):
        raise ValueError("Qwen4 requires text_config")
    _fixed(raw, "output_gate_type", "sigmoid", "text")
    _fixed(raw, "norm_topk_prob", True, "text")
    _fixed(raw, "mtp_use_dedicated_embeddings", False, "text")
    # Reuse the Qwen3.5 parser for the shared GQA/GDN/MoE/RoPE fields.
    shared = dict(source, architectures=["Qwen3_5MoeForConditionalGeneration"])
    shared["text_config"] = {k: v for k, v in raw.items() if k != "attn_output_gate"}
    result = qwen3_5_text_config(shared, mtp=False)
    result["architectures"] = [RUNTIME_ARCHITECTURE]
    result["model_type"] = RUNTIME_MODEL_TYPE
    for key in (
        "hc_count",
        "hc_lowrank",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_compress_ratio",
        "indexer_budget",
        "ngram_size",
        "heads_per_ngram",
        "ple_embed_dim",
        "ple_conv_kernel_size",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["indexer_kv_heads"] != 1 or result["indexer_budget"] % result[
        "indexer_compress_ratio"
    ]:
        raise ValueError("QSA requires one index KV head and a whole block budget")
    eos = raw.get("eos_token_id")
    if type(eos) is not int or not 0 <= eos < result["vocab_size"]:
        raise ValueError("Qwen4 PLE requires one integer eos_token_id")
    result["eos_token_id"] = eos
    layers = raw.get("ple_layer_ids")
    if (
        not isinstance(layers, list)
        or any(
            type(i) is not int or not 1 <= i <= result["num_hidden_layers"]
            for i in layers
        )
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("ple_layer_ids must name distinct 1-based Text blocks")
    layers = sorted(layers)
    if any(result["layer_types"][block - 1] != "linear_attention" for block in layers):
        raise ValueError("PLE is defined on linear-attention blocks only")
    ngram_heads = (result["ngram_size"] - 1) * result["heads_per_ngram"]
    if result["ple_embed_dim"] % ngram_heads:
        raise ValueError("ple_embed_dim must split evenly across n-gram heads")
    for key in ("ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by"):
        if type(raw.get(key)) is not int or raw[key] <= 0:
            raise ValueError(f"text.{key}: expected a positive integer")
    if type(raw.get("seed", DEFAULT_SEED)) is not int or raw.get("seed", 0) < 0:
        raise ValueError("text.seed: expected a nonnegative integer")
    constants = {**raw, "vocab_size": result["vocab_size"]}
    result["ple_layers"] = [
        {"layer": block - 1, **ple_hash_constants(constants, index)}
        for index, block in enumerate(layers)
    ]
    parts = raw.get("split_ngram_parts")
    if parts is not None and (type(parts) is not int or parts <= 0):
        raise ValueError("text.split_ngram_parts: expected a positive integer")
    return result


class _Qwen4Builder(_Builder):
    def __init__(self, model: Model, split_parts: int | None):
        super().__init__(model)
        self.split_parts = split_parts

    def validate_source(self, selected, original, name):
        if selected is not original:
            raise ValueError(f"{name}: Qwen4 maps one checkpoint source")

    def gated_residual(self, prefix, source_prefix, store, config, *, inject=True):
        s, h, r = config["hc_count"], config["hidden_size"], config["hc_lowrank"]
        self.add(prefix + "norm", store, source_prefix + "hc_norm.weight", (s * h,))
        self.add(
            prefix + "down",
            store,
            source_prefix + "input_mix_weight_down.weight",
            (r, s * h),
            inputs=(prefix + "normalized_input",),
        )
        self.add(
            prefix + "up",
            store,
            source_prefix + "input_mix_weight_up.weight",
            (s * h, r),
            inputs=(prefix + "mix_hidden",),
        )
        if inject:
            self.add(
                prefix + "inject",
                store,
                source_prefix + "block_inject_weight.weight",
                (s, s * h),
                inputs=(prefix + "normalized_input",),
            )

    def attention(self, prefix, source_prefix, store, config):
        super().attention(prefix, source_prefix, store, config)
        h = config["hidden_size"]
        d, heads = config["indexer_head_dim"], config["indexer_n_heads"]
        index = source_prefix + "self_attn.indexer."
        for role, begin, count in (
            ("index_query", 0, heads * d),
            ("index_key", heads * d, d),
        ):
            self.add(
                prefix + "attention/" + role,
                store,
                index + "index_qk_proj.weight",
                (count, h),
                source_shape=((heads + 1) * d, h),
                rows=((begin, begin + count),),
                inputs=(prefix + "mixer_input",),
            )
        for role, field in (
            ("index_query_norm", "q_layernorm"),
            ("index_key_norm", "k_layernorm"),
        ):
            self.add(
                prefix + "attention/" + role, store, index + field + ".weight", (d,)
            )

    def ple(self, prefix, source_prefix, store, config, record):
        s, h, e = config["hc_count"], config["hidden_size"], config["ple_embed_dim"]
        sp = source_prefix + "ple."
        for role, field, shape in (
            ("key_projection", "key_proj", (s * h, e)),
            ("value_projection", "value_proj", (h, e)),
        ):
            self.add(
                prefix + role,
                store,
                sp + field + ".weight",
                shape,
                inputs=(prefix + "embedding",),
            )
        for role, field in (
            ("key_norm", "norm_key"),
            ("query_norm", "norm_query"),
            ("conv_norm", "norm_conv"),
        ):
            self.add(prefix + role, store, sp + field + ".weight", (s * h,))
        taps = config["ple_conv_kernel_size"]
        self.add(
            prefix + "convolution",
            store,
            sp + "conv1d.weight",
            (taps, s * h),
            source_shape=(s * h, 1, taps),
            transpose=(2, 0, 1),
        )
        emb = sp + "ple_embedding."
        # The checkpoint stores the hash buffers; they must equal their config-derived values.
        for field, key in (
            ("layer_multipliers", "multipliers"),
            ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
            ("ngram_heads_offsets", "head_offsets"),
        ):
            if store.has(emb + field):
                actual = store.read_flat(emb + field).tolist()
                if actual != record[key]:
                    raise ValueError(
                        f"{emb + field}: checkpoint differs from config-derived hash"
                    )
        self.model.add(
            Parameter(
                prefix + "table_scale",
                (1,),
                LogicalSource(
                    (1,),
                    f"{emb}ngram_embedding: shared scale (computed by the table quantizer)",
                    _scale_not_computed,
                ),
            )
        )
        width = e // ((config["ngram_size"] - 1) * config["heads_per_ngram"])
        shards = []
        while store.has(f"{emb}ngram_embedding.shard_{len(shards)}.weight"):
            shards.append(f"{emb}ngram_embedding.shard_{len(shards)}.weight")
        if not shards or self.split_parts not in (None, len(shards)):
            raise ValueError(
                f"{emb}: found {len(shards)} n-gram table shards, config says "
                f"{self.split_parts}"
            )
        # The runtime reads shard i as rows [i*r, min((i+1)*r, rows)) of the padded table.
        rows = record["table_rows"]
        per_shard = -(-rows // len(shards))
        covered = 0
        for index, name in enumerate(shards):
            count = min(per_shard, rows - covered)
            shape = (count, width)
            info = store.describe(name)
            if info.dtype != "BF16" or info.shape != shape:
                raise ValueError(
                    f"{name}: expected BF16 {shape}, got {info.dtype} {info.shape}"
                )
            # The logical parameter is the stored representation: raw E4M3FN words whose
            # shared multiplier is the separate table_scale parameter. The BF16 source values
            # are quantized by the recipe (`quantize_ple_tables`).
            self.model.add(
                Parameter(
                    f"{prefix}table/{index}",
                    shape,
                    tensor_source(store, name, shape),
                    lambda selected, format=None, name=name, shape=shape: tensor_source(
                        selected, name, shape
                    ),
                    (),
                    "fp8_e4m3fn",
                    residency="text",
                    mapped=True,
                )
            )
            covered += count
        record["table_shards"] = len(shards)

    def block(self, prefix, source_prefix, store, config, mixer):
        if mixer == "full_attention":
            self.attention(prefix, source_prefix, store, config)
        else:
            self.gdn(prefix, source_prefix, store, config)
        self.moe(prefix, source_prefix, store, config)
        self.gated_residual(
            prefix + "mixer_residual/",
            source_prefix + "attn_hyper_connection.",
            store,
            config,
        )
        self.gated_residual(
            prefix + "ffn_residual/",
            source_prefix + "mlp_hyper_connection.",
            store,
            config,
        )


def _scale_not_computed(begin: int, end: int):
    raise ValueError(
        "the PLE table scale comes from the table quantizer; apply quantize_ple_tables"
    )


def quantize_ple_tables(model: Model, recipe, progress=None) -> None:
    """Assign the FP8 conversion of every PLE table of ``model`` to ``recipe``.

    Each layer's shards share one BF16 scale (group max-abs / 448, rounded up), stored in its
    ``table_scale`` parameter. The shards are emitted first, one object each, so the runtime can
    map them in place from the first container file.
    """

    for layer in model.config["ple_layers"]:
        prefix = f"text/layers/{layer['layer']}/ple/"
        names = [f"{prefix}table/{i}" for i in range(layer["table_shards"])]
        shared = SharedScale(
            [model.parameters[name].source for name in names], progress=progress
        )
        words = fp8_shared_scale_words(shared)
        for name in names:
            recipe.assign(name, format="fp8_e4m3fn", method=words)
            recipe.group([name])
        recipe.assign(
            prefix + "table_scale", format="bf16", method=fp8_shared_scale_value(shared)
        )


def require_mtp_layer(base: SafetensorsSource) -> None:
    raw = base.config["text_config"]
    if raw.get("mtp_num_hidden_layers") != 1 or raw.get("mtp", {}).get(
        "layer_types"
    ) != ["full_attention"]:
        raise ValueError("Qwen4 MTP requires one full-attention layer")


def add_mtp_parameters(
    builder: _Qwen4Builder, base: SafetensorsSource, config: dict
) -> None:
    h, s = config["hidden_size"], config["hc_count"]
    # Draft stem (SGLang Qwen4ExpForCausalLMMTP): each of the S target streams is
    # hidden_projection(hidden_norm(streams))_s + embedding_projection(embedding_norm(e)).
    builder.add(
        "mtp/embedding_norm", base, "mtp.pre_fc_norm_embedding.weight", (h,)
    )
    builder.add("mtp/hidden_norm", base, "mtp.pre_fc_norm_hidden.weight", (s * h,))
    builder.add(
        "mtp/embedding_projection",
        base,
        "mtp.fc_embedding.weight",
        (h, h),
        inputs=("mtp/normalized_embedding",),
    )
    builder.add(
        "mtp/hidden_projection",
        base,
        "mtp.fc_hidden.weight",
        (h, h),
        inputs=("mtp/normalized_hidden",),
    )
    builder.block("mtp/layers/0/", "mtp.layers.0.", base, config, "full_attention")
    builder.gated_residual(
        "mtp/final_residual/",
        "mtp.hyper_connection_mixer.",
        base,
        config,
        inject=False,
    )


def build_mtp_model(base: SafetensorsSource) -> Model:
    """A model holding only the MTP layer's logical parameters (no text, vision or resources).

    It lets the converter requantize the MTP layer alone, for `qwen4_mtp_update`; its parameter
    names, shapes and projection inputs equal those of `build_model(..., components=("text",
    "mtp"))`, so a recipe that assigns by name gives the same formats.
    """
    config = text_config(base.config)
    require_mtp_layer(base)
    model = Model(
        {
            "text": {"config": config},
            "mtp": {"config": {"architectures": ["Qwen4MoeMTP"]}, "target": "text"},
        }
    )
    add_mtp_parameters(
        _Qwen4Builder(model, base.config["text_config"].get("split_ngram_parts")),
        base,
        config,
    )
    return model


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    selected = tuple(components)
    if (
        not selected
        or selected[0] != "text"
        or not set(selected) <= {"text", "mtp", "vision"}
    ):
        raise ValueError("Qwen4 conversion provides text plus optional mtp and vision")
    if companions:
        raise ValueError("Qwen4 has no companion draft sources")
    config = text_config(base.config)
    records = {"text": {"config": config}}
    mtp = "mtp" in selected
    if mtp:
        require_mtp_layer(base)
        records["mtp"] = {"config": {"architectures": ["Qwen4MoeMTP"]}, "target": "text"}
    vision = "vision" in selected
    if vision:
        # The vision tower and its 3-axis RoPE positions are exactly Qwen3.5's.
        records["vision"] = {
            "config": qwen3_5_vision_config(base.config, config),
            "target": "text",
        }
    refs, resources, count, special = load_resources(
        base.root,
        vocab_size=config["vocab_size"],
        vision_config=records["vision"]["config"] if vision else None,
        overrides=resource_overrides,
    )
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(
        records, resources=resources, token_count=count, special_token_ids=special
    )
    builder = _Qwen4Builder(model, base.config["text_config"].get("split_ngram_parts"))
    h, r = config["hidden_size"], config["vocab_size"]
    builder.add(
        "text/token_embedding", base, TEXT_PREFIX + "embed_tokens.weight", (r, h)
    )
    head_inputs = ("text/final_hidden",) + (("mtp/final_hidden",) if mtp else ())
    builder.add("text/output_head", base, "lm_head.weight", (r, h), inputs=head_inputs)
    builder.gated_residual(
        "text/final_residual/",
        TEXT_PREFIX + "hyper_connection_mixer.",
        base,
        config,
        inject=False,
    )
    ple = {record["layer"]: record for record in config["ple_layers"]}
    for i, kind in enumerate(config["layer_types"]):
        prefix, source_prefix = f"text/layers/{i}/", TEXT_PREFIX + f"layers.{i}."
        builder.block(prefix, source_prefix, base, config, kind)
        if i in ple:
            builder.ple(prefix + "ple/", source_prefix, base, config, ple[i])
    if mtp:
        add_mtp_parameters(builder, base, config)
    if vision:
        builder.vision(base, records["vision"]["config"], h)
    return model


def is_qwen4(source: SafetensorsSource) -> bool:
    return source.config.get("architectures") == [ARCHITECTURE]
