"""Muse Glimmer 1.5 (`MuseGlimmerForConditionalGeneration`) INT4 adapter: config and parameters.

The language model is a dense 52-layer decoder with sliding-window and global NoPE attention
layers and sandwich RMSNorms. Its checkpoint stores every projection, the embedding and the
output head as Meta's `fractional_q4` (group 256, FP16 scale and offset, packed nibbles; see
docs/maintainer/muse-int4-linear.md). Those tensors are imported without requantization: the
stored code plane is the checkpoint's `weight_packed` and the group plane is the only conversion
(`weight_scale | weight_offset << 16`). Norm weights are BF16 and stay BF16.

Logical parameter names, shapes and Use permissions are documented in
docs/maintainer/muse-glimmer-model.md. Only the language model (shards 1-3) is mapped; the vision
encoder, adapter and projection of shard 4 are not read. The vision component would be added as
a second `components` record and `vision/...` parameters in `build_model`, without changing any
text parameter.

The optional `dflash2` component is Meta's DFlash-2 drafter (`Muse-Glimmer-1.5-30B-INT4-assistant`,
passed as `--source dflash2=PATH`, `--components text,dflash2`). It follows the Qwen DFlash2
precedent (a component of the same artifact, `target = text`, parameters named `dflash2/...`):
its nine fractional-Q4 matrix kinds are imported exactly like the text ones, the dynamic
convolution, selector and norms stay BF16. See docs/maintainer/muse-glimmer-model.md, section
"DFlash2 drafter".
"""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Mapping

import torch

from tools.artifact.codecs.fq4 import dequantize_fq4_words, pack_fq4_words

from .model import Model, Parameter
from .qwen3_5 import draft_config
from .resources import load_resources
from .sources.logical import EncodedRows, LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
# Runtime identity (to be resolved by src/models/registry.cpp).
RUNTIME_ARCHITECTURE = "MuseGlimmerForCausalLM"
RUNTIME_MODEL_TYPE = "muse_glimmer_text"
SOURCE_MODEL_TYPE = "muse_glimmer"
SOURCE_TEXT_MODEL_TYPE = "muse_glimmer_text"
# The Hugging Face export prefixes its non-shard files with the model name.
FILE_PREFIX = "Muse-Glimmer-1.5-30B-INT4__"
TEXT_PREFIX = "model.language_model."
FQ4 = "fq4_g256_fp16"
GROUP = 256


def is_muse(path: Path) -> bool:
    """Whether `path` is a directory holding the prefixed Muse INT4 index and config."""
    root = Path(path)
    return (root / (FILE_PREFIX + "config.json")).is_file() and (
        root / (FILE_PREFIX + "model.safetensors.index.json")
    ).is_file()


class MuseSource(SafetensorsSource):
    """The checkpoint directory with its model-name-prefixed index and config files."""

    def __init__(self, directory: str | Path) -> None:
        root = Path(directory)
        super().__init__(root / (FILE_PREFIX + "model.safetensors.index.json"))
        self.root = root
        self.config = json.loads(
            (root / (FILE_PREFIX + "config.json")).read_text(encoding="utf-8")
        )


def default_resource_overrides(root: Path) -> dict[str, Path]:
    """The chat template is the only resource whose file name carries the model prefix."""
    return {"chat_template.jinja": Path(root) / (FILE_PREFIX + "chat_template.jinja")}


def _int(raw: dict, key: str) -> int:
    value = raw.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"text.{key}: expected a positive integer")
    return value


def _real(raw: dict, key: str, *, positive: bool = True) -> float:
    value = raw.get(key)
    if type(value) not in (int, float) or not isfinite(value) or (positive and value <= 0):
        raise ValueError(f"text.{key}: expected a finite real value")
    return float(value)


def text_config(source: dict) -> dict:
    if source.get("architectures") != [ARCHITECTURE]:
        raise ValueError(f"unsupported Muse architecture {source.get('architectures')!r}")
    if source.get("model_type") != SOURCE_MODEL_TYPE:
        raise ValueError(f"unsupported model_type {source.get('model_type')!r}")
    quant = source.get("quantization_config", {})
    if (
        quant.get("quant_method") != "fractional_q4"
        or quant.get("bits") != 4
        or quant.get("group_size") != GROUP
    ):
        raise ValueError("this converter reads fractional_q4 group-256 checkpoints only")
    raw = source.get("text_config")
    if not isinstance(raw, dict) or raw.get("model_type") != SOURCE_TEXT_MODEL_TYPE:
        raise ValueError("Muse requires a muse_glimmer_text text_config")
    layers = _int(raw, "num_hidden_layers")
    hidden = _int(raw, "hidden_size")
    heads = _int(raw, "num_attention_heads")
    kv_heads = _int(raw, "num_key_value_heads")
    head_dim = _int(raw, "head_dim")
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
    if hidden % GROUP or _int(raw, "intermediate_size") % GROUP or (
        heads * head_dim
    ) % GROUP:
        raise ValueError("every projection K must be a multiple of the quantization group 256")
    if raw.get("hidden_activation") != "silu":
        raise ValueError("text.hidden_activation: expected 'silu'")
    for key in ("attention_bias", "tie_word_embeddings"):
        if raw.get(key) is not False:
            raise ValueError(f"text.{key}: expected false")
    types = raw.get("layer_types")
    if (
        not isinstance(types, list)
        or len(types) != layers
        or any(t not in ("sliding_attention", "full_attention") for t in types)
    ):
        raise ValueError("text.layer_types must name sliding_attention or full_attention per layer")
    theta = raw.get("layer_rope_theta")
    if not isinstance(theta, list) or len(theta) != layers:
        raise ValueError("text.layer_rope_theta must list one value per layer")
    for index, (kind, value) in enumerate(zip(types, theta)):
        nope = kind == "full_attention"
        if type(value) not in (int, float) or (value == 0) != nope or value < 0:
            raise ValueError(
                f"text.layer_rope_theta[{index}]: full-attention layers are NoPE (0), "
                "sliding layers carry a positive base"
            )
    config = {
        "architectures": [RUNTIME_ARCHITECTURE],
        "model_type": RUNTIME_MODEL_TYPE,
        "hidden_size": hidden,
        "intermediate_size": _int(raw, "intermediate_size"),
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": _int(raw, "vocab_size"),
        "max_position_embeddings": _int(raw, "max_position_embeddings"),
        "layer_types": list(types),
        "layer_rope_theta": [float(v) for v in theta],
        "sliding_window": _int(raw, "sliding_window"),
        "rms_norm_eps": _real(raw, "rms_norm_eps"),
        "post_norm_eps": _real(raw, "post_norm_eps"),
        "qk_scale_factor": _real(raw, "qk_scale_factor"),
        "output_multiplier": _real(raw, "output_multiplier"),
        "final_logit_softcapping": _real(raw, "final_logit_softcapping"),
        "hidden_activation": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "bos_token_id": raw["bos_token_id"],
        "eos_token_id": raw["eos_token_id"],
        "pad_token_id": raw["pad_token_id"],
        # The trained recipe (qat_quantization_spec.json): INT8 per-token dynamic activations on
        # every projection input and the head input, fractional-Q4 KV cache on the global layers.
        "activation_quantization": {
            "format": "int8",
            "granularity": "dynamic_per_token",
            "symmetric": True,
            "scale_dtype": "float16",
        },
        "global_kv_cache": {
            "format": "fractional_q4",
            "group_size": 32,
            "axis": "head_dim",
            "layer_scope": "full_attention",
        },
    }
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if type(config[key]) is not int or not 0 <= config[key] < config["vocab_size"]:
            raise ValueError(f"text.{key}: expected a token id")
    return config


def fq4_source(store: SafetensorsSource, module: str, shape: tuple[int, int]) -> LogicalSource:
    """A fractional-Q4 module: exact encoded rows, and its BF16 dequantization as values."""
    n, k = shape
    if k % GROUP:
        raise ValueError(f"{module}: K must be a multiple of {GROUP}")
    groups = k // GROUP
    names = (
        f"{module}.weight_packed",
        f"{module}.weight_scale",
        f"{module}.weight_offset",
    )
    expected = (((n, k // 2), "U8"), ((n, groups), "F16"), ((n, groups), "F16"))

    def check() -> None:
        for name, (dims, dtype) in zip(names, expected):
            info = store.describe(name)
            if info.shape != dims or info.dtype != dtype:
                raise ValueError(
                    f"{name}: expected {dtype}{dims}, got {info.dtype}{info.shape}"
                )

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{module}: invalid encoded rows [{begin},{end})")
        check()
        rows = end - begin
        packed = store.read_flat(names[0], begin * (k // 2), end * (k // 2)).reshape(
            rows, k // 2
        )
        scale = store.read_flat(names[1], begin * groups, end * groups).reshape(rows, groups)
        offset = store.read_flat(names[2], begin * groups, end * groups).reshape(rows, groups)
        return EncodedRows(FQ4, packed, pack_fq4_words(scale, offset))

    def values(begin: int, end: int) -> torch.Tensor:
        # Flat C-order BF16 values of the dequantized weight, whole rows at a time.
        first, last = begin // k, -(-end // k)
        rows = encoded(first, last)
        dense = dequantize_fq4_words(rows.codes, rows.scales).to(torch.bfloat16)
        return dense.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource(shape, f"{store.path.parent}:{module}[fq4]", values, encoded)


def dflash2_config(raw: dict, target: dict) -> dict:
    """Runtime config of the `dflash2` component from the drafter's `config.json`.

    The shared DFlash2 validation (qwen3_5.draft_config) checks the architecture, the target
    geometry match, the attention/selector/convolution fields and the disabled logit shaping; the
    Muse drafter additionally requires an all-sliding layer pattern and records that its
    query-block input is the raw embedding (no weightless embedding RMSNorm).
    """
    config = draft_config(raw, target, "dflash2")
    if any(kind != "sliding_attention" for kind in config["layer_types"]):
        raise ValueError("dflash2: every Muse drafter layer must be sliding_attention")
    if config["head_dim"] != 128 or config["num_attention_heads"] != 32 or (
        config["num_key_value_heads"] != 8
    ):
        raise ValueError("dflash2: the Muse drafter attention geometry is D128 with 32/8 heads")
    config["dflash_config"]["embedding_norm"] = False
    return config


class _Builder:
    def __init__(self, model: Model, store: SafetensorsSource):
        self.model = model
        self.store = store

    def norm(self, name: str, source_name: str, width: int) -> None:
        source = tensor_source(self.store, source_name, (width,))
        self.model.add(Parameter(name, (width,), source, None, (), "bf16", "text"))

    def projection(self, name: str, module: str, shape, inputs=()) -> None:
        source = fq4_source(self.store, module, shape)
        self.model.add(Parameter(name, tuple(shape), source, None, tuple(inputs), "bf16", "text"))

    def block(self, index: int, config: dict) -> None:
        h, i = config["hidden_size"], config["intermediate_size"]
        d, heads, kv = config["head_dim"], config["num_attention_heads"], config["num_key_value_heads"]
        q, k = heads * d, kv * d
        prefix = f"text/layers/{index}/"
        src = f"{TEXT_PREFIX}layers.{index}."
        self.norm(prefix + "input_norm", src + "input_layernorm.weight", h)
        # q_proj and k_proj rows are in Hugging Face half-split (rotate_half) order and stay so.
        mixer = prefix + "mixer_input"
        for role, module, rows in (
            ("query", "q_proj", q),
            ("key", "k_proj", k),
            ("value", "v_proj", k),
            ("gate", "gate_proj", q),
        ):
            self.projection(
                prefix + "attention/" + role, src + "self_attn." + module, (rows, h), (mixer,)
            )
        self.projection(
            prefix + "attention/output",
            src + "self_attn.o_proj",
            (h, q),
            (prefix + "attention/gated_output",),
        )
        self.norm(
            prefix + "post_attention_norm", src + "post_attention_layernorm.weight", h
        )
        self.norm(
            prefix + "pre_feedforward_norm", src + "pre_feedforward_layernorm.weight", h
        )
        ffn = prefix + "ffn_input"
        for role in ("gate", "up"):
            self.projection(
                prefix + "mlp/" + role, src + f"mlp.{role}_proj", (i, h), (ffn,)
            )
        self.projection(
            prefix + "mlp/down", src + "mlp.down_proj", (h, i), (prefix + "mlp/product",)
        )
        self.norm(
            prefix + "post_feedforward_norm", src + "post_feedforward_layernorm.weight", h
        )
        # One parent per layer for the four attention input projections (rows q, k, v, gate)
        # and for the MLP gate/up pair; the Ops only see N.
        self.model.packing_groups.append(
            tuple(prefix + "attention/" + r for r in ("query", "key", "value", "gate"))
        )
        self.model.packing_groups.append((prefix + "mlp/gate", prefix + "mlp/up"))


    def drafter(self, store: SafetensorsSource, config: dict, target: dict) -> None:
        """The `dflash2` parameters: fractional-Q4 matrices and BF16 convolution/selector/norms."""
        h, d = target["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        draft = config["dflash_config"]
        root = "dflash2/"

        def norm(name: str, source_name: str, width: int) -> None:
            source = tensor_source(store, source_name, (width,))
            self.model.add(Parameter(name, (width,), source, None, (), "bf16", "dflash2"))

        def matrix(name: str, module: str, shape, inputs) -> None:
            source = fq4_source(store, module, shape)
            self.model.add(
                Parameter(name, tuple(shape), source, None, tuple(inputs), "bf16", "dflash2")
            )

        def direct(name: str, source_name: str, shape, inputs=()) -> None:
            source = tensor_source(store, source_name, tuple(shape))
            self.model.add(
                Parameter(name, tuple(shape), source, None, tuple(inputs), "bf16", "dflash2")
            )

        matrix(
            root + "feature_projection",
            "fc",
            (h, len(draft["target_layer_ids"]) * h),
            (root + "target_features",),
        )
        norm(root + "context_norm", "hidden_norm.weight", h)
        norm(root + "final_norm", "norm.weight", h)
        taps, groups = draft["conv_kernel_size"], h // draft["conv_group_size"]
        for i in range(config["num_hidden_layers"]):
            p, sp = f"{root}layers/{i}/", f"layers.{i}."
            norm(p + "input_norm", sp + "input_layernorm.weight", h)
            norm(p + "post_attention_norm", sp + "post_attention_layernorm.weight", h)
            for role, module, rows in (
                ("query", "q_proj", q),
                ("key", "k_proj", k),
                ("value", "v_proj", k),
            ):
                matrix(
                    p + "attention/" + role,
                    sp + "self_attn." + module,
                    (rows, h),
                    (p + "query_projection_input",),
                )
                if role != "query":
                    matrix(
                        p + "attention/context_" + role,
                        sp + "self_attn." + module,
                        (rows, h),
                        (root + "context_input",),
                    )
            self.model.packing_groups.append(
                tuple(p + "attention/" + r for r in ("query", "key", "value"))
            )
            norm(p + "attention/query_norm", sp + "self_attn.q_norm.weight", d)
            norm(p + "attention/key_norm", sp + "self_attn.k_norm.weight", d)
            matrix(
                p + "attention/output",
                sp + "self_attn.o_proj",
                (h, q),
                (p + "attention_output",),
            )
            for role in ("gate", "up"):
                matrix(
                    p + "mlp/" + role,
                    sp + f"mlp.{role}_proj",
                    (config["intermediate_size"], h),
                    (p + "mlp_input",),
                )
            matrix(
                p + "mlp/down",
                sp + "mlp.down_proj",
                (h, config["intermediate_size"]),
                (p + "mlp_product",),
            )
            self.model.packing_groups.append((p + "mlp/gate", p + "mlp/up"))
            for branch in ("attention_conv", "mlp_conv"):
                # Stored [side, tap, channel]; the Op view is [channel, tap, side].
                direct(p + branch + "/base_kernel", sp + branch + ".base_kernel", (2, taps, h))
                direct(
                    p + branch + "/kernel_projection",
                    sp + branch + ".kernel_projection.weight",
                    (2 * taps * groups, h),
                    (p + branch + "_input",),
                )
        rank = draft["selector_rank"]
        direct(
            root + "candidate_selector/hidden_projection",
            "candidate_selector.hidden_projection.weight",
            (rank, h),
            (root + "final_hidden",),
        )
        for role in ("predecessor_codebook", "successor_codebook"):
            direct(
                root + "candidate_selector/" + role,
                "candidate_selector." + role,
                (target["vocab_size"], rank),
            )


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    if tuple(components) not in (("text",), ("text", "dflash2")):
        raise ValueError(
            "Muse Glimmer conversion maps the language model and the optional DFlash2 drafter "
            "(--components text[,dflash2]); the vision encoder of shard 4 is not mapped yet"
        )
    drafter = "dflash2" in components
    if set(companions or {}) != ({"dflash2"} if drafter else set()):
        raise ValueError("--source dflash2=PATH is required exactly when dflash2 is selected")
    config = text_config(base.config)
    overrides = default_resource_overrides(base.root)
    overrides.update(resource_overrides or {})
    refs, resources, count, special = load_resources(
        base.root, vocab_size=config["vocab_size"], overrides=overrides
    )
    records = {"text": {"config": config, "resources": refs["text"]}}
    if drafter:
        records["dflash2"] = {
            "config": dflash2_config(companions["dflash2"].config, config),
            "target": "text",
        }
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    builder = _Builder(model, base)
    h, v = config["hidden_size"], config["vocab_size"]
    builder.projection("text/token_embedding", TEXT_PREFIX + "embed_tokens", (v, h))
    # The drafter proposes with the target head: its final hidden state is another Use of it.
    builder.projection(
        "text/output_head",
        "lm_head",
        (v, h),
        ("text/final_hidden",) + (("dflash2/final_hidden",) if drafter else ()),
    )
    builder.norm("text/final_norm", TEXT_PREFIX + "norm.weight", h)
    for index in range(config["num_hidden_layers"]):
        builder.block(index, config)
    if drafter:
        builder.drafter(companions["dflash2"], records["dflash2"]["config"], config)
    return model


def muse_glimmer_1_5_int4(model, recipe, sources):
    """Import every fractional-Q4 matrix exactly; the INT8 activation recipe is AllowA8."""
    from .methods import import_encoded

    for name, parameter in model.parameters.items():
        if parameter.source.read_encoded is None:
            continue  # norms stay BF16
        recipe.assign(
            name,
            format=FQ4,
            method=import_encoded,
            activation_policy="AllowA8" if parameter.projection else None,
        )
    if "dflash2" in model.components:
        # The context K/V use the same bytes as the query-block K/V (separate Uses only).
        for layer in range(model.components["dflash2"]["config"]["num_hidden_layers"]):
            prefix = f"dflash2/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)
