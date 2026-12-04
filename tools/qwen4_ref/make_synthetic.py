#!/usr/bin/env python3
"""Write a REAL-SHAPE, TRUNCATED, random-weight Qwen4-35B-A3B checkpoint.

Purpose: end-to-end verification of the NInfer Qwen4 port. The real 35B model cannot run in PyTorch here
(63 GB RAM, no GPU headroom), and NInfer's Ops only support the real model shapes, so this tool writes a
checkpoint with the real geometry (hidden 2048, 256 experts top-8, expert width 512, GDN 16/32x128,
attention 16/2x256, vocab 248320, hyper-connections S=4 rank 256, PLE at layer index 2 (1-based))
but only `--layers` (default 8, pattern [GDN,GDN,GDN,full]x2) decoder layers and a smaller PLE n-gram table.
Both the transformers reference (`reference_logprobs.py`) and NInfer's converter can load it.

Layout fidelity: tensor names, shapes and dtypes come from the real checkpoint's safetensors headers
(`model-*.safetensors` of Qwen/Qwen4-35B-A3B, fetched with HTTP range requests of a few KB each and cached in
`<out>/_real_layout.json`; the real weights are never downloaded). Experts are the fused 3-D tensors
`mlp.experts.gate_up_proj` [256,1024,2048] / `mlp.experts.down_proj` [256,2048,512] exactly as in the real
index, the n-gram table is split into `split_ngram_parts`=128 row shards `ngram_embedding.shard_k.weight`
(each [rows/128, 128]), buffers `layer_multipliers`/`ngram_heads_vocab_sizes`/`ngram_heads_offsets` are int64,
every other tensor is BF16 (including A_log and dt_bias, as in the real checkpoint). The `mtp.*` layer is
included by default (same names, ~1.6 GB). The vision tower (`model.visual.*`) is omitted and the config says
`language_model_only: true`.

Differences from the real config.json (everything else is copied verbatim from it):
  text_config.num_hidden_layers = 8 and layer_types = first 8 real entries,
  text_config.ngram_vocab_size_base = 50000 (real 10_000_000) -> n-gram table about 0.8M rows (real 160M rows),
  language_model_only = true.
`ple_layer_ids=[2]`, `ngram_size=3`, `heads_per_ngram=8`, `split_ngram_parts=128`,
`make_ngram_vocab_size_divisible_by=512` are unchanged. The PLE head vocab sizes/offsets are recomputed for the
reduced base with the same rule as the real model (nth prime after base-1, cumulative offsets); the layer
multipliers do not depend on the base and equal the real ones (`reference_logprobs.py` re-derives and checks
both independently of transformers).

Random init (documented because logits must be finite, non-degenerate AND numerically stable). Every tensor is
drawn from N(0, std^2) with a deterministic per-tensor generator seeded by sha256(seed, name), so the result
is independent of write order, rounded to BF16. See INIT for the exact numbers.
  * Input side: the embedding has std 1, so the residual stream and all normalised block inputs have O(1)
    RMS; in-projections use std = 2.5/sqrt(fan_in) (pre-activations O(1) after the hyper-connection mix, which
    halves the RMS). The logits then have standard deviation ~3.2 (lm_head std 0.14; the final mixer output is
    RMS-normalised, so this is independent of the other gains): top-1/top-2 gaps of ~0.5 nats, no softmax
    saturation, mean target logprob ~ -17.
  * Output side is deliberately small (out_proj 0.18, o_proj 0.72, experts down 0.24, shared down 0.18 over
    sqrt(fan_in)): measured, with larger output gains the random network is chaotic (BF16-vs-FP32 error grows
    ~1.4x per layer and 8 layers decorrelate the logprobs, mean |dlogprob| ~1.2 nats), which would make any
    BF16 implementation fail an end-to-end comparison. With these gains the BF16-vs-FP32 transformers
    difference is mean 0.04 / p99 0.2 nats, while a skipped GDN block or a shifted expert index moves the
    logprobs by 0.3..0.8 nats mean (8-20x the noise).
  * Router std 6/sqrt(2048): the top-8 weights are peaked (w1 ~0.5, w8 ~0.03), so MoE set flips at the 8th/9th
    boundary (about 9% of tokens per layer under BF16 noise at any router scale) are nearly harmless.
  * q_norm weight 2 on the attention layers ((1+w)=3: sharper softmax) so the QSA key selection matters:
    sparse-vs-dense logprob differences on the sparse rows of the 4200-token prompt exceed the noise floor.
  * Hyper-connection mixers use a larger std than 1/sqrt(fan_in) so the sigmoid mixing weights and the
    injection weights 2*sigmoid(.) actually differ per stream (otherwise the four streams would stay
    identical and a stream layout bug would be invisible).
  * RMSNorm weights are 0 (the model computes x*(1+w)); the GDN gated norm weight is 1; dt_bias is 1;
    A_log = log(U(0.01, 16)) like transformers' init; PLE conv1d std 0.5 (transformers' init is 0, which
    would hide the PLE convolution); GDN conv1d std 0.5.
No claim is made that these weights are a trained model: the logprobs are only meaningful as a numerical
comparison between two implementations of the same mathematics.

Usage (Python 3.12 venv from the brief; torch/safetensors/numpy only):
  E:\\LLM\\qwen4-ref-venv\\Scripts\\python.exe tools\\qwen4_ref\\make_synthetic.py [--out E:\\LLM\\qwen4-synth]
      [--layers 8] [--ngram-vocab-base 50000] [--seed 20260101] [--no-mtp] [--max-shard-gb 3.5]
Aborts if the output drive has less than 60 GB free.  Expected size: about 19 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import urllib.request

import torch
from safetensors.torch import save_file

REPO = "Qwen/Qwen4-35B-A3B"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/main/"
NGRAM_PARTS = 128

# ---------------------------------------------------------------------------------------------------------
# INIT: std for every tensor class, as gain / sqrt(fan_in) unless a literal std is given as ("abs", value).
# Calibrated with reference_logprobs.py --stats (per-layer RMS of block outputs, logit std ~3).
# ---------------------------------------------------------------------------------------------------------
INIT = {
    "embed_tokens": ("abs", 1.0),
    "lm_head": ("abs", 0.14),
    "ngram_embedding": ("abs", 1.0),
    "ple.key_proj": ("fan", 1.0),
    "ple.value_proj": ("fan", 1.0),
    "ple.conv1d": ("abs", 0.5),
    "hc.down": ("abs", 0.10),  # input_mix_weight_down  [256, 8192]
    "hc.up": ("abs", 0.20),  # input_mix_weight_up    [8192, 256]
    "hc.inject": ("abs", 0.08),  # block_inject_weight    [4, 8192]
    "linear_attn.in_proj_qkv": ("fan", 2.5),
    "linear_attn.in_proj_z": ("fan", 2.5),
    "linear_attn.in_proj_a": ("fan", 2.5),
    "linear_attn.in_proj_b": ("fan", 2.5),
    "linear_attn.conv1d": ("abs", 0.5),
    "linear_attn.out_proj": ("fan", 0.18),
    "self_attn.q_proj": ("fan", 2.5),
    "self_attn.k_proj": ("fan", 2.5),
    "self_attn.v_proj": ("fan", 2.5),
    "self_attn.o_proj": ("fan", 0.72),
    "indexer.index_qk_proj": ("fan", 2.5),
    "mlp.gate": ("abs", 6.0 / math.sqrt(2048)),
    "experts.gate_up_proj": ("fan", 2.5),
    "experts.down_proj": ("fan", 0.24),
    "shared_expert.gate_proj": ("fan", 2.5),
    "shared_expert.up_proj": ("fan", 2.5),
    "shared_expert.down_proj": ("fan", 0.18),
    "shared_expert_gate": ("fan", 1.0),
    "mtp.fc": ("fan", 0.7),
}


def info(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------------------
# Real layout (names, dtypes, shapes) from the safetensors headers of the real checkpoint.
# ---------------------------------------------------------------------------------------------------------
def http_get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "qwen4-ref-tools"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_real_layout(cache: str) -> dict:
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    index = json.loads(http_get(BASE_URL + "model.safetensors.index.json"))
    layout = {}
    for shard in sorted(set(index["weight_map"].values())):
        def rng(a: int, b: int) -> bytes:
            return http_get(BASE_URL + shard, {"Range": f"bytes={a}-{b}", "User-Agent": "qwen4-ref-tools"})

        n = struct.unpack("<Q", rng(0, 7))[0]
        header = json.loads(rng(8, 8 + n - 1))
        for k, v in header.items():
            if k != "__metadata__":
                layout[k] = [v["dtype"], v["shape"]]
        info(f"  header {shard}: {len(header) - 1} tensors")
    with open(cache, "w") as f:
        json.dump(layout, f)
    return layout


def fetch_real_config() -> dict:
    return json.loads(http_get(BASE_URL + "config.json"))


# ---------------------------------------------------------------------------------------------------------
# PLE n-gram table geometry (same rule as the real model; re-implemented here, verified in reference_logprobs).
# ---------------------------------------------------------------------------------------------------------
def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix64(v: int) -> int:
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def ngram_geometry(text_cfg: dict, ple_layer_index: int = 0):
    """Return (layer_multipliers[3], head_vocab_sizes[16], head_offsets[16], padded_rows)."""
    ngram = text_cfg["ngram_size"]
    heads = (ngram - 1) * text_cfg["heads_per_ngram"]
    base = text_cfg["ngram_vocab_size_base"]
    seed = text_cfg.get("seed", 1234)
    vocab = text_cfg["vocab_size"]
    half = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    mult = []
    for i in range(ngram):
        v = (seed + 10007 * ple_layer_index + GAMMA * (i + 1)) & MASK64
        mult.append(2 * (splitmix64(v) % half) + 1)
    sizes, offsets, total = [], [], 0
    for h in range(heads):
        s = nth_prime_after(base - 1, ple_layer_index * heads + h + 1)
        sizes.append(s)
        offsets.append(total)
        total += s
    div = text_cfg["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(total / div) * div
    assert padded % NGRAM_PARTS == 0
    return mult, sizes, offsets, padded


# ---------------------------------------------------------------------------------------------------------
# Tensor plan and generation
# ---------------------------------------------------------------------------------------------------------
def classify(name: str) -> tuple[str, str]:
    """Return (init key, kind) for a tensor name. kind: 'norm0' | 'ones' | 'rand' | 'special'."""
    if name.endswith(("hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight")):
        return "", "norm0"
    if name.endswith("self_attn.q_norm.weight"):
        return "", "qnorm"  # scale (1+w) = 3: sharper attention softmax so that QSA selection matters
    if name.endswith(("k_norm.weight", "q_layernorm.weight", "k_layernorm.weight")):
        return "", "norm0"
    if name.endswith(("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")):
        return "", "norm0"
    if name.endswith("linear_attn.norm.weight"):
        return "", "ones"
    if name.endswith(("linear_attn.A_log", "linear_attn.dt_bias")):
        return "", "special"
    if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
        return "", "special"
    for suffix, key in (
        ("embed_tokens.weight", "embed_tokens"),
        ("lm_head.weight", "lm_head"),
        ("ple.conv1d.weight", "ple.conv1d"),
        ("ple.key_proj.weight", "ple.key_proj"),
        ("ple.value_proj.weight", "ple.value_proj"),
        ("input_mix_weight_down.weight", "hc.down"),
        ("input_mix_weight_up.weight", "hc.up"),
        ("block_inject_weight.weight", "hc.inject"),
        ("linear_attn.conv1d.weight", "linear_attn.conv1d"),
        ("indexer.index_qk_proj.weight", "indexer.index_qk_proj"),
        ("mlp.gate.weight", "mlp.gate"),
        ("shared_expert_gate.weight", "shared_expert_gate"),
        ("experts.gate_up_proj", "experts.gate_up_proj"),
        ("experts.down_proj", "experts.down_proj"),
        ("shared_expert.gate_proj.weight", "shared_expert.gate_proj"),
        ("shared_expert.up_proj.weight", "shared_expert.up_proj"),
        ("shared_expert.down_proj.weight", "shared_expert.down_proj"),
        ("mtp.fc_embedding.weight", "mtp.fc"),
        ("mtp.fc_hidden.weight", "mtp.fc"),
    ):
        if name.endswith(suffix):
            return key, "rand"
    for suffix in (
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
        "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    ):
        if name.endswith(suffix + ".weight"):
            return suffix, "rand"
    if "ngram_embedding.shard_" in name:
        return "ngram_embedding", "rand"
    raise KeyError(f"no init rule for {name}")


def generator(seed: int, name: str) -> torch.Generator:
    h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    g = torch.Generator()
    g.manual_seed(int.from_bytes(h[:8], "little") & ((1 << 63) - 1))
    return g


def std_for(key: str, shape: list[int]) -> float:
    kind, val = INIT[key]
    if kind == "abs":
        return float(val)
    fan_in = shape[-1]
    return float(val) / math.sqrt(fan_in)


def gen_random(name: str, shape: list[int], key: str, seed: int) -> torch.Tensor:
    g = generator(seed, name)
    std = std_for(key, shape)
    out = torch.empty(shape, dtype=torch.bfloat16)
    flat = out.view(-1) if out.is_contiguous() else None
    # Chunked so that 3-D expert tensors never need an fp32 copy of the whole tensor.
    step = 1 << 24
    n = flat.numel()
    for s in range(0, n, step):
        e = min(n, s + step)
        flat[s:e] = (torch.randn(e - s, generator=g) * std).to(torch.bfloat16)
    return out


def gen_tensor(name: str, dtype: str, shape: list[int], seed: int, special: dict) -> torch.Tensor:
    key, kind = classify(name)
    if kind == "norm0":
        return torch.zeros(shape, dtype=torch.bfloat16)
    if kind == "qnorm":
        return torch.full(shape, 2.0, dtype=torch.bfloat16)
    if kind == "ones":
        return torch.ones(shape, dtype=torch.bfloat16)
    if kind == "special":
        if name.endswith("A_log"):
            g = generator(seed, name)
            a = torch.empty(shape).uniform_(0.01, 16, generator=g)
            return a.log().to(torch.bfloat16)
        if name.endswith("dt_bias"):
            return torch.ones(shape, dtype=torch.bfloat16)
        suffix = name.rsplit(".", 1)[-1]
        return torch.tensor(special[suffix], dtype=torch.int64)
    return gen_random(name, shape, key, seed)


def plan_tensors(layout: dict, cfg_text: dict, layers: int, with_mtp: bool, padded_rows: int) -> list[tuple]:
    """(name, dtype, shape) for every tensor of the truncated checkpoint, in a stable order."""
    plan = []
    for name, (dtype, shape) in layout.items():
        if name.startswith("model.visual."):
            continue
        if name.startswith("mtp.") and not with_mtp:
            continue
        if name.startswith("model.language_model.layers."):
            idx = int(name.split(".")[3])
            if idx >= layers:
                continue
        if "ngram_embedding.shard_" in name:
            shape = [padded_rows // NGRAM_PARTS, shape[1]]
        plan.append((name, dtype, list(shape)))

    def order(item):
        n = item[0]
        if n.startswith("model.language_model.layers."):
            parts = n.split(".")
            return (1, int(parts[3]), n)
        if n.startswith("mtp."):
            return (3, 0, n)
        return (0 if n.startswith("model.language_model.embed") else 2, 0, n)

    # numeric order of ngram shards
    def key(item):
        o = order(item)
        n = item[0]
        if "shard_" in n:
            return o[:2] + (n.rsplit("shard_", 1)[0], int(n.rsplit("shard_", 1)[1].split(".")[0]))
        return o[:2] + (n, 0)

    plan.sort(key=key)
    return plan


def nbytes(dtype: str, shape: list[int]) -> int:
    return math.prod(shape) * {"BF16": 2, "I64": 8, "F32": 4}[dtype]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=r"E:\LLM\qwen4-synth")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ngram-vocab-base", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--max-shard-gb", type=float, default=3.5)
    ap.add_argument("--min-free-gb", type=float, default=60.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    free_gb = shutil.disk_usage(args.out).free / 2**30
    if free_gb < args.min_free_gb:
        info(f"ABORT: only {free_gb:.1f} GiB free on the output drive (< {args.min_free_gb})")
        return 2

    real_cfg = fetch_real_config()
    tcfg = real_cfg["text_config"]
    if args.layers % 4 != 0 and args.layers > 0:
        info("note: layer count is not a multiple of 4; the pattern is the real one truncated")
    layout = fetch_real_layout(os.path.join(args.out, "_real_layout.json"))

    cfg = json.loads(json.dumps(real_cfg))
    t = cfg["text_config"]
    t["num_hidden_layers"] = args.layers
    t["layer_types"] = tcfg["layer_types"][: args.layers]
    t["ngram_vocab_size_base"] = args.ngram_vocab_base
    cfg["language_model_only"] = True
    mult, sizes, offsets, padded = ngram_geometry(t)
    special = {"layer_multipliers": mult, "ngram_heads_vocab_sizes": sizes, "ngram_heads_offsets": offsets}
    info(f"n-gram table: {sum(sizes)} rows, padded {padded}, shard rows {padded // NGRAM_PARTS}")

    plan = plan_tensors(layout, tcfg, args.layers, not args.no_mtp, padded)
    total = sum(nbytes(d, s) for _, d, s in plan)
    info(f"{len(plan)} tensors, {total / 2**30:.2f} GiB")
    if total / 2**30 > 25:
        info("ABORT: planned size above 25 GiB")
        return 2

    max_bytes = int(args.max_shard_gb * 2**30)
    shards, cur, cur_bytes = [], [], 0
    for item in plan:
        b = nbytes(item[1], item[2])
        if cur and cur_bytes + b > max_bytes:
            shards.append(cur)
            cur, cur_bytes = [], 0
        cur.append(item)
        cur_bytes += b
    if cur:
        shards.append(cur)

    weight_map = {}
    for si, shard in enumerate(shards, 1):
        fname = f"model-{si:05d}-of-{len(shards):05d}.safetensors"
        tensors = {}
        for name, dtype, shape in shard:
            tensors[name] = gen_tensor(name, dtype, shape, args.seed, special)
            weight_map[name] = fname
        save_file(tensors, os.path.join(args.out, fname), metadata={"format": "pt"})
        info(f"wrote {fname}: {len(tensors)} tensors, {sum(v.numel() * v.element_size() for v in tensors.values()) / 2**30:.2f} GiB")
        del tensors

    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # tokenizer files (small; each far below 100 MB)
    for remote, local in (
        ("tokenizer-compat/tokenizer.json", "tokenizer.json"),
        ("tokenizer-compat/tokenizer_config.json", "tokenizer_config.json"),
        ("tokenizer-compat/chat_template.jinja", "chat_template.jinja"),
        ("tokenizer-compat/merges.txt", "merges.txt"),
        ("tokenizer-compat/vocab.json", "vocab.json"),
        ("generation_config.json", "generation_config.json"),
    ):
        path = os.path.join(args.out, local)
        if not os.path.exists(path):
            data = http_get(BASE_URL + remote)
            assert len(data) < 100 * 2**20
            with open(path, "wb") as f:
                f.write(data)
            info(f"fetched {local} ({len(data)} bytes)")

    with open(os.path.join(args.out, "SYNTHETIC.json"), "w") as f:
        json.dump(
            {
                "what": "random-weight truncated Qwen4-35B-A3B (tools/qwen4_ref/make_synthetic.py)",
                "seed": args.seed,
                "layers": args.layers,
                "ngram_vocab_size_base": args.ngram_vocab_base,
                "mtp": not args.no_mtp,
                "init": {k: list(v) for k, v in INIT.items()},
            },
            f,
            indent=2,
        )
    info("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
