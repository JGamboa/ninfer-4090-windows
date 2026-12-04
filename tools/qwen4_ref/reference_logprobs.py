#!/usr/bin/env python3
"""Reference logprobs for the synthetic Qwen4 checkpoint, computed with transformers `qwen4_moe` on CPU.

Loads `<ckpt>` (written by make_synthetic.py) with `Qwen4MoeForCausalLM` (real tensor names; the loader
reports missing/unexpected keys, which must be empty apart from the ignored `mtp.*`), runs a fixed set of
token-id prompts and writes, into `<ckpt>/reference/`:

  prompts.json            the fixed prompts (id + token ids + EOS positions): the input of the NInfer side
  reference_logprobs.json per-prompt logprobs / argmax / margins / top-8 (schema below)
  checks.json             independent PLE-hash check, QSA sparse-path evidence, loading report, health stats
  hidden_norms.json       per-layer norms of the debug prompt (see "Debugging a divergence")
  hidden_states.safetensors  the raw BF16 tensors behind those norms (debug prompt only)

Numeric semantics (stated choices)
  * Weights and activations are BF16, the dtype of the real checkpoint (`dtype: bfloat16` in config.json);
    transformers' own torch fallbacks run the GDN chunk rule, the causal convs and the experts.
  * The LM head is evaluated in FP32 from the BF16 final hidden state (`--logits-dtype float32`, default):
    the BF16 hidden state is the observable semantic boundary; rounding the logits themselves to BF16
    (what transformers does by default, step ~0.03-0.06 at |logit|~10) would put reference noise into the
    logprobs. `--logits-dtype bfloat16` reproduces transformers' default.
  * log-softmax in FP32 over the 248320-entry vocabulary.

Convention (same as `Engine::score_tokens(tokens, first_target=1)` / apps/score_export): for a prompt of n
tokens, row j in [0, n-2] is the prediction made after tokens[0..j] and targets tokens[j+1]:
  logprobs[j] = log p(tokens[j+1] | tokens[0..j]),  argmax[j] = argmax_v p(v | tokens[0..j])
Row n-1 (the prediction after the last token) is reported as next_token / next_logprob / top8 only.

reference_logprobs.json schema ("format": "qwen4-ref-logprobs-v1")
  {format, checkpoint, dtype, logits_dtype, transformers, torch, tie_note,
   prompts: [{id, n_tokens, eos_positions, first_target: 1,
              logprobs: [n-1 floats], argmax: [n-1 ints], margin: [n-1 floats]  # top1-top2 logit gap
              top8: {rows: [..], ids: [[8]..], logprobs: [[8]..]},               # rows incl. n-1
              next_token, next_logprob}]}

Prompts (deterministic: numpy RandomState seeded by the length; ids uniform in [0, 248000); EOS = 248044):
  len1, len17 (EOS at 5, 11), len300 (EOS at 0, 150, 299), len2047, len2051 (last length with every token
  visible to QSA), len2052 and len4200 (QSA sparse; EOS inside, incl. the last token of 2052).

Checks written to checks.json
  * ple_hash: an independent pure-Python implementation of the PLE n-gram hashing in
    docs/maintainer/qwen4_exp-model.md ("Hashing": wrapping int64 multiply, XOR, floor mod, EOS-segment
    rule, [EOS,EOS] initial context) must give exactly the ids transformers feeds to the n-gram table
    (captured with a forward-pre-hook on the embedding) for every prompt.
  * qsa: forward hooks on every Qwen4MoeTextQSAIndexer record, for each query row, how many KV tokens it
    selects. Rows with selected < visible mean the sparse path really ran. With `--qsa-dense-check` the long
    prompts are re-run with the indexer budget lifted (dense-equivalent) and the logprob difference to the
    sparse run is reported: 0 up to 2051 tokens, non-zero beyond.
  * loading: missing/unexpected/mismatched keys of from_pretrained.

Debugging a divergence (`--dump-prompt len17`, default)
  hidden_norms.json: for the debug prompt, per position L2 norms of: embedding output; per layer the PLE
  injection (layer 2 only), the block output (linear_attn / self_attn), the MoE output, the stream state
  after the layer (`stream_norms[layer][pos][stream]`, the 4 hyper-connection streams of 2048) and the
  final hyper-connection mix (the LM-head input). hidden_states.safetensors holds the same tensors in BF16
  ([n, 2048] or [n, 8192] stream-major), keys `embed`, `layerL.ple`, `layerL.block`, `layerL.mlp`,
  `layerL.out`, `final_hidden`. A divergence is localised by comparing these in order; the first quantity
  whose relative error leaves the BF16 noise (~1e-2 relative) names the faulty stage.

Usage (venv: E:\\LLM\\qwen4-ref-venv\\Scripts\\python.exe):
  python tools\\qwen4_ref\\reference_logprobs.py [--ckpt E:\\LLM\\qwen4-synth] [--only len17,len300]
      [--dtype bfloat16|float32] [--logits-dtype float32|bfloat16] [--qsa-dense-check/--no-qsa-dense-check]
      [--dump-prompt len17] [--out-name reference_logprobs.json] [--check-real-buffers]
`--dtype float32` needs about 2x the RAM (about 33 GB); it exists to measure the BF16 noise floor of the
reference itself (`--only` a few prompts).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import urllib.request

import numpy as np
import torch

EOS = 248044
VOCAB_HI = 248000
TOP_K = 8
LM_CHUNK = 256

PROMPT_SPECS = [
    # id, length, EOS positions
    ("len1", 1, []),
    ("len17", 17, [5, 11]),
    ("len300", 300, [0, 150, 299]),
    ("len2047", 2047, [100, 1500]),
    ("len2051", 2051, [64, 1999]),
    ("len2052", 2052, [64, 1000, 2051]),
    ("len4200", 4200, [100, 2050, 2051, 3333]),
]


def build_prompts(only: set[str] | None) -> list[dict]:
    out = []
    for pid, n, eos_pos in PROMPT_SPECS:
        if only and pid not in only:
            continue
        rs = np.random.RandomState(1000 + n)
        toks = rs.randint(0, VOCAB_HI, size=n).astype(np.int64)
        for p in eos_pos:
            toks[p] = EOS
        out.append({"id": pid, "tokens": toks.tolist(), "eos_positions": eos_pos})
    return out


# ---------------------------------------------------------------------------------------------------------
# Independent PLE hashing (docs/maintainer/qwen4_exp-model.md "Hashing"), plain Python integers.
# ---------------------------------------------------------------------------------------------------------
def wrap_i64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


def independent_ngram_ids(tokens: list[int], mult: list[int], sizes: list[int], offsets: list[int],
                          eos: int = EOS, heads_per_ngram: int = 8, ngram: int = 3) -> list[list[int]]:
    """ids[p][h]: t_j = tokens[p-j] unless an EOS occurs in positions p-j..p-1 or p-j < 0 (then EOS)."""
    n = len(tokens)
    rows = []
    for p in range(n):
        t = []
        for j in range(ngram):
            q = p - j
            ok = q >= 0 and all(tokens[k] != eos for k in range(q, p))
            t.append(tokens[q] if ok else eos)
        row = []
        for g in range(2, ngram + 1):
            mix = wrap_i64(t[0] * mult[0])
            for j in range(1, g):
                mix ^= wrap_i64(t[j] * mult[j])
            for h in range((g - 2) * heads_per_ngram, (g - 1) * heads_per_ngram):
                row.append(mix % sizes[h] + offsets[h])  # Python % is floor mod == torch.remainder
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------------------------------------
class Probe:
    """Collects ngram ids, QSA selection counts and (optionally) per-stage tensors for one forward."""

    def __init__(self, model, capture_hidden: bool):
        self.ngram_ids = None
        self.qsa = {}  # layer -> number of selected KV tokens per query row
        self.hidden = {}
        self.handles = []
        lm = model.model
        reg = lambda mod, fn: self.handles.append(mod.register_forward_hook(fn, with_kwargs=True))  # noqa: E731
        for i, layer in enumerate(lm.layers):
            if layer.ple is not None:
                self.handles.append(layer.ple.ple_embedding.ngram_embedding.register_forward_pre_hook(self._ngram))
                if capture_hidden:
                    reg(layer.ple, self._rec(f"layer{i}.ple"))
            if hasattr(layer, "self_attn"):  # layer_type is "indexed_attention" here
                reg(layer.self_attn.indexer, self._qsa(i))
            if capture_hidden:
                blk = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
                reg(blk, self._rec(f"layer{i}.block"))
                reg(layer.mlp, self._rec(f"layer{i}.mlp"))
                reg(layer, self._rec(f"layer{i}.out"))
        if capture_hidden:
            reg(lm.embed_tokens, self._rec("embed"))
            reg(lm.hyper_connection_mixer, self._rec("final_hidden"))

    def _ngram(self, module, args):
        self.ngram_ids = args[0].detach().clone()

    def _qsa(self, layer):
        def hook(module, args, kwargs, output):
            self.qsa[layer] = (output.detach() >= 0).sum(-1)[0].clone()

        return hook

    def _rec(self, name):
        def hook(module, args, kwargs, output):
            t = output[0] if isinstance(output, tuple) else output
            self.hidden[name] = t.detach()[0].clone()

        return hook

    def close(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------
def selected_rows(n: int) -> list[int]:
    rows = {0, 1, 2, n // 4, n // 2, (3 * n) // 4, n - 2, n - 1}
    rows |= {r for r in (2047, 2048, 2049, 2050, 2051, 2052, 2053) if r < n}
    return sorted(r for r in rows if 0 <= r < n)


@torch.no_grad()
def forward_hidden(model, tokens: list[int]) -> torch.Tensor:
    ids = torch.tensor([tokens], dtype=torch.long)
    out = model.model(input_ids=ids, use_cache=False)
    return out.last_hidden_state[0]  # [n, 2048] (BF16 or FP32)


@torch.no_grad()
def head_scores(model, hidden: torch.Tensor, tokens: list[int], logits_dtype: torch.dtype, rows_top8: list[int]):
    n = hidden.shape[0]
    w = model.lm_head.weight
    wl = w.to(logits_dtype) if logits_dtype != w.dtype else w
    target = torch.tensor(tokens[1:] + [0], dtype=torch.long)  # last row has no target
    logprob = torch.empty(n, dtype=torch.float32)
    argmax = torch.empty(n, dtype=torch.long)
    margin = torch.empty(n, dtype=torch.float32)
    top8 = {}
    stats = {"min": 1e30, "max": -1e30, "sum": 0.0, "sumsq": 0.0, "count": 0}
    for s in range(0, n, LM_CHUNK):
        e = min(n, s + LM_CHUNK)
        h = hidden[s:e].to(logits_dtype)
        logits = (h @ wl.T).float()
        lse = torch.logsumexp(logits, dim=-1)
        logprob[s:e] = logits.gather(1, target[s:e, None])[:, 0] - lse
        v, i = logits.topk(TOP_K, dim=-1)
        argmax[s:e] = i[:, 0]
        margin[s:e] = v[:, 0] - v[:, 1]
        for r in rows_top8:
            if s <= r < e:
                top8[r] = (i[r - s].tolist(), (v[r - s] - lse[r - s]).tolist())
        stats["min"] = min(stats["min"], logits.min().item())
        stats["max"] = max(stats["max"], logits.max().item())
        stats["sum"] += logits.double().sum().item()
        stats["sumsq"] += logits.double().pow(2).sum().item()
        stats["count"] += logits.numel()
    mean = stats["sum"] / stats["count"]
    stats["std"] = (stats["sumsq"] / stats["count"] - mean * mean) ** 0.5
    stats["mean"] = mean
    del stats["sum"], stats["sumsq"]
    return logprob, argmax, margin, top8, stats


def to_list(t: torch.Tensor, nd: int | None = None):
    v = t.tolist()
    return v


def real_buffers_check(model) -> dict:
    """Optional network check: the real checkpoint's PLE buffers (24 bytes..128 bytes each, range requests)."""
    base = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
    ua = {"User-Agent": "qwen4-ref-tools"}
    idx = json.loads(urllib.request.urlopen(urllib.request.Request(base + "model.safetensors.index.json", headers=ua)).read())
    res = {}
    for suffix in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        name = f"model.language_model.layers.1.ple.ple_embedding.{suffix}"
        shard = idx["weight_map"][name]

        def rng(a, b):
            h = dict(ua)
            h["Range"] = f"bytes={a}-{b}"
            return urllib.request.urlopen(urllib.request.Request(base + shard, headers=h)).read()

        n = struct.unpack("<Q", rng(0, 7))[0]
        hdr = json.loads(rng(8, 8 + n - 1))[name]
        a, b = hdr["data_offsets"]
        vals = list(struct.unpack(f"<{(b - a) // 8}q", rng(8 + n + a, 8 + n + b - 1)))
        res[suffix] = vals
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=r"E:\LLM\qwen4-synth")
    ap.add_argument("--only", default="")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--logits-dtype", default="float32", choices=["bfloat16", "float32"])
    ap.add_argument("--qsa-dense-check", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dump-prompt", default="len17")
    ap.add_argument("--out-name", default="reference_logprobs.json")
    ap.add_argument("--check-real-buffers", action="store_true")
    ap.add_argument("--fake-quant-group", type=int, default=0,
                    help="emulate symmetric RTN int4 weights with this group size on experts and the "
                         "attention/GDN/shared-expert projections (noise-scale probe for the q4 tolerance)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)
    import transformers
    from transformers import Qwen4MoeForCausalLM

    only = set(filter(None, args.only.split(","))) or None
    prompts = build_prompts(only)
    outdir = os.path.join(args.ckpt, "reference")
    os.makedirs(outdir, exist_ok=True)
    primary = args.out_name == "reference_logprobs.json" and not only  # the run that owns prompts/debug dumps
    if primary:
        with open(os.path.join(outdir, "prompts.json"), "w") as f:
            json.dump({"format": "qwen4-ref-prompts-v1", "eos": EOS, "prompts": prompts}, f)

    dtype = getattr(torch, args.dtype)
    ldt = getattr(torch, args.logits_dtype)
    t0 = time.time()
    model, loading = Qwen4MoeForCausalLM.from_pretrained(args.ckpt, dtype=dtype, output_loading_info=True)
    model.eval()
    if args.fake_quant_group:
        n_q = fake_quantize(model, args.fake_quant_group)
        print(f"fake-quantised {n_q} tensors (int4, group {args.fake_quant_group})", flush=True)
    print(f"loaded in {time.time() - t0:.1f}s; attn={model.config._attn_implementation}", flush=True)
    loading = {k: sorted(v) if not isinstance(v, dict) else sorted(v) for k, v in loading.items()}
    print("loading info:", {k: len(v) for k, v in loading.items()}, flush=True)
    cfg = model.config
    ple_mod = next(l.ple for l in model.model.layers if l.ple is not None).ple_embedding
    mult = ple_mod.layer_multipliers.tolist()
    sizes = ple_mod.ngram_heads_vocab_sizes.tolist()
    offsets = ple_mod.ngram_heads_offsets.tolist()

    checks = {"loading": loading, "ple_hash": {}, "qsa": {}, "qsa_vs_dense": {}, "health": {},
              "ple_buffers": {"layer_multipliers": mult, "ngram_heads_vocab_sizes": sizes,
                              "ngram_heads_offsets": offsets}}
    if args.check_real_buffers:
        real = real_buffers_check(model)
        # The real buffers depend only on the real base (sizes/offsets) / not at all on it (multipliers).
        checks["real_buffers"] = real
        checks["real_multipliers_equal"] = real["layer_multipliers"] == mult
        print("real multipliers equal:", checks["real_multipliers_equal"])

    result = {"format": "qwen4-ref-logprobs-v1", "checkpoint": args.ckpt, "dtype": args.dtype,
              "logits_dtype": args.logits_dtype, "transformers": transformers.__version__,
              "torch": torch.__version__,
              "tie_note": "margin[j] = top1-top2 logit gap of row j; disagreeing argmax with a tiny margin is a tie",
              "prompts": []}
    ok_all = True

    for pr in prompts:
        pid, toks = pr["id"], pr["tokens"]
        n = len(toks)
        capture = primary and pid == args.dump_prompt
        probe = Probe(model, capture)
        t0 = time.time()
        hidden = forward_hidden(model, toks)
        t_fwd = time.time() - t0
        rows = selected_rows(n)
        lp, am, mg, top8, lstats = head_scores(model, hidden, toks, ldt, rows)
        probe.close()

        # --- PLE hash check (independent implementation vs transformers' ids) ---
        hf_ids = probe.ngram_ids[0].tolist()
        mine = independent_ngram_ids(toks, mult, sizes, offsets)
        ple_ok = hf_ids == mine
        checks["ple_hash"][pid] = {"equal": ple_ok, "positions": n}
        ok_all &= ple_ok

        # --- QSA evidence ---
        q = {}
        for layer, counts in sorted(probe.qsa.items()):
            vis = torch.arange(1, n + 1)
            sparse_rows = int((counts < vis).sum())
            q[str(layer)] = {"rows_sparse": sparse_rows, "last_row_selected": int(counts[-1]),
                             "last_row_visible": n, "max_selected": int(counts.max()),
                             "executes_sparse_path": sparse_rows > 0}
        checks["qsa"][pid] = q
        sparse_any = any(v["executes_sparse_path"] for v in q.values())
        n_attn = sum(1 for l in model.model.layers if hasattr(l, "self_attn"))
        expect_sparse = n >= 2052  # first length with a query row that sees more than 2051 tokens
        qsa_ok = len(q) == n_attn and sparse_any == expect_sparse
        checks["qsa"][pid]["_consistent_with_expectation"] = qsa_ok
        ok_all &= qsa_ok

        entry = {"id": pid, "n_tokens": n, "eos_positions": pr["eos_positions"], "first_target": 1,
                 "logprobs": lp[: n - 1].tolist(), "argmax": am[: n - 1].tolist(),
                 "margin": mg[: n - 1].tolist(),
                 "top8": {"rows": sorted(top8), "ids": [top8[r][0] for r in sorted(top8)],
                          "logprobs": [top8[r][1] for r in sorted(top8)]},
                 "next_token": int(am[n - 1]), "next_logprob": float(top8[n - 1][1][0])}
        result["prompts"].append(entry)
        checks["health"][pid] = {"logit": lstats, "hidden_rms": float(hidden.float().pow(2).mean().sqrt()),
                                 "mean_target_logprob": float(lp[: n - 1].mean()) if n > 1 else None,
                                 "forward_seconds": round(t_fwd, 1)}
        print(f"{pid}: n={n} fwd={t_fwd:.1f}s ple_hash_equal={ple_ok} sparse_path={sparse_any} "
              f"logit_std={lstats['std']:.2f} mean_lp={checks['health'][pid]['mean_target_logprob']}", flush=True)

        # --- per-stage dump of the debug prompt ---
        if capture:
            dump_hidden(probe.hidden, outdir, cfg)

        # --- QSA dense-equivalent comparison ---
        if args.qsa_dense_check and n >= 2047:
            # budget just above the visible-token count: every row selects every visible token (dense)
            old = patch_budget(model, (n + 7) // 4 * 4)
            hd = forward_hidden(model, toks)
            lpd, amd, _, topd, _ = head_scores(model, hd, toks, ldt, [n - 1])
            patch_budget(model, old)
            diff = (lp[: n - 1] - lpd[: n - 1]).abs()
            last_s, last_d = top8[n - 1][1][0], topd[n - 1][1][0]
            checks["qsa_vs_dense"][pid] = {
                "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "rows_argmax_changed": int((am[: n - 1] != amd[: n - 1]).sum()),
                "first_row_with_diff_gt_1e-3": (int((diff > 1e-3).nonzero()[0]) if bool((diff > 1e-3).any()) else None),
                "next_token_changed": int(am[n - 1]) != int(amd[n - 1]),
                "next_top1_logprob_sparse": last_s, "next_top1_logprob_dense": last_d,
                "note": "the last row predicts no target: for n=2052 it is the only sparse row, visible only here"}
            print(f"   qsa vs dense: {checks['qsa_vs_dense'][pid]}", flush=True)

    checks["all_ple_hash_equal"] = ok_all
    with open(os.path.join(outdir, args.out_name), "w") as f:
        json.dump(result, f)
    with open(os.path.join(outdir, "checks.json" if args.out_name == "reference_logprobs.json"
                           else args.out_name.replace(".json", "_checks.json")), "w") as f:
        json.dump(checks, f, indent=1)
    print("wrote", outdir, "ple_hash_all_equal:", ok_all)
    return 0 if ok_all else 1


def fake_quant_int4(w: torch.Tensor, group: int) -> torch.Tensor:
    k = w.shape[-1]
    x = w.float().reshape(-1, k // group, group)
    scale = (x.abs().amax(-1, keepdim=True) / 7.0).to(torch.bfloat16).float().clamp_min(1e-12)
    q = (x / scale).round().clamp(-8, 7)
    return (q * scale).reshape(w.shape).to(w.dtype)


@torch.no_grad()
def fake_quantize(model, group: int) -> int:
    suffixes = ("experts.gate_up_proj", "experts.down_proj", "shared_expert.gate_proj.weight",
                "shared_expert.up_proj.weight", "shared_expert.down_proj.weight",
                "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight")
    count = 0
    for name, p in model.named_parameters():
        if name.endswith(suffixes):
            if p.dim() == 3:
                for e in range(p.shape[0]):
                    p[e] = fake_quant_int4(p[e], group)
            else:
                p.copy_(fake_quant_int4(p, group))
            count += 1
    return count


def patch_budget(model, value):
    """Set every QSA indexer token budget; returns the previous values (list) when given an int."""
    idxs = [l.self_attn.indexer for l in model.model.layers if hasattr(l, "self_attn")]
    if isinstance(value, list):
        for m, v in zip(idxs, value):
            m.token_budget = v
        return None
    old = [m.token_budget for m in idxs]
    for m in idxs:
        m.token_budget = value
    return old


def dump_hidden(hidden: dict, outdir: str, cfg) -> None:
    from safetensors.torch import save_file

    S = cfg.hc_count
    norms = {}
    for name, t in hidden.items():
        tf = t.float()
        entry = {"shape": list(t.shape), "rms": float(tf.pow(2).mean().sqrt()),
                 "pos_l2": tf.norm(dim=-1).tolist()}
        if name.endswith(".out"):
            entry["stream_norms"] = tf.reshape(tf.shape[0], S, -1).norm(dim=-1).tolist()  # [pos][stream]
        norms[name] = entry
    with open(os.path.join(outdir, "hidden_norms.json"), "w") as f:
        json.dump({"format": "qwen4-ref-hidden-norms-v1",
                   "note": "layer index 0-based; ple only on the PLE layer (index 1); streams = 4 x hidden 2048",
                   "tensors": norms}, f)
    save_file({k: v.contiguous() for k, v in hidden.items()}, os.path.join(outdir, "hidden_states.safetensors"))


if __name__ == "__main__":
    sys.exit(main())
