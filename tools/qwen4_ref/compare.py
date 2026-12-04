#!/usr/bin/env python3
"""Compare NInfer causal-scoring output against the transformers reference (reference_logprobs.json).

Inputs
  --ref     <ckpt>/reference/reference_logprobs.json   (written by reference_logprobs.py)
  --ninfer  JSON written by the NInfer side, schema "ninfer-score-v1":
              {"format": "ninfer-score-v1",
               "prompts": [{"id": "len300",                 # an id of prompts.json
                            "logprobs": [..],               # n-1 floats (n allowed: extra entry ignored)
                            "argmax":   [..],               # n-1 ints, or n ints (last = next token)
                            "next_logprob": -1.23}]}        # optional: log p(its own next token | prompt)
  The NInfer side is `Engine::score_tokens(tokens, first_target=1, {.argmax = true})` on the token ids of
  `<ckpt>/reference/prompts.json` (apps/score_export shows the call). It returns logprobs[j] =
  log p(tokens[j+1] | tokens[0..j]) and argmax[j], j = 0..n-2, exactly the reference convention. To also
  check the prediction after the last token (and to cover the 1-token prompt, which has no target), score
  tokens + [any extra token] and emit logprobs[:n-1] and argmax[:n]: the first n-1 rows are unaffected by the
  extra token (causal), and argmax[n-1] is the next-token prediction.

  A reference-format JSON of another reference run (e.g. `reference_logprobs.py --dtype float32` or
  `--fake-quant-group 128`) is also accepted as --ninfer, to measure noise floors.

Criteria (per prompt and over all rows; all differences are in nats)
  d_j = |logprob_ninfer[j] - logprob_ref[j]|  (target logprob of the given token; vocabulary-wide softmax)
  * mean(d), p99(d), max(d) against the profile tolerances below
  * top-1 agreement: argmax equality. A disagreement is "explained" when the reference top-1/top-2 logit gap
    of that row is below `--tie-margin` (the two candidates are indistinguishable at the noise floor), so
      agreement_excl_ties = (agree + explained) / rows   must be >= top1_min.
    The strict rate (no tie forgiveness) is reported as well.

Tolerance profiles (`--profile`, each tolerance overridable; numbers are nats)
  bf16   NInfer executes the same BF16 weights as the reference (converter emitting BF16 weights, or exact
         formats); only activation/accumulation rounding and kernel ordering differ.  mean 0.10, p99 0.5,
         max 1.2, top-1 (excl. ties) 0.98, QSA-sparse-row mean 0.15.
         Measured on this checkpoint: transformers BF16 vs transformers FP32 (one BF16 implementation against
         the exact one): mean 0.043..0.059, p99 0.15..0.30, max 0.25..0.82, top-1 excl. ties (gap 0.15)
         >= 0.991, sparse-row mean 0.071. Two independent BF16 implementations differ by up to ~sqrt(2) of
         that. Compare against reference_fp32.json (`--ref`) to isolate NInfer's own noise (about half).
         The wrong-QSA failure (dense attention instead of sparse) gives sparse-row mean ~0.34 and mean 0.17
         on len4200, i.e. is rejected by the sparse-row criterion and by `mean`.
  q4     NInfer executes Q4-quantised recipe weights; the reference runs unquantised BF16/FP32 weights, so
         the differences contain the quantisation error amplified through 8 layers (and MoE set flips).
         mean 0.8, p99 2.5, max 5.0, top-1 (excl. ties, gap 1.0) 0.90, sparse-row mean 1.0.
         Measured with a generic fake-quant (symmetric round-to-nearest int4, group 128, on experts and all
         attention/GDN/shared-expert projections, `reference_logprobs.py --fake-quant-group 128`): mean
         0.47..0.54, p99 1.6..1.7, max 1.8..3.5, top-1 0.58..0.63 strict. The real recipe's format and
         per-tensor choices differ, so these are order-of-magnitude bounds; a quantised comparison cannot
         catch small bugs. For exact verification of a quantised artifact run the BF16 profile against a
         reference evaluated on the dequantised weights.
  If a tolerance is exceeded, the worst rows and the first row above the max tolerance are printed to start
  localisation (compare with hidden_norms.json for the debug prompt).

Exit status 0 when every prompt passes, 1 otherwise, 2 on malformed input.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

# mean / p99 / max absolute logprob difference, minimum top-1 agreement excluding near-ties (ref gap < tie),
# and the mean over the QSA-sparse rows (>= 2051) of the long prompts ("sparse"). Derivation: see the docstring
# and tests/qwen4_ref/README.md (measured noise floors).
PROFILES = {
    "bf16": {"mean": 0.10, "p99": 0.5, "max": 1.2, "top1": 0.98, "tie": 0.15, "sparse": 0.15},
    "q4": {"mean": 0.8, "p99": 2.5, "max": 5.0, "top1": 0.90, "tie": 1.0, "sparse": 1.0},
}


def load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def compare_prompt(ref: dict, got: dict, tol: dict) -> dict:
    n = ref["n_tokens"]
    rows = n - 1
    out = {"id": ref["id"], "n_tokens": n, "rows": rows}
    problems = []
    lp = got.get("logprobs", [])
    am = got.get("argmax", [])
    if rows > 0:
        if len(lp) < rows:
            problems.append(f"logprobs has {len(lp)} entries, need {rows}")
        if len(am) < rows:
            problems.append(f"argmax has {len(am)} entries, need {rows}")
    if problems:
        out.update(ok=False, problems=problems)
        return out

    if rows > 0:
        r_lp = np.asarray(ref["logprobs"], dtype=np.float64)
        n_lp = np.asarray(lp[:rows], dtype=np.float64)
        if not np.all(np.isfinite(n_lp)):
            out.update(ok=False, problems=[f"{int((~np.isfinite(n_lp)).sum())} non-finite NInfer logprobs"])
            return out
        d = np.abs(n_lp - r_lp)
        r_am = np.asarray(ref["argmax"])
        n_am = np.asarray(am[:rows])
        margin = np.asarray(ref["margin"], dtype=np.float64)
        agree = n_am == r_am
        explained = (~agree) & (margin < tol["tie"])
        out["mean_abs"] = float(d.mean())
        out["p99_abs"] = float(np.percentile(d, 99))
        out["max_abs"] = float(d.max())
        out["top1_strict"] = float(agree.mean())
        out["top1_excl_ties"] = float((agree | explained).mean())
        out["disagree_unexplained"] = int((~agree & ~explained).sum())
        if rows > 2051:  # rows >= 2051 are the QSA-sparse ones (query row 2051 first sees more than 2051 tokens)
            sp = d[2051:]
            out["sparse_rows_mean_abs"] = float(sp.mean())
            if out["sparse_rows_mean_abs"] > tol["sparse"]:
                problems.append(f"QSA-sparse rows: mean |dlogprob| {out['sparse_rows_mean_abs']:.4f} > {tol['sparse']}")
        worst = np.argsort(-d)[:5]
        out["worst_rows"] = [{"row": int(j), "ref": float(r_lp[j]), "ninfer": float(n_lp[j]),
                              "abs": float(d[j]), "ref_margin": float(margin[j])} for j in worst]
        over = np.nonzero(d > tol["max"])[0]
        out["first_row_over_max"] = int(over[0]) if over.size else None
        if out["mean_abs"] > tol["mean"]:
            problems.append(f"mean |dlogprob| {out['mean_abs']:.4f} > {tol['mean']}")
        if out["p99_abs"] > tol["p99"]:
            problems.append(f"p99 |dlogprob| {out['p99_abs']:.4f} > {tol['p99']}")
        if out["max_abs"] > tol["max"]:
            problems.append(f"max |dlogprob| {out['max_abs']:.4f} > {tol['max']}")
        if out["top1_excl_ties"] < tol["top1"]:
            problems.append(f"top-1 agreement (excl. ties) {out['top1_excl_ties']:.4f} < {tol['top1']}")

    # Prediction after the last token, when the NInfer side provides it (argmax has n entries).
    if len(am) >= n:
        out["next_token_equal"] = int(am[n - 1]) == ref["next_token"]
        ids, lps = ref["top8"]["ids"][-1], ref["top8"]["logprobs"][-1]
        gap = lps[0] - lps[1]
        out["next_token_ref_gap"] = float(gap)
        if not out["next_token_equal"] and gap >= tol["tie"]:
            problems.append(f"next token {am[n - 1]} != reference {ref['next_token']} (gap {gap:.3f})")
        out["next_token_in_ref_top8"] = int(am[n - 1]) in ids
    # Optional: NInfer's own next-token logprob (score tokens + [its argmax]; logprobs[n-1]). Where QSA first
    # becomes sparse (n = 2052) only the prediction after the last token sees it, so this is the sensitive check.
    if "next_logprob" in got and out.get("next_token_equal"):
        out["next_logprob_abs"] = abs(float(got["next_logprob"]) - ref["next_logprob"])
        if out["next_logprob_abs"] > tol["max"]:
            problems.append(f"next-token logprob differs by {out['next_logprob_abs']:.4f} > {tol['max']}")
    out["ok"] = not problems
    if problems:
        out["problems"] = problems
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default=r"E:\LLM\qwen4-synth\reference\reference_logprobs.json")
    ap.add_argument("--ninfer", required=True)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="bf16")
    ap.add_argument("--mean-abs", type=float)
    ap.add_argument("--p99-abs", type=float)
    ap.add_argument("--max-abs", type=float)
    ap.add_argument("--top1-min", type=float)
    ap.add_argument("--tie-margin", type=float)
    ap.add_argument("--sparse-mean-abs", type=float)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    tol = dict(PROFILES[args.profile])
    for key, val in (("mean", args.mean_abs), ("p99", args.p99_abs), ("max", args.max_abs),
                     ("top1", args.top1_min), ("tie", args.tie_margin),
                     ("sparse", args.sparse_mean_abs)):
        if val is not None:
            tol[key] = val

    ref = load(args.ref)
    got = load(args.ninfer)
    if got.get("format") == "qwen4-ref-logprobs-v1":  # another reference run: map to the NInfer schema
        got = {"format": "ninfer-score-v1",
               "prompts": [{"id": p["id"], "logprobs": p["logprobs"], "argmax": p["argmax"] + [p["next_token"]]}
                           for p in got["prompts"]]}
    if ref.get("format") != "qwen4-ref-logprobs-v1" or got.get("format") != "ninfer-score-v1":
        print("malformed input: expected formats qwen4-ref-logprobs-v1 and ninfer-score-v1", file=sys.stderr)
        return 2
    by_id = {p["id"]: p for p in got["prompts"]}

    results = []
    for rp in ref["prompts"]:
        if rp["id"] not in by_id:
            results.append({"id": rp["id"], "ok": False, "problems": ["missing in NInfer output"]})
            continue
        results.append(compare_prompt(rp, by_id[rp["id"]], tol))

    print(f"profile={args.profile} tolerances={tol}  (reference dtype={ref['dtype']}, logits={ref['logits_dtype']})")
    print(f"{'prompt':9s} {'rows':>5s} {'mean':>8s} {'p99':>8s} {'max':>8s} {'top1':>7s} {'top1*':>7s} {'next':>5s}  status")
    for r in results:
        if "mean_abs" in r:
            nxt = {True: "ok", False: "DIFF", None: "-"}[r.get("next_token_equal")]
            print(f"{r['id']:9s} {r['rows']:5d} {r['mean_abs']:8.4f} {r['p99_abs']:8.4f} {r['max_abs']:8.4f} "
                  f"{r['top1_strict']:7.4f} {r['top1_excl_ties']:7.4f} {nxt:>5s}  {'PASS' if r['ok'] else 'FAIL'}")
        else:
            nxt = {True: "ok", False: "DIFF", None: "-"}[r.get("next_token_equal")]
            print(f"{r['id']:9s} {r.get('rows', 0):5d} {'':8s} {'':8s} {'':8s} {'':7s} {'':7s} {nxt:>5s}  "
                  f"{'PASS' if r['ok'] else 'FAIL'}")
        for p in r.get("problems", []):
            print("    problem:", p)
        if not r["ok"] and r.get("worst_rows"):
            print("    first row over max:", r.get("first_row_over_max"))
            for w in r["worst_rows"]:
                print(f"    worst row {w['row']}: ref {w['ref']:.4f} ninfer {w['ninfer']:.4f} "
                      f"|d|={w['abs']:.4f} ref_margin={w['ref_margin']:.3f}")
    ok = all(r["ok"] for r in results)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"profile": args.profile, "tolerances": tol, "ok": ok, "prompts": results}, f, indent=1)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
