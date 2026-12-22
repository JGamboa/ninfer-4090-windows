"""Exact-vs-sparse global attention batches for a Muse Glimmer artifact (ninfer_muse_sparse_eval).

usage: python run_eval.py <batch>[,<batch>...] [tag-substring,...]

Environment:
  NINFER_MUSE_ARTIFACT          text artifact (.ninfer)
  NINFER_MUSE_DFLASH2_ARTIFACT  artifact with the DFlash2 drafter (dec* batches)
  MUSE_SPARSE_EVAL_DIR          work directory (default profiles/muse_sparse_eval): data/ holds the
                                files of gen_data.py and corpus_real.ids, out/ receives results.jsonl
                                and the SCORE files that cmp_score.py and summarize.py read
  MUSE_SPARSE_EVAL_EXE          harness binary (default build/bench/ninfer_muse_sparse_eval[.exe])

Prepare data/ first:
  python gen_data.py <work>/data corpus <repo-root> 1800000      # real text: this repository
  python gen_data.py <work>/data needle 8700 0.5                 # kind, records, depth
  python run_eval.py tok                                         # corpus_real.txt -> corpus_real.ids
A record is about 29.2 tokens: 1090 / 4370 / 8700 / 22000 / 35000 records are 32K / 128K / 254K /
641K / 1.02M prompt tokens.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("MUSE_SPARSE_EVAL_DIR", os.path.join(ROOT, "profiles", "muse_sparse_eval"))
DATA, OUT = os.path.join(WORK, "data"), os.path.join(WORK, "out")
EXE = os.environ.get("MUSE_SPARSE_EVAL_EXE", os.path.join(
    ROOT, "build", "bench", "ninfer_muse_sparse_eval" + (".exe" if os.name == "nt" else "")))
TEXT = os.environ.get("NINFER_MUSE_ARTIFACT", "")
DF2 = os.environ.get("NINFER_MUSE_DFLASH2_ARTIFACT", "")


def sp(**kw):
    return ["--global-attention", "sparse", "--sparse-attention", ",".join(f"{k}={v}" for k, v in kw.items())]


# name -> options; the attended budget is (sink + top + local) * 64 tokens.
CONFIGS = {
    "exact": [],
    "s4k": sp(top=31, local=32),
    "s8k": sp(top=96, local=32),
    "s16k": sp(top=223, local=32),
    "s10k_sl": sp(top=128, local=32, shortlist=1024),  # default
    "s8k_sl": sp(top=96, local=32, shortlist=1024),
    "s32k": sp(top=479, local=32),
    "s8k_g32": sp(top=96, local=32, summary=32),
    "s8k_g16": sp(top=96, local=32, summary=16),
    "s16k_g32": sp(top=223, local=32, summary=32),
    "s16k_g16": sp(top=223, local=32, summary=16),
    "s32k_g16": sp(top=479, local=32, summary=16),
    "s8k_t1": sp(top=96, local=32, tile=1),  # per-column selection
    "s8k_l8": sp(top=119, local=8),          # same budget, smaller local window
    "w8k": sp(top=1, local=128),             # sink + window baseline (top=1 is the minimum)
}
MAIN = ("s8k", "s16k", "s16k_g16", "s32k_g16")
DRAFT = ["--spec", "dflash2", "--draft-tokens", "7"]
LONG = ["--max-context", "1048576"]


def run(tag, artifact, args):
    started = time.time()
    p = subprocess.run([EXE, artifact] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    rec = {"tag": tag, "wall": round(time.time() - started, 1), "rc": p.returncode}
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if lines:
        rec.update(json.loads(lines[-1]))
    if p.returncode != 0:
        rec["stderr"] = p.stderr[-600:]
    with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    keys = ("tag", "rc", "wall", "prefill_tok_s", "decode_ms_per_round", "mean_nll", "tok_s", "spec_tokens_per_round")
    print(json.dumps({k: rec[k] for k in keys if k in rec}), flush=True)
    if p.returncode != 0:
        print(p.stderr[-600:], flush=True)


def chat(data, cfg, extra=(), max_new=256):
    return (f"chat:{data}:{cfg}", TEXT,
            ["chat", "--prompt-file", os.path.join(DATA, data), "--max-new", str(max_new)] + CONFIGS[cfg] + list(extra))


def score(ids, n, cfg, first=1):
    return (f"score:{ids}:{n}:{first}:{cfg}", TEXT,
            ["score", "--ids", os.path.join(DATA, ids), "--tokens", str(n), "--first-target", str(first),
             "--out", os.path.join(OUT, f"score_{ids}_{n}_{first}_{cfg}.bin")] + CONFIGS[cfg])


def gen(ids, n, cfg, name, max_new=256, temp=0.0, seed=1, art=None, extra=(), out=None):
    args = ["generate", "--ids", os.path.join(DATA, ids), "--tokens", str(n), "--max-new", str(max_new),
            "--temperature", str(temp), "--seed", str(seed)] + CONFIGS[cfg] + list(extra)
    if out:
        args += ["--out", os.path.join(DATA, out)]
    return (f"gen{name}:{ids}:{n}:{cfg}:t{temp}", art or TEXT, args)


def needles(records, cfgs, depths=(10, 50, 90), extra=()):
    return [chat(f"needle_n{records}_d{d:02d}.txt", c, extra) for c in cfgs for d in depths]


def kl(n, cfgs, seeds, new=256):
    """Sample from the exact model at temperature 1, then score the sample with every config:
    mean(logp_exact - logp_sparse) over the sampled tokens estimates KL(exact || sparse)."""
    items = []
    for sd in seeds:
        out = f"klsample_{n}_{sd}.ids"
        items.append(gen("corpus_real.ids", n, "exact", f"kl{sd}", new, 1.0, sd, out=out))
        items += [score(out, n + new, c, first=n) for c in ("exact",) + tuple(cfgs)]
    return items


def decode(n, cfgs):
    return ([gen("corpus_real.ids", n, c, "greedy") for c in cfgs] +
            [gen("corpus_real.ids", n, c, "df2", art=DF2, extra=DRAFT) for c in cfgs])


BATCHES = {
    "tok": [("tokenize", TEXT, ["tokenize", "--text", os.path.join(DATA, "corpus_real.txt"),
                                "--out", os.path.join(DATA, "corpus_real.ids")])],
    # perplexity of real text through the scoring (prefill) route
    "ppl64": [score("corpus_real.ids", 65536, c) for c in CONFIGS],
    "ppl128": [score("corpus_real.ids", 131072, c) for c in ("exact", "s4k", "s8k", "s8k_g16") + MAIN[1:]],
    "ppl256": [score("corpus_real.ids", 262144, c) for c in ("exact", "s8k", "s8k_g32", "s8k_g16", "s16k_g32") + MAIN[1:]],
    # retrieval through chat (prefill + decode)
    "needle32": needles(1090, ("exact", "s4k", "s8k")),
    "needle128": needles(4370, ("exact", "s8k", "s16k_g16")),
    "needle256": needles(8700, ("exact",), (50,)) + needles(8700, ("s8k", "s16k", "s16k_g16")),
    "retr128": [chat(f"{k}_n4370_d30.txt", c) for k in ("multi", "kv", "hop") for c in ("exact", "s8k_g16", "s16k_g16")],
    "retr256": [chat(f"{k}_n8700_d30.txt", c) for k in ("multi", "kv", "hop") for c in ("s8k_g16", "s16k", "s16k_g16")],
    "needle643": needles(22000, ("s16k", "s8k_g16"), (10, 50), LONG),
    "needle1m": needles(35000, ("s16k", "s8k_g16"), (10, 50), LONG),
    "needle1m_exact": needles(35000, ("exact",), (50,), LONG),
    # KL estimate and the decode route
    "kl64": kl(65536, ("s8k", "s16k", "s8k_g16", "s16k_g16", "s32k_g16"), (1, 2, 3, 4)),
    "kl256": kl(262144, ("s8k_g16", "s16k_g16"), (1, 2)),
    "dec64": decode(65536, ("exact", "s8k", "s16k", "s16k_g16")),
    "dec256": decode(262144, ("exact", "s8k", "s16k", "s8k_g16", "s16k_g16", "s32k_g16")),
    # call shortlist (exact KL samples of kl64/kl256 are reused when present)
    "sl_retr": needles(8700, ("s10k_sl", "s8k_sl")) +
               [chat(f"{k}_n8700_d30.txt", c) for k in ("multi", "kv", "hop") for c in ("s10k_sl", "s8k_sl")] +
               needles(35000, ("s10k_sl",), (10, 50), LONG),
    "sl_kl": [score(f"klsample_{n}_{sd}.ids", n + 256, c, first=n)
              for n, seeds in ((65536, (1, 2, 3, 4)), (262144, (1, 2))) for sd in seeds
              for c in ("s10k_sl", "s8k_sl")],
    "sl_dec": [gen("corpus_real.ids", 262144, c, "df2", art=DF2, extra=DRAFT) for c in ("s10k_sl", "s8k_sl")],
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or not TEXT:
        raise SystemExit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    for name in sys.argv[1].split(","):
        for tag, artifact, args in BATCHES[name]:
            if only is None or any(o in tag for o in only):
                run(tag, artifact, args)
