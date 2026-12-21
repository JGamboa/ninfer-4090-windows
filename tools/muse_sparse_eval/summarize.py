"""Tables from the results.jsonl of run_eval.py: python summarize.py <work>/out [kl-context]

  chat runs      answer found in the generated text (reasoning or content), prefill and decode speed
  generate runs  speed, greedy prefix shared with the exact run, DFlash2 acceptance
  kl-context     KL(exact || sparse) estimate from the klsample score files of that context
"""
import array, glob, json, math, os, struct, sys

ANSWERS = {"needle": "7391-QX-4408", "multi": "7391-QX-4408", "kv": "6042", "hop": "55173"}


def load_score(path):
    b = open(path, "rb").read()
    n = struct.unpack_from("<i", b, 0)[0]
    lp = array.array("f"); lp.frombytes(b[4:4 + 4 * n])
    am = array.array("i"); am.frombytes(b[4 + 4 * n:4 + 8 * n])
    return lp, am


out = sys.argv[1]
rows = {}
for line in open(os.path.join(out, "results.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    if r.get("rc") == 0:
        rows[r["tag"]] = r  # the last run of a tag wins

for tag, r in rows.items():
    if not tag.startswith("chat:"):
        continue
    _, data, cfg = tag.split(":")
    answer = ANSWERS[data.split("_")[0]]
    text = r.get("reasoning", "") + r.get("content", "")
    print(f"{data:24s} {cfg:10s} prompt {r['prompt_tokens']:8d}  prefill {r['prefill_tok_s']:6.0f} tok/s  "
          f"decode {r['decode_ms_per_round']:6.2f} ms/round  {'HIT ' if answer in text else 'MISS'}"
          f"{' (final answer)' if answer in r.get('content', '') else ''}")

exact = {}
for tag, r in rows.items():
    if tag.startswith("gen") and not tag.startswith("genkl") and tag.split(":")[3] == "exact":
        exact[(tag.split(":")[0], tag.split(":")[2])] = r["generated_ids"]
for tag, r in rows.items():
    if not tag.startswith("gen") or tag.startswith("genkl"):
        continue
    kind, _, n, cfg, _ = tag.split(":")
    got, ref, shared = r["generated_ids"], exact.get((kind, n), []), 0
    while shared < min(len(got), len(ref)) and got[shared] == ref[shared]:
        shared += 1
    line = (f"{kind:9s} ctx {int(n):7d} {cfg:10s} prefill {r['prefill_tok_s']:6.0f} tok/s  "
            f"decode {r['decode_ms_per_round']:6.2f} ms/round {r['decode_tok_s']:6.1f} tok/s  "
            f"greedy prefix shared with exact {shared}/{len(got)}")
    if "spec_tokens_per_round" in r:
        line += f"  accept {100 * r['spec_accept_rate']:.1f}%  {r['spec_tokens_per_round']:.2f} tok/round"
    print(line)

if len(sys.argv) > 2:
    n = int(sys.argv[2])
    refs = sorted(glob.glob(os.path.join(out, f"score_klsample_{n}_*.ids_*_{n}_exact.bin")))
    cfgs = sorted({os.path.basename(p).split(f"_{n}_", 2)[2][:-4]
                   for p in glob.glob(os.path.join(out, f"score_klsample_{n}_*.bin"))} - {"exact"})
    for cfg in cfgs:
        d, agree = [], 0
        for ref in refs:
            other = ref.replace("_exact.bin", f"_{cfg}.bin")
            if os.path.exists(other):
                (a, aa), (b, ba) = load_score(ref), load_score(other)
                d += [a[i] - b[i] for i in range(len(a))]
                agree += sum(1 for i in range(len(a)) if aa[i] == ba[i])
        if len(d) > 1:
            mean = sum(d) / len(d)
            se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
            print(f"kl ctx {n:7d} {cfg:10s} tokens {len(d):5d}  KL {mean:+.4f} nats (se {se:.4f})  "
                  f"top-1 agreement {100 * agree / len(d):.1f}%")
