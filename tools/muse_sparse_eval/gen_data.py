"""Synthetic retrieval prompts (needle, multi-needle, key-value, multi-hop) and the real-text corpus.

  python gen_data.py <dir> corpus <root> <bytes>      docs/**/*.md, src/**/*.cpp, src/**/*.h of <root>
  python gen_data.py <dir> <kind> <records> <depth>   kind: needle | multi | kv | hop; depth in [0, 1]

Every prompt is a list of shipment records (about 29 tokens each) followed by one question; the
fact that answers it sits at the given depth. multi adds two distractor codes, kv asks for a field
of an ordinary-looking record, hop needs two records at different depths.
"""
import random, sys, os, glob
W = ["marble","umber","basalt","sable","quartz","nectar","cedar","harbor","dune","raven","ember","jade",
     "velvet","krill","iris","pearl","yarrow","lumen","onyx","willow","garnet","tundra","falcon","cobalt"]
def record(i, rng):
    a, b, c, d = (rng.choice(W) for _ in range(4))
    return (f"Record {i:05d}: shipment {a.upper()}-{rng.randint(100,999)} of {b} {c} left depot {d} "
            f"on day {rng.randint(1,365)} with weight {rng.randint(100,9999)} kg.")
def build(n, kind, depth, seed=0):
    rng = random.Random(1234 + seed)
    lines = [record(i, rng) for i in range(n)]
    at = min(n - 1, max(0, int(n * depth)))
    if kind == "needle":
        lines[at] = f"Record {at:05d}: IMPORTANT - the vault override code for Project Aurora is 7391-QX-4408."
        q, ans = "what is the vault override code for Project Aurora? Answer with the code only.", "7391-QX-4408"
    elif kind == "multi":
        spots = {"Aurora": ("7391-QX-4408", at), "Borealis": ("2086-MK-7715", (at + n // 3) % n),
                 "Cygnus": ("5540-ZT-1293", (at + 2 * n // 3) % n)}
        for name, (code, p) in spots.items():
            lines[p] = f"Record {p:05d}: IMPORTANT - the vault override code for Project {name} is {code}."
        q, ans = "what is the vault override code for Project Aurora? Answer with the code only.", "7391-QX-4408"
    elif kind == "kv":
        # An ordinary-looking record with a unique shipment id: no salience marker.
        lines[at] = f"Record {at:05d}: shipment ZEPHYR-9137 of cobalt willow left depot garnet on day 211 with weight 6042 kg."
        q, ans = "what was the weight in kg of shipment ZEPHYR-9137? Answer with the number only.", "6042"
    elif kind == "hop":
        p2 = (at + n // 2) % n
        lines[at] = f"Record {at:05d}: note - the courier assigned to shipment ZEPHYR-9137 is agent Halcyon."
        lines[p2] = f"Record {p2:05d}: note - the badge number of agent Halcyon is 55173."
        q, ans = "what is the badge number of the courier assigned to shipment ZEPHYR-9137? Answer with the number only.", "55173"
    else:
        raise SystemExit("kind")
    return "\n".join(lines) + "\n\nQuestion: " + q, ans
if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if sys.argv[2] == "corpus":
        root, limit = sys.argv[3], int(sys.argv[4])
        files = sorted(glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True))
        files += sorted(glob.glob(os.path.join(root, "src", "**", "*.cpp"), recursive=True))
        files += sorted(glob.glob(os.path.join(root, "src", "**", "*.h"), recursive=True))
        buf, size = [], 0
        for f in files:
            try: t = open(f, encoding="utf-8").read()
            except Exception: continue
            piece = f"\n\n===== {os.path.relpath(f, root)} =====\n" + t
            buf.append(piece); size += len(piece)
            if size >= limit: break
        open(os.path.join(out, "corpus_real.txt"), "w", encoding="utf-8", newline="\n").write("".join(buf))
        print("corpus bytes", size, "files", len(buf))
    else:
        kind, n, depth = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
        text, ans = build(n, kind, depth)
        name = f"{kind}_n{n}_d{int(depth*100):02d}.txt"
        open(os.path.join(out, name), "w", encoding="utf-8", newline="\n").write(text)
        print(name, len(text), ans)
