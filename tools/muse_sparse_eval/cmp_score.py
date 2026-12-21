"""Compare SCORE files against the exact one: python3 cmp_score.py <exact.bin> <other.bin>... [--from N]"""
import struct, sys, math, array, os
def load(p):
    b = open(p, "rb").read()
    n = struct.unpack_from("<i", b, 0)[0]
    lp = array.array("f"); lp.frombytes(b[4:4 + 4 * n])
    am = array.array("i"); am.frombytes(b[4 + 4 * n:4 + 8 * n])
    tg = array.array("i"); tg.frombytes(b[4 + 8 * n:4 + 12 * n])
    return lp, am, tg
args = [a for a in sys.argv[1:] if not a.startswith("--")]
start = 0
for i, a in enumerate(sys.argv):
    if a == "--from": start = int(sys.argv[i + 1]); args.remove(sys.argv[i + 1])
ref = load(args[0])
def stats(x, lo, hi):
    lp, am, tg = x; rlp, ram, _ = ref
    n = hi - lo
    nll = -sum(lp[lo:hi]) / n; rnll = -sum(rlp[lo:hi]) / n
    agree = sum(1 for i in range(lo, hi) if am[i] == ram[i]) / n
    acc = sum(1 for i in range(lo, hi) if am[i] == tg[i]) / n
    racc = sum(1 for i in range(lo, hi) if ram[i] == tg[i]) / n
    d = sorted(abs(lp[i] - rlp[i]) for i in range(lo, hi))
    return (f"nll {nll:.4f} (exact {rnll:.4f}, d {nll-rnll:+.4f}, ppl x{math.exp(nll-rnll):.4f}) "
            f"top1-agree {agree*100:.2f}% acc {acc*100:.2f}% (exact {racc*100:.2f}%) "
            f"|dlp| mean {sum(d)/n:.4f} p99 {d[int(n*0.99)]:.3f} max {d[-1]:.2f}")
n = len(ref[0])
for p in args[1:]:
    x = load(p)
    m = min(n, len(x[0]))
    print(os.path.basename(p))
    print("  all      ", stats(x, start, m))
    if m - start > 20000:
        q = (m - start) // 4
        for k in range(4):
            print(f"  q{k+1} [{start+k*q},{start+(k+1)*q})", stats(x, start + k * q, start + (k + 1) * q))
