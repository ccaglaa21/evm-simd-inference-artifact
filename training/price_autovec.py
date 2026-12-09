#!/usr/bin/env python3
# price_autovec.py -- The gas schedule and the gas results when a fifth build is taken into account: the default
# compile options of evmone with the auto-vectorizer of the compiler on and without the hand-written vector
# paths (run_autovec.sh). The scalar fallback build of the paper switches the auto-vectorizer off, so it is the
# slowest build that a client could ship. This script answers four questions from measured times.
#   1. How fast is the auto-vectorized build on each added instruction, against the scalar fallback build and
#      against the vector build of the same machine?
#   2. Does the schedule of the paper cover the auto-vectorized build?
#   3. What are the schedule and the gas ratios when the auto-vectorized build is added to the four builds, and
#      when it takes the place of the scalar fallback build?
#   4. How do the times of the dense-layer and Gram-matrix paths on the auto-vectorized build compare with the
#      scalar fallback build and the vector build of the same machine?
#   Input:  outputs/price_calibration_runs/*_price_*.txt (four builds of the paper, three runs each)
#           outputs/autovec_runs/<machine>_run<1,2,3>_price_autovec.txt (run_autovec.sh; x86, arm64 or both)
#           outputs/autovec_runs/<machine>_run<1,2,3>_gram_autovec.txt and <machine>_run<1,2,3>_autovec.txt
#           outputs/scaling_runs/* (gram_views and rowmacc_scaling on the four builds of the paper)
#           outputs/timed_summary.txt (compute gas of every path, as measured)
#   Output: outputs/price_autovec.txt
# The derivation of the schedule is the one of training/price_calibration.py. The checks of
# training/price_sensitivity.py are repeated first, and the script stops if one of them fails.
# Usage (from the repository root): python3 training/price_autovec.py
import math, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_sensitivity as ps

ADIR = "outputs/autovec_runs"
TDIR = "outputs/scaling_runs"                           # gram_views and rowmacc_scaling on the four builds of the paper
PAPER = [(ps.DIR, p, b, label) for p, b, label in ps.BUILDS]
AUTO = [(ADIR, "x86", "autovec", "x86-64, auto-vectorized build"), (ADIR, "arm64", "autovec", "AArch64, auto-vectorized build")]
XGATHER = (22, 1)                                       # call, per index (constants of the patches)


def tab(path, head):                                    # a table of gram_views or rowmacc_scaling, as in timed_summary.py
    L = open(path).read().split("\n"); i = next(n for n, x in enumerate(L) if x.startswith(head)); hdr = [h.strip() for h in L[i + 1].split(" | ")]; rows = []
    for x in L[i + 2:]:
        f = [y.strip() for y in x.split(" | ")]
        if len(f) < len(hdr): break
        rows.append(dict(zip(hdr, f)))
    return rows


def times(build):
    d, p, b, _ = build
    runs = [ps.table(f"{d}/{p}_run{r}_price_{b}.txt") for r in ps.RUNS]
    return runs[0], {k: statistics.median(run[k]["ns"] for run in runs) for k in runs[0]}


def rate(C, t):
    return min(t[k] / 20 for k in C if k[0] == "REF_STEP" and "end of run" not in k[1])


def schedule(C, T):                                     # the derivation of price_calibration.py for the builds in T
    r = {pb: rate(C, t) for pb, t in T.items()}
    need = lambda k: max(T[pb][k] / r[pb] for pb in T)
    s = {}
    for k in C:
        if k[1].startswith("fixed price"): s[k[0]] = max(s.get(k[0], 0), math.ceil(need(k)))
    for i in ("XMACC_N", "XMACC_N16", "XMACC_V", "XMATMUL"):
        unit = [k for k in C if k[0] == i and C[k]["strided"] == 0]; best = None
        for G in range(1, 65):
            for E in (range(0, 65) if i == "XMATMUL" else [0]):
                call = max(0, math.ceil(max(need(k) - G * C[k]["groups"] - E * C[k]["entries"] for k in unit)))
                obj = statistics.mean((call + G * C[k]["groups"] + E * C[k]["entries"]) / need(k) for k in unit)
                if best is None or obj < best[0] - 1e-12: best = (obj, call, E, G)
        _, call, E, G = best
        st = [k for k in C if k[0] == i and C[k]["strided"] > 0]
        S = max(0, math.ceil(max((need(k) - call - G * C[k]["groups"] - E * C[k]["entries"]) / C[k]["strided"] for k in st))) if st else 0
        s[i] = (call, E, G, S)
    return s


def charge(s, C, k):                                    # gas that schedule s charges for case k, None for the references
    v = s.get(k[0])
    if k[0] == "XGATHER": return XGATHER[0] + XGATHER[1] * k[2]
    if isinstance(v, tuple): return v[0] + v[1] * C[k]["entries"] + v[2] * C[k]["groups"] + v[3] * C[k]["strided"]
    if isinstance(v, int) and k[1].startswith("fixed price"): return v
    return None


def ratios(s, D, Gm, copies):
    d = [[gS / x for x in ps.dense(s, I)] for I, (gS, gB, gN, gN16, gM) in D]
    g = []
    for (_, R, Cc, (gV, gK, gMV, gMK, gS)), cp in zip(Gm, copies):
        V, MV, K, MK = ps.gram(s, R, Cc); g.append([gS / V, gS / (K + cp), gS / MV, gS / (MK + cp)])
    rng = lambda rows, i: "%.2f to %.2f" % (min(x[i] for x in rows), max(x[i] for x in rows))
    return [rng(d, 0), rng(d, 1), rng(d, 3), rng(g, 0), rng(g, 1), rng(g, 2)]


def main():
    out = []; w = out.append
    auto = [b for b in AUTO if all(os.path.exists(f"{b[0]}/{b[1]}_run{r}_price_{b[2]}.txt") for r in ps.RUNS)]
    if not auto: sys.exit("no files of run_autovec.sh in %s; nothing is written" % ADIR)
    C = None; T = {}; same = True
    for b in PAPER + auto:
        c, t = times(b)
        if C is None: C = c
        same = same and list(c.keys()) == list(C.keys())
        T[(b[1], b[2])] = t
    paper = {pb: T[pb] for pb in [(b[1], b[2]) for b in PAPER]}
    full = schedule(C, paper)
    ok = same and all(full[k] == v for k, v in ps.PATCHES.items())
    text = open("outputs/timed_summary.txt").read()
    D = [(int(f[0]), [int(x) for x in f[1:6]]) for f in ps.rows_of(text, "DENSE LAYER (rowmacc_scaling)", 10)]
    Gm = [(f[0], int(f[1]), int(f[2]), [int(x) for x in f[3:8]]) for f in ps.rows_of(text, "GRAM MATRIX (gram_views)", 12)]
    for I, (gS, gB, gN, gN16, gM) in D: ok = ok and ps.dense(full, I) == (gB, gN, gN16, gM)
    copies = []
    for _, R, Cc, (gV, gK, gMV, gMK, gS) in Gm:
        V, MV, K, MK = ps.gram(full, R, Cc); ok = ok and (V, MV) == (gV, gMV) and gK - K == gMK - MK and gK - K > 0
        copies.append(gK - K)
    w("FIFTH BUILD: default compile options with the auto-vectorizer on, without the hand-written vector paths")
    w("Source: %s (four builds of the paper), %s (run_autovec.sh), outputs/timed_summary.txt (measured compute gas)" % (ps.DIR, ADIR))
    w("Auto-vectorized builds found: " + ", ".join(b[3] for b in auto))
    w("CHECK, the case list is the same in all files, the schedule of the four builds equals the constants of the patches, and the closed forms equal the measured compute gas in %d dense-layer rows and %d Gram rows: %s" % (len(D), len(Gm), "PASSED" if ok else "FAILED"))
    if not ok: print("\n".join(out)); sys.exit("*** CHECK FAILED: nothing is written ***")
    for b in auto:
        f = "%s/%s_autovec_loops.txt" % (ADIR, b[1])
        if os.path.exists(f):
            for ln in open(f).read().split("\n")[:4]: w("%s | %s" % (b[1], ln))
    w("")
    w("REFERENCE RATE r (ns per gas of the scalar multiply-accumulate step, smallest of three program lengths)")
    for b in PAPER + auto: w("%34s | %.3f" % (b[3], rate(C, T[(b[1], b[2])])))
    fam = []
    for k in C:
        if charge(full, C, k) is not None and k[0] not in fam: fam.append(k[0])
    for b in auto:
        p = b[1]; vec = (p, "avx2" if p == "x86" else "neon"); sc = (p, "scalar"); a = (p, "autovec")
        w("")
        w("1. TIME OF THE ADDED INSTRUCTIONS, %s: median over the cases of each instruction (smallest to largest)" % b[3])
        w("%-10s | %5s | %-34s | %-34s" % ("", "cases", "scalar fallback / auto-vectorized", "auto-vectorized / vector build"))
        allf, allv = [], []
        for i in fam:
            ks = [k for k in C if k[0] == i and charge(full, C, k) is not None]
            f = [T[sc][k] / T[a][k] for k in ks]; v = [T[a][k] / T[vec][k] for k in ks]; allf += f; allv += v
            w("%-10s | %5d | %-34s | %-34s" % (i, len(ks), "%.2f (%.2f to %.2f)" % (statistics.median(f), min(f), max(f)), "%.2f (%.2f to %.2f)" % (statistics.median(v), min(v), max(v))))
        w("%-10s | %5d | %-34s | %-34s" % ("all", len(allf), "%.2f (%.2f to %.2f)" % (statistics.median(allf), min(allf), max(allf)), "%.2f (%.2f to %.2f)" % (statistics.median(allv), min(allv), max(allv))))
        w("Reference step (standard instructions), 4096 steps: scalar fallback / auto-vectorized %.2f, auto-vectorized / vector build %.2f" % tuple(
            [x for k in C if k[0] == "REF_STEP" and k[2] == 4096 and "end of run" not in k[1] for x in (T[sc][k] / T[a][k], T[a][k] / T[vec][k])]))
        w("")
        w("2. COVERAGE BY THE SCHEDULE OF THE PAPER, %s: time of a case divided by the time that its gas covers at the reference rate of the build (at most 1 means covered)" % b[3])
        r = rate(C, T[a]); vals = [(T[a][k] / (charge(full, C, k) * r), k) for k in C if charge(full, C, k) is not None]
        m = max(vals); over = [v for v in vals if v[0] > 1.0 + 1e-12]
        w("cases %d | largest %.3f (%s, %s, n=%d) | median %.3f | cases above 1: %d" % (len(vals), m[0], *m[1], statistics.median(v for v, _ in vals), len(over)))
        for v, k in sorted(over, reverse=True)[:12]: w("    above 1: %.3f  %s, %s, n=%d" % (v, *k))
    w("")
    w("3. SCHEDULE AND GAS RATIOS (Path S to each path, smallest to largest over the measured sizes)")
    sets = [("four builds (paper)", paper), ("four builds and the auto-vectorized", dict(T)),
            ("vector and auto-vectorized, no scalar fallback", {pb: t for pb, t in T.items() if pb[1] != "scalar" and pb[0] in [b[1] for b in auto]})]
    if len(auto) < len(AUTO):
        w("Note: an auto-vectorized build exists for %s only; the third schedule covers the vector build and the auto-vectorized build of that machine." % ", ".join(b[1] for b in auto))
    w("%-46s | %5s | %-24s | %-13s | %-13s | %-13s | %-13s | %-13s | %-13s" % ("builds that the schedule covers", "XMACC", "XMATMUL (call,entry,group,strided)", "dense S/B", "dense S/N", "dense S/M", "Gram S/V", "Gram S/K", "Gram S/MV"))
    S = {}
    for name, Ts in sets:
        s = schedule(C, Ts); S[name] = s
        w("%-46s | %5d | %-34s | " % (name, s["XMACC"], "%d, %d, %d, %d" % s["XMATMUL"]) + " | ".join("%-13s" % x for x in ratios(s, D, Gm, copies)))
    w("")
    w("SCHEDULES IN FULL (fixed work: gas; size-dependent: call, entry, group of eight, strided or packed element)")
    w("%-10s | " % "" + " | ".join("%-46s" % n for n, _ in sets))
    for k in ps.PATCHES:
        f = lambda v: ("%d" % v) if isinstance(v, int) else "%d, %d, %d, %d" % v
        w("%-10s | " % k + " | ".join("%-46s" % f(S[n][k]) for n, _ in sets))
    for b in auto:                                      # times of the paths, when the two other programs were run as well
        p = b[1]; v = "avx2" if p == "x86" else "neon"
        for title, mid, paths in (("GRAM MATRIX (gram_views)", "gram_", ["V", "K", "MV", "MK", "S"]), ("DENSE LAYER (rowmacc_scaling)", "", ["S", "B", "N", "N16", "M"])):
            f = lambda d, bb, r: "%s/%s_run%d_%s%s.txt" % (d, p, r, mid, bb)
            if not all(os.path.exists(f(ADIR, "autovec", r)) for r in ps.RUNS): continue
            w("")
            w("4. TIME OF THE PATHS, %s, %s: time of Path S divided by the time of the path, smallest to largest over the sizes (medians of three runs)" % (title, p))
            for d, bb, label in ((ADIR, "autovec", "auto-vectorized build"), (TDIR, "scalar", "scalar fallback build"), (TDIR, v, "vector build")):
                R = [tab(f(d, bb, r), "TIME, COMPUTE") for r in ps.RUNS]; tr = {q: [] for q in paths if q != "S"}
                for i in range(len(R[0])):
                    m = {q: statistics.median(float(t[i][q]) for t in R) for q in paths}
                    for q in tr: tr[q].append(m["S"] / m[q])
                w("%24s | " % label + ", ".join("S/%s %.2f to %.2f" % (q, min(x), max(x)) for q, x in tr.items()))
            R = {bb: [tab(f(d, bb, r), "TIME, COMPUTE") for r in ps.RUNS] for d, bb in ((ADIR, "autovec"), (TDIR, "scalar"), (TDIR, v))}
            w("Time of the same path on two builds, smallest to largest over the sizes:")
            for num, den, label in (("scalar", "autovec", "scalar fallback / auto-vectorized"), ("autovec", v, "auto-vectorized / vector build")):
                x = {q: [statistics.median(float(t[i][q]) for t in R[num]) / statistics.median(float(t[i][q]) for t in R[den]) for i in range(len(R[num][0]))] for q in paths}
                w("%36s | " % label + ", ".join("%s %.2f to %.2f" % (q, min(y), max(y)) for q, y in x.items()))
    w("")
    w("*** AUTOVEC ANALYSIS COMPLETE ***")
    t = "\n".join(out) + "\n"; open("outputs/price_autovec.txt", "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
