#!/usr/bin/env python3
# price_extra.py -- Reads the outputs of run_extra.sh (outputs/extra_runs) and of a pinned session of run_views.sh
# (outputs/pinned_runs, when present) and answers four questions from measured times.
#   1. Does the schedule of the paper cover XMACC_V and XMATMUL when the last group of a row is partial
#      (n mod 8 != 0), among them the three products of the network contract of Path M? The reference rate is
#      the one of the same run, as in training/price_calibration.py.
#   2. Do the patches change the time of standard instructions? Execution time and analysis time of the same
#      programs on an unpatched evmone and on the patched vector build.
#   3. x86-64: how does a scalar build that is compiled for the native instruction set compare with the scalar
#      fallback build of the paper (reference rate, coverage of the 91 priced cases, time ratios of the paths)?
#   4. Does a session that is pinned to one core give the same time ratios as the session of the paper?
#   5. How much memory can one call pay for under the per-transaction cap?
#   Input:  outputs/extra_runs/<machine>_run<1,2,3>_extra_<build>.txt, _std_unpatched.txt, _std_patched.txt,
#           _price_native.txt, _gram_native.txt, _native.txt; outputs/pinned_runs/* ; outputs/scaling_runs/*
#   Output: outputs/price_extra.txt
# Usage (from the repository root): python3 training/price_extra.py
import os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_sensitivity as ps

EDIR, PDIR, TDIR = "outputs/extra_runs", "outputs/pinned_runs", "outputs/scaling_runs"
V_CALL, V_GROUP, V_STRIDED = 50, 10, 4                  # XMACC_V, constants of the patches
M_CALL, M_ENTRY, M_GROUP, M_PACKED = 270, 5, 9, 6       # XMATMUL
RUNS = (1, 2, 3)
med = statistics.median


def full(path):                                         # TIME table of price_bench or price_extra with every column
    t = open(path).read(); a = t.index("TIME OF ONE REPETITION"); b = t.index("\n\n", a); rows = {}
    for ln in t[a:b].split("\n")[2:]:
        f = [x.strip() for x in ln.split(" | ")]
        rows[(f[0], f[1], int(f[2]))] = dict(calls=int(f[3]), groups=int(f[4]), entries=int(f[5]), strided=int(f[6]), igas=int(f[7]), ana=float(f[9]), ns=float(f[12]))
    return rows


def tab(path, head):                                    # a table of gram_views or rowmacc_scaling, as in timed_summary.py
    L = open(path).read().split("\n"); i = next(n for n, x in enumerate(L) if x.startswith(head)); hdr = [h.strip() for h in L[i + 1].split(" | ")]; rows = []
    for x in L[i + 2:]:
        f = [y.strip() for y in x.split(" | ")]
        if len(f) < len(hdr): break
        rows.append(dict(zip(hdr, f)))
    return rows


def have(pattern): return all(os.path.exists(pattern % r) for r in RUNS)
def rate(T): return min(T[k] / 20 for k in T if k[0] == "REF_STEP" and "end of run" not in k[1])
def is_std(k): return k[0].startswith("REF_")


def main():
    out = []; w = out.append
    w("ADDITIONAL TIMED CASES: partial groups, standard instructions on an unpatched library, a native scalar build, a pinned session")
    w("Source: outputs/extra_runs (run_extra.sh), outputs/pinned_runs (run_views.sh pinned to one core), outputs/scaling_runs (session of the paper)")
    builds = [("x86", "avx2", "x86-64 AVX2"), ("x86", "scalar", "x86-64 scalar fallback"), ("x86", "native", "x86-64 native scalar"),
              ("arm64", "neon", "AArch64 NEON"), ("arm64", "scalar", "AArch64 scalar fallback")]
    # ---- 1. partial groups ----
    w(""); w("1. PARTIAL GROUPS: time of a case divided by the time that its gas covers at the reference rate of the same run (at most 1 means covered)")
    w("   gas of a case: XMACC_V %d + %d per group + %d per strided element; XMATMUL %d + entries x (%d + %d per group) + %d per packed element; a group is ceil(n / 8)" % (V_CALL, V_GROUP, V_STRIDED, M_CALL, M_ENTRY, M_GROUP, M_PACKED))
    NET = {("XMATMUL", "unit stride, 128 rows x 1 row", 786): "layer 1 of Path M", ("XMATMUL", "unit stride, 64 rows x 1 row", 130): "layer 2 of Path M", ("XMATMUL", "unit stride, 10 rows x 1 row", 66): "layer 3 of Path M"}
    for p, b, label in builds:
        f = EDIR + "/%s_run%%d_extra_%s.txt" % (p, b)
        if not have(f): continue
        R = [full(f % r) for r in RUNS]; C = R[0]; T = {k: med(x[k]["ns"] for x in R) for k in C}; r = rate(T)
        cases = [k for k in C if not is_std(k)]
        for k in cases:                                 # the gas printed by the program equals the constants above
            g = C[k]; e = V_CALL + V_GROUP * g["groups"] + V_STRIDED * g["strided"] if k[0] == "XMACC_V" else M_CALL + g["entries"] * M_ENTRY + M_GROUP * g["groups"] + M_PACKED * g["strided"]
            assert e == g["igas"], k
        cov = {k: T[k] / (C[k]["igas"] * r) for k in cases}; top = max(cov, key=cov.get); above = sorted((k for k in cases if cov[k] > 1), key=lambda k: -cov[k])
        w("%26s | r %.3f ns per gas | cases %d | largest %.3f (%s, %s, n=%d) | median %.3f | cases above 1: %d" % (label, r, len(cases), cov[top], top[0], top[1], top[2], med(cov.values()), len(above)))
        for k in above: w("%26s     above 1: %.3f  %s, %s, n=%d" % ("", cov[k], k[0], k[1], k[2]))
        w("%26s     network of Path M: " % "" + ", ".join("%s %.3f" % (NET[k], cov[k]) for k in NET if k in cov))
        for i in ("XMACC_V", "XMATMUL"):
            x = [cov[k] for k in cases if k[0] == i]; w("%26s     %s: %d cases, %.3f to %.3f" % ("", i, len(x), min(x), max(x)))
    # ---- 2. standard instructions on the unpatched library ----
    for p, label in (("x86", "x86-64, option line of the vector build"), ("arm64", "AArch64, option line of the vector build")):
        fu, fp = EDIR + "/%s_run%%d_std_unpatched.txt" % p, EDIR + "/%s_run%%d_std_patched.txt" % p
        if not (have(fu) and have(fp)): continue
        U = [full(fu % r) for r in RUNS]; Pt = [full(fp % r) for r in RUNS]
        w(""); w("2. STANDARD INSTRUCTIONS, %s: patched library divided by unpatched library (medians of three runs; above 1 means the patched library is slower)" % label)
        w("   case | ns per repetition, unpatched | patched | ratio | analysis and call setup in ms, unpatched | patched | ratio")
        ex, an = [], []
        for k in U[0]:
            u, q = med(x[k]["ns"] for x in U), med(x[k]["ns"] for x in Pt); au, aq = med(x[k]["ana"] for x in U), med(x[k]["ana"] for x in Pt)
            ex.append(q / u); an.append(aq / au)
            w("   %s, %s, n=%d | %.3f | %.3f | %.3f | %.5f | %.5f | %.3f" % (k[0], k[1], k[2], u, q, q / u, au, aq, aq / au))
        w("   execution time ratio: median %.3f, %.3f to %.3f | analysis time ratio: median %.3f, %.3f to %.3f" % (med(ex), min(ex), max(ex), med(an), min(an), max(an)))
    # ---- 3. native scalar build ----
    fn = EDIR + "/x86_run%d_price_native.txt"
    if have(fn):
        w(""); w("3. NATIVE SCALAR BUILD, x86-64 (-march=native, auto-vectorizer off, hand-written vector paths off)")
        N = [ps.table(fn % r) for r in RUNS]; C = N[0]; T = {k: med(x[k]["ns"] for x in N) for k in C}; r = rate(T)
        S = ps.schedule(ps.BUILDS)                      # the schedule of the four builds (equal to the constants of the patches)
        s = S[0] if isinstance(S, tuple) else S
        def charge(k):
            v = s.get(k[0])
            if k[0] == "XGATHER": return 22 + k[2]
            if isinstance(v, tuple): return v[0] + v[1] * C[k]["entries"] + v[2] * C[k]["groups"] + v[3] * C[k]["strided"]
            if isinstance(v, int) and k[1].startswith("fixed price"): return v
            return None
        cov = {k: T[k] / (charge(k) * r) for k in C if charge(k)}; top = max(cov, key=cov.get); above = sorted((k for k in cov if cov[k] > 1), key=lambda k: -cov[k])
        w("   reference rate r %.3f ns per gas | priced cases %d | largest coverage %.3f (%s, %s, n=%d) | median %.3f | cases above 1: %d" % (r, len(cov), cov[top], top[0], top[1], top[2], med(cov.values()), len(above)))
        for k in above: w("       above 1: %.3f  %s, %s, n=%d" % (cov[k], k[0], k[1], k[2]))
        for title, mid, paths in (("GRAM MATRIX (gram_views)", "gram_", ["V", "K", "MV", "MK", "S"]), ("DENSE LAYER (rowmacc_scaling)", "", ["S", "B", "N", "N16", "M"])):
            f = lambda d, bb, rr: "%s/x86_run%d_%s%s.txt" % (d, rr, mid, bb)
            w("   TIME OF THE PATHS, %s: time of Path S divided by the time of the path, smallest to largest over the sizes" % title)
            R = {}
            for d, bb, label in ((EDIR, "native", "native scalar build"), (TDIR, "scalar", "scalar fallback build (paper)"), (TDIR, "avx2", "vector build (paper)")):
                R[bb] = [tab(f(d, bb, rr), "TIME, COMPUTE") for rr in RUNS]; tr = {q: [] for q in paths if q != "S"}
                for i in range(len(R[bb][0])):
                    m = {q: med(float(t[i][q]) for t in R[bb]) for q in paths}
                    for q in tr: tr[q].append(m["S"] / m[q])
                w("%34s | " % label + ", ".join("S/%s %.2f to %.2f" % (q, min(x), max(x)) for q, x in tr.items()))
            x = {q: [med(float(t[i][q]) for t in R["scalar"]) / med(float(t[i][q]) for t in R["native"]) for i in range(len(R["native"][0]))] for q in paths}
            w("%34s | " % "time, scalar fallback / native" + ", ".join("%s %.2f to %.2f" % (q, min(y), max(y)) for q, y in x.items()) + "   (two sessions)")
    # ---- 4. pinned session ----
    for p, v, label in (("x86", "avx2", "x86-64"), ("arm64", "neon", "AArch64")):
        if not have(PDIR + "/%s_run%%d_price_%s.txt" % (p, v)): continue
        w(""); w("4. PINNED SESSION, %s (run_views.sh with the container pinned to one core): three runs on the vector build and the scalar fallback build" % label)
        for b in (v, "scalar"):
            N = [ps.table(PDIR + "/%s_run%d_price_%s.txt" % (p, r, b)) for r in RUNS]; C = N[0]; T = {k: med(x[k]["ns"] for x in N) for k in C}; r = rate(T)
            S = ps.schedule(ps.BUILDS); s = S[0] if isinstance(S, tuple) else S
            def charge(k):
                vv = s.get(k[0])
                if k[0] == "XGATHER": return 22 + k[2]
                if isinstance(vv, tuple): return vv[0] + vv[1] * C[k]["entries"] + vv[2] * C[k]["groups"] + vv[3] * C[k]["strided"]
                if isinstance(vv, int) and k[1].startswith("fixed price"): return vv
                return None
            cov = {k: T[k] / (charge(k) * r) for k in C if charge(k)}; top = max(cov, key=cov.get)
            sp = [(max(x[k]["ns"] for x in N) - min(x[k]["ns"] for x in N)) / T[k] for k in cov]
            w("   %-7s | r %.3f ns per gas | priced cases %d | largest coverage %.3f (%s, %s, n=%d) | median %.3f | cases above 1: %d | spread of a case over the three runs: median %.1f%%, largest %.1f%%" % (b, r, len(cov), cov[top], top[0], top[1], top[2], med(cov.values()), sum(1 for c in cov.values() if c > 1), 100 * med(sp), 100 * max(sp)))
        for title, mid, paths in (("GRAM MATRIX", "gram_", ["V", "K", "MV", "MK", "S"]), ("DENSE LAYER", "", ["S", "B", "N", "N16", "M"])):
            for b in (v, "scalar"):
                line = []
                for d, tag in ((PDIR, "pinned"), (TDIR, "paper")):
                    R = [tab("%s/%s_run%d_%s%s.txt" % (d, p, rr, mid, b), "TIME, COMPUTE") for rr in RUNS]; tr = {q: [] for q in paths if q != "S"}; sp = []
                    for i in range(len(R[0])):
                        m = {q: med(float(t[i][q]) for t in R) for q in paths}
                        for q in tr: tr[q].append(m["S"] / m[q])
                        sp.append(max((max(float(t[i][q]) for t in R) - min(float(t[i][q]) for t in R)) / m[q] for q in paths))
                    line.append("%s: " % tag + ", ".join("S/%s %.2f to %.2f" % (q, min(x), max(x)) for q, x in tr.items()) + " (spread of a size: median %.1f%%, largest %.1f%%)" % (100 * med(sp), 100 * max(sp)))
                w("   %s, %-7s | " % (title, b) + " | ".join(line))
    # ---- 5. bound on the memory of one call ----
    cap = (1 << 24) - 21000; a = 0
    while 3 * (a + 1) + (a + 1) * (a + 1) // 512 <= cap: a += 1
    w(""); w("5. MEMORY BOUND: a call that spends the whole per-transaction cap of 2^24 gas, less the intrinsic 21000, on memory expansion (3a + a^2/512) reaches %d words = %d bytes (%.2f MiB); the hostile view of price_bench has 1835008 bytes" % (a, 32 * a, 32 * a / 2**20))
    w(""); w("*** EXTRA ANALYSIS COMPLETE ***")
    t = "\n".join(out) + "\n"; open("outputs/price_extra.txt", "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
