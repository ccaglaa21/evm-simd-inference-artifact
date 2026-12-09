#!/usr/bin/env python3
# price_precompile.py -- A precompiled matrix product priced by the rule of the paper, next to XMATMUL.
#   Input:  outputs/pre_runs/<machine>_run<1,2,3>_pre_<build>.txt        (pre_bench, run_pre.sh)
#           outputs/pre_runs/<machine>_run<1,2,3>_prenet_<M|P>_<build>.txt (network contracts, timed)
#   Output: outputs/price_precompile.txt
# RULE (training/price_calibration.py). On a build, the reference rate r is the time per gas of the reference step,
# the smallest of its three program lengths. A case that takes time t must cost at least t / r gas. The constants
#     gas = CALL + ENTRY * entries + GROUP * entries * groups of eight elements
# are whole numbers for which the gas of every measured case covers its time on every build, and among those the
# ones with the smallest mean ratio of charged gas to covering gas. The builds that the constants must cover are
# the vector build and the scalar fallback build of every machine that was measured, as in the paper.
# The derivation is made twice from the same session and the same shapes: for XMATMUL and for the precompile
# (XPRE). The time of a precompile case includes the pushes of the call operands, the STATICCALL of the
# interpreter into the host and the copy of the result; the 100 gas of the call are not credited to it.
# NETWORK. The marginal gas per image of the contracts of Path M and Path P is recomputed with the constants of
# this session, and their marginal times are compared on every build.
# Every number is read from the output files; nothing is typed in.
# Usage (from the repository root): python3 training/price_precompile.py
import math, os, re, statistics, sys

D = "outputs/pre_runs"
BUILDS = [("x86", "avx2", "x86-64 AVX2"), ("x86", "scalar", "x86-64 scalar fallback"), ("x86", "autovec", "x86-64 auto-vectorized"),
          ("arm64", "neon", "AArch64 NEON"), ("arm64", "scalar", "AArch64 scalar fallback"), ("arm64", "autovec", "AArch64 auto-vectorized")]
RUNS = (1, 2, 3)
PAPER = (270, 5, 9)                                     # XMATMUL in the patches: call, entry, group
LAYERS = [(128, 786), (64, 130), (10, 66)]              # entries and columns of the three products of the network (two bias columns)


def table(path):
    t = open(path).read(); a = t.index("TIME OF ONE REPETITION"); b = t.index("\n\n", a); rows = {}
    for ln in t[a:b].split("\n")[2:]:
        f = [x.strip() for x in ln.split(" | ")]
        rows[(f[0], f[1], int(f[2]))] = dict(groups=int(f[4]), entries=int(f[5]), ns=float(f[12]))
    return rows


def fit(C, T, r, instr):                                # the search of price_calibration.py
    unit = [k for k in C if k[0] == instr]; best = None
    need = lambda k: max(T[pb][k] / r[pb] for pb in T)
    for G in range(1, 65):
        for E in range(0, 65):
            call = max(0, math.ceil(max(need(k) - G * C[k]["groups"] - E * C[k]["entries"] for k in unit)))
            obj = statistics.mean((call + G * C[k]["groups"] + E * C[k]["entries"]) / need(k) for k in unit)
            if best is None or obj < best[0] - 1e-12: best = (obj, call, E, G)
    return best[1], best[2], best[3], best[0]


def charge(c, entries, cols): return c[0] + entries * (c[1] + c[2] * ((cols + 7) // 8))


def netline(path):
    t = open(path).read()
    f = [x.strip() for x in next(l for l in t.split("\n") if l.startswith("NETTIME")).split("|")]
    return dict(ok="ALL CHECKS PASSED" in t, marg=float(f[9]), gas=int(f[11]))


def main():
    out = []; w = out.append
    have = [b for b in BUILDS if all(os.path.exists(f"{D}/{b[0]}_run{r}_pre_{b[1]}.txt") for r in RUNS)]
    if not have: sys.exit("no files of run_pre.sh in %s; nothing is written" % D)
    C = None; T = {}; same = True
    for p, b, _ in have:
        runs = [table(f"{D}/{p}_run{r}_pre_{b}.txt") for r in RUNS]
        if C is None: C = runs[0]
        same = same and all(list(x.keys()) == list(C.keys()) for x in runs)
        T[(p, b)] = {k: statistics.median(x[k]["ns"] for x in runs) for k in C}
    r = {pb: min(t[k] / 20 for k in C if k[0] == "REF_STEP" and "end of run" not in k[1]) for pb, t in T.items()}
    price = {pb: t for pb, t in T.items() if pb[1] != "autovec"}                       # the builds that the constants cover
    rp = {pb: r[pb] for pb in price}
    w("A PRECOMPILED MATRIX PRODUCT PRICED BY THE RULE OF THE PAPER, NEXT TO XMATMUL")
    w("Source: %s/<machine>_run<1,2,3>_pre_<build>.txt (pre_bench), medians of three runs" % D)
    w("Builds measured: " + ", ".join(l for _, _, l in have))
    w("Builds that the constants cover: " + ", ".join(l for p, b, l in have if b != "autovec"))
    w("Cases: %d, the same list in all files: %s" % (len(C), "yes" if same else "NO"))
    w("")
    w("REFERENCE RATE r (ns per gas of the reference step)")
    for p, b, l in have: w("%28s | %.3f" % (l, r[(p, b)]))
    w("")
    w("TIME OF THE PRECOMPILE DIVIDED BY THE TIME OF XMATMUL ON THE SAME SHAPE (below 1: the precompile is faster)")
    pairs = [(k, ("XPRE", k[1], k[2])) for k in C if k[0] == "XMATMUL"]
    small = [(a, b) for a, b in pairs if C[a]["entries"] * C[a]["groups"] // max(C[a]["entries"], 1) * C[a]["entries"] <= 64 and C[a]["groups"] <= 64]
    for p, b, l in have:
        q = [T[(p, b)][x] / T[(p, b)][m] for m, x in pairs]
        fixed = [(m, x) for m, x in pairs if C[m]["groups"] <= 8]
        w("%28s | all %d shapes: median %.3f, %.3f to %.3f | shapes of at most eight groups (%d): %s" % (l, len(q), statistics.median(q), min(q), max(q), len(fixed),
          ", ".join("%.2f" % (T[(p, b)][x] / T[(p, b)][m]) for m, x in fixed)))
    w("Smallest case (one entry, one group), ns per repetition, XMATMUL and precompile: " + "; ".join("%s %.1f and %.1f" % (l, T[(p, b)][pairs[0][0]], T[(p, b)][pairs[0][1]]) for p, b, l in have))
    w("")
    cm = fit(C, price, rp, "XMATMUL"); cp = fit(C, price, rp, "XPRE")
    w("CONSTANTS FROM THIS SESSION (call, per entry, per entry and group of eight; mean ratio of charged gas to covering gas)")
    w("XMATMUL      | %3d | %d | %d | %.3f   (constants of the patches: %d, %d, %d)" % (cm[0], cm[1], cm[2], cm[3], *PAPER))
    w("precompile   | %3d | %d | %d | %.3f   (a call adds 100 gas for the warm address and the pushes of its operands)" % (cp[0], cp[1], cp[2], cp[3]))
    hdr = re.search(r"PRE_CALL = (\d+), PRE_ENTRY = (\d+), PRE_GROUP = (\d+)", open("experiments/xpre_host.hpp").read())
    hc = tuple(int(x) for x in hdr.groups())
    w("constants of experiments/xpre_host.hpp: %d, %d, %d | equal to the derived constants of the precompile: %s" % (*hc, "yes" if hc == cp[:3] else "no (the contract of Path P charges the header constants; the gas below is recomputed with the derived ones)"))
    w("")
    w("GAS OF THE THREE PRODUCTS OF THE NETWORK (128 x 786, 64 x 130 and 10 x 66 elements)")
    gm_paper = sum(charge(PAPER, e, c) for e, c in LAYERS); gm = sum(charge(cm, e, c) for e, c in LAYERS); gp = sum(charge(cp, e, c) for e, c in LAYERS)
    w("XMATMUL, constants of the patches %d | XMATMUL, constants of this session %d | precompile, constants of this session %d plus 3 x 100 for the calls = %d" % (gm_paper, gm, gp, gp + 300))
    net = [b for b in have if all(os.path.exists(f"{D}/{b[0]}_run{r}_prenet_{q}_{b[1]}.txt") for r in RUNS for q in "MP")]
    if net:
        N = {(p, b): {q: [netline(f"{D}/{p}_run{r}_prenet_{q}_{b}.txt") for r in RUNS] for q in "MP"} for p, b, _ in net}
        okn = all(x["ok"] for v in N.values() for q in "MP" for x in v[q])
        gM = N[(net[0][0], net[0][1])]["M"][0]["gas"]; gP = N[(net[0][0], net[0][1])]["P"][0]["gas"]
        restM = gM - gm_paper; restP = gP - sum(charge(hc, e, c) for e, c in LAYERS) - 300
        w("")
        w("NETWORK CONTRACTS, MARGINAL COST PER IMAGE (every run passed its checks: %s)" % ("yes" if okn else "NO"))
        w("Path M as measured (constants of the patches): %d gas, of which %d standard instructions" % (gM, restM))
        w("Path M with the XMATMUL constants of this session: %d gas" % (restM + gm))
        w("Path P with the precompile constants of this session: %d gas (standard instructions %d, calls 300, precompile %d)" % (restP + 300 + gp, restP, gp))
        w("gas of Path P divided by gas of Path M, both with the constants of this session: %.4f" % ((restP + 300 + gp) / (restM + gm)))
        w("%28s | %12s | %12s | %s" % ("marginal time per image", "Path M, ms", "Path P, ms", "P / M"))
        for p, b, l in net:
            m = statistics.median(x["marg"] for x in N[(p, b)]["M"]); q = statistics.median(x["marg"] for x in N[(p, b)]["P"])
            w("%28s | %12.6f | %12.6f | %.3f" % (l, m, q, q / m))
    w("")
    w("LIMIT. The test host has no state, no journal and no snapshot, so the time of a call is a lower bound for a client and the comparison favours the precompile.")
    w("")
    w("*** PRECOMPILE ANALYSIS COMPLETE ***")
    t = "\n".join(out) + "\n"; open("outputs/price_precompile.txt", "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
