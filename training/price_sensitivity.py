#!/usr/bin/env python3
# price_sensitivity.py -- How the gas results depend on the builds that the prices must cover.
# The gas schedule of the paper is the smallest one that covers the measured times of all four builds. This
# script repeats the derivation of training/price_calibration.py for a subset of the builds (the two vector
# builds, AVX2 and NEON) and recomputes the compute gas of the dense-layer and Gram-matrix paths under that
# schedule. Nothing is measured again.
#   Input:  outputs/price_calibration_runs/*_price_*.txt (first session, three runs on each build)
#           outputs/timed_summary.txt (compute gas of every path, as measured)
#   Output: outputs/price_sensitivity.txt
# CHECK. The compute gas of a path is a closed form in the instruction charges, because the programs are
# straight-line code. With the schedule of all four builds, the closed forms must give the measured compute
# gas of every row of both tables, and the derivation must give the constants of the patches. The script
# stops if either check fails.
# Usage (from the repository root): python3 training/price_sensitivity.py
import math, os, statistics, sys

BUILDS = [("x86", "avx2", "x86-64, AVX2 build"), ("x86", "scalar", "x86-64, scalar fallback build"),
          ("arm64", "neon", "AArch64, NEON build"), ("arm64", "scalar", "AArch64, scalar fallback build")]
RUNS = (1, 2, 3)
DIR = "outputs/price_calibration_runs"
PATCHES = {"XMACC": 23, "XMACC_S": 74, "XRELU": 14, "XSUM32": 14, "XPACK": 15, "XGT_IMM": 19, "XADD_IMM": 17, "XSUB_IMM": 17,
           "XMUL_IMM": 21, "XTRANSPOSE": 22, "XBCAST": 18, "XMACC_N": (24, 0, 12, 0), "XMACC_N16": (32, 0, 12, 0),
           "XMACC_V": (50, 0, 10, 4), "XMATMUL": (270, 5, 9, 6)}


def table(path):
    t = open(path).read(); a = t.index("TIME OF ONE REPETITION"); b = t.index("\n\n", a); rows = {}
    for ln in t[a:b].split("\n")[2:]:
        f = [x.strip() for x in ln.split(" | ")]
        rows[(f[0], f[1], int(f[2]))] = dict(groups=int(f[4]), entries=int(f[5]), strided=int(f[6]), ns=float(f[12]))
    return rows


def schedule(builds):                                   # the derivation of price_calibration.py for the given builds
    T = {}; C = None
    for p, b, _ in builds:
        runs = [table(f"{DIR}/{p}_run{r}_price_{b}.txt") for r in RUNS]
        if C is None: C = runs[0]
        T[(p, b)] = {k: statistics.median(run[k]["ns"] for run in runs) for k in C}
    r = {pb: min(t[k] / 20 for k in C if k[0] == "REF_STEP" and "end of run" not in k[1]) for pb, t in T.items()}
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


def rows_of(text, title, ncol):
    a = text.index(title); b = text.index("Range of the gas ratio", a); out = []
    for ln in text[a:b].split("\n")[3:]:
        f = [x.strip() for x in ln.split("|")]
        if len(f) >= ncol: out.append(f)
    return out


def dense(s, I):                                        # compute gas of Paths B, N, N16, M: 128 neurons, I inputs
    g, h = I // 8, I // 16; cN, _, gN, _ = s["XMACC_N"]; c16, _, g16, _ = s["XMACC_N16"]; cM, eM, gM, _ = s["XMATMUL"]
    B = 128 * (3 + g * (12 + s["XMACC"]) + s["XSUM32"] + 6)
    N = 128 * (3 + 9 + cN + gN * g + s["XSUM32"] + 6)
    N16 = 128 * (3 + 9 + c16 + 2 * g16 * h + s["XSUM32"] + 6)
    M = 9 + cM + 128 * (eM + gM * g)
    return B, N, N16, M


def gram(s, R, C, copyK=None, copyMK=None):             # compute gas of Paths V, MV and, with the copy, K and MK
    g = (R + 7) // 8; e = C * C; cV, _, gV, sV = s["XMACC_V"]; cM, eM, gM, pM = s["XMATMUL"]
    V = 3 + s["XTRANSPOSE"] + 2 + e * (15 + cV + gV * g + sV * 2 * R + s["XSUM32"] + 6)
    MV = 3 + s["XTRANSPOSE"] + 2 + 9 + cM + e * (eM + gM * g) + pM * R * C
    K = e * (15 + cV + gV * g + s["XSUM32"] + 6)        # without the copy of the transpose
    MK = 9 + cM + e * (eM + gM * g)                     # without the copy of the transpose
    return V, MV, K, MK


def main():
    out = []; w = out.append
    full = schedule(BUILDS); vec = schedule([b for b in BUILDS if b[1] != "scalar"])
    ok = all(full[k] == v for k, v in PATCHES.items())
    text = open("outputs/timed_summary.txt").read()
    D = [(int(f[0]), [int(x) for x in f[1:6]]) for f in rows_of(text, "DENSE LAYER (rowmacc_scaling)", 10)]
    Gm = [(f[0], int(f[1]), int(f[2]), [int(x) for x in f[3:8]]) for f in rows_of(text, "GRAM MATRIX (gram_views)", 12)]
    for I, (gS, gB, gN, gN16, gM) in D: ok = ok and dense(full, I) == (gB, gN, gN16, gM)
    copies = []
    for _, R, C, (gV, gK, gMV, gMK, gS) in Gm:
        V, MV, K, MK = gram(full, R, C); ok = ok and (V, MV) == (gV, gMV) and gK - K == gMK - MK and gK - K > 0
        copies.append(gK - K)                           # gas of the copy of the transpose (standard instructions)
    w("PRICE SENSITIVITY: the schedule that covers all four builds against the one that covers the two vector builds only")
    w("Source: %s (first session), outputs/timed_summary.txt (measured compute gas)" % DIR)
    w("CHECK, schedule of all four builds equals the constants of the patches, and the closed forms equal the measured compute gas in %d dense-layer rows and %d Gram rows: %s" % (len(D), len(Gm), "PASSED" if ok else "FAILED"))
    if not ok: print("\n".join(out)); sys.exit("*** CHECK FAILED: nothing is written ***")
    w("")
    w("SCHEDULE (fixed work: gas; size-dependent: call, entry, group of eight, strided or packed element)")
    w("%-10s | %-22s | %-22s" % ("", "all four builds", "vector builds only"))
    for k in PATCHES:
        f = lambda v: ("%d" % v) if isinstance(v, int) else "call %d, entry %d, group %d, strided %d" % v
        w("%-10s | %-22s | %-22s" % (k, f(full[k]), f(vec[k])))
    w("")
    w("DENSE LAYER, 128 neurons: gas ratio of Path S to each path (Path S uses standard instructions and does not change)")
    w("%6s | %28s | %28s" % ("I", "all four: S/B  S/N  S/N16  S/M", "vector only: S/B  S/N  S/N16  S/M"))
    rf, rv = [], []
    for I, (gS, gB, gN, gN16, gM) in D:
        a = [gS / x for x in dense(full, I)]; b = [gS / x for x in dense(vec, I)]; rf.append(a); rv.append(b)
        w("%6d | %28s | %28s" % (I, "  ".join("%.2f" % x for x in a), "  ".join("%.2f" % x for x in b)))
    names = ("S/B", "S/N", "S/N16", "S/M")
    w("Range over the %d rows, all four builds:    " % len(D) + ", ".join("%s %.2f to %.2f" % (n, min(x[i] for x in rf), max(x[i] for x in rf)) for i, n in enumerate(names)))
    w("Range over the %d rows, vector builds only: " % len(D) + ", ".join("%s %.2f to %.2f" % (n, min(x[i] for x in rv), max(x[i] for x in rv)) for i, n in enumerate(names)))
    w("Rows in which Path B costs less gas than Path S, vector builds only: %d of %d" % (sum(1 for x in rv if x[0] > 1), len(D)))
    w("")
    w("GRAM MATRIX: gas ratio of Path S to each path")
    w("%14s | %4s | %4s | %30s | %30s" % ("data", "R", "C", "all four: S/V  S/K  S/MV  S/MK", "vector only: S/V  S/K  S/MV  S/MK"))
    rf, rv = [], []
    for (d, R, C, (gV, gK, gMV, gMK, gS)), cp in zip(Gm, copies):
        def ratios(s):
            V, MV, K, MK = gram(s, R, C); return [gS / V, gS / (K + cp), gS / MV, gS / (MK + cp)]
        a = ratios(full); b = ratios(vec); rf.append(a); rv.append(b)
        w("%14s | %4d | %4d | %30s | %30s" % (d, R, C, "  ".join("%.2f" % x for x in a), "  ".join("%.2f" % x for x in b)))
    names = ("S/V", "S/K", "S/MV", "S/MK")
    w("Range over the %d rows, all four builds:    " % len(Gm) + ", ".join("%s %.2f to %.2f" % (n, min(x[i] for x in rf), max(x[i] for x in rf)) for i, n in enumerate(names)))
    w("Range over the %d rows, vector builds only: " % len(Gm) + ", ".join("%s %.2f to %.2f" % (n, min(x[i] for x in rv), max(x[i] for x in rv)) for i, n in enumerate(names)))
    w("")
    w("*** SENSITIVITY COMPLETE ***")
    t = "\n".join(out) + "\n"; open("outputs/price_sensitivity.txt", "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
