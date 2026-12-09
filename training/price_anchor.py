#!/usr/bin/env python3
# price_anchor.py -- How the gas results depend on the reference from which the prices are derived.
# The gas schedule of the paper converts measured time into gas with the rate of one reference step (PUSH,
# MLOAD, PUSH, MLOAD, MUL, ADD at 20 gas). This script repeats the derivation of training/price_calibration.py
# with other references and with a safety margin, and recomputes the compute gas of the dense-layer and
# Gram-matrix paths under each schedule. Nothing is measured again.
#   Input:  outputs/price_calibration_runs/*_price_*.txt (first session, three runs on each build)
#           outputs/timed_summary.txt (compute gas and compute time of every path, as measured)
#   Output: outputs/price_anchor.txt
# References. (1) the reference step of the paper. (2) Path S of the dense layer and (3) Path S of the Gram
# matrix, with the rate of a build taken as the median, over the measured sizes, of the compute time of
# Path S divided by its compute gas. (4) MULMOD and (5) KECCAK256 of one word, each with the instructions
# that place its operands, at their current prices. (6) and (7) the reference step with a margin of 10 and of 20 per cent on
# the covering gas of every measured case.
# CHECK. Reference (1) without a margin must give the constants of the patches, and the closed forms of
# price_sensitivity.py must give the measured compute gas of every row. The script stops if a check fails.
# Usage (from the repository root): python3 training/price_anchor.py
import math, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_sensitivity as ps

SECTION = {"dense": "DENSE LAYER (rowmacc_scaling)", "gram": "GRAM MATRIX (gram_views)"}


def times_of_S(text, which):                            # {build label: [ms of Path S in every row]}
    a = text.index(SECTION[which]); b = text.find("====================", a + 60); block = text[a:b if b > 0 else len(text)]
    out = {}
    for part in block.split("Time of the computation, ")[1:]:
        lines = part.split("\n"); head = [x.strip() for x in lines[1].split("|")]; col = head.index("ms S"); vals = []
        for ln in lines[2:]:
            f = [x.strip() for x in ln.split("|")]
            if len(f) != len(head): break
            vals.append(float(f[col]))
        out[lines[0].strip()] = vals
    return out


def schedule(rate, margin=0.0):                         # the derivation of price_calibration.py with a given rate
    T = {}; C = None
    for p, b, _ in ps.BUILDS:
        runs = [ps.table(f"{ps.DIR}/{p}_run{r}_price_{b}.txt") for r in ps.RUNS]
        if C is None: C = runs[0]
        T[(p, b)] = {k: statistics.median(run[k]["ns"] for run in runs) for k in C}
    r = {pb: rate(pb, T[pb], C) for pb in T}
    need = lambda k: (1.0 + margin) * max(T[pb][k] / r[pb] for pb in T)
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
    return s, r


def main():
    out = []; w = out.append
    text = open("outputs/timed_summary.txt").read()
    D = [(int(f[0]), [int(x) for x in f[1:6]]) for f in ps.rows_of(text, SECTION["dense"], 10)]
    Gm = [(f[0], int(f[1]), int(f[2]), [int(x) for x in f[3:8]]) for f in ps.rows_of(text, SECTION["gram"], 12)]
    label = {(p, b): l.replace(" build", "").replace(" fallback", "").replace(",", "") for p, b, l in ps.BUILDS}
    tS = {"dense": times_of_S(text, "dense"), "gram": times_of_S(text, "gram")}
    gS = {"dense": [g[0] for _, g in D], "gram": [g[4] for _, _, _, g in Gm]}
    ok = all(len(tS[k][label[pb]]) == len(gS[k]) for k in tS for pb in label)

    ref_step = lambda pb, t, C: min(t[k] / 20 for k in C if k[0] == "REF_STEP" and "end of run" not in k[1])
    def path_S(which): return lambda pb, t, C: statistics.median(ms * 1e6 / g for ms, g in zip(tS[which][label[pb]], gS[which]))
    gas_of = {"MULMOD": 19, "KECCAK256": 44}           # gas of the timed sequence, operands included
    def ref_op(word): return lambda pb, t, C: [t[k] / gas_of[word] for k in C if k[0] == "REF_OP" and word in k[1]][0]
    cases = [("reference step (paper)", ref_step, 0.0), ("Path S, dense layer", path_S("dense"), 0.0),
             ("Path S, Gram matrix", path_S("gram"), 0.0), ("MULMOD", ref_op("MULMOD"), 0.0),
             ("KECCAK256 of one word", ref_op("KECCAK256"), 0.0), ("reference step, margin 10%", ref_step, 0.10),
             ("reference step, margin 20%", ref_step, 0.20)]
    res = [(name,) + schedule(rate, m) for name, rate, m in cases]
    base = res[0][1]
    ok = ok and all(base[k] == v for k, v in ps.PATCHES.items())
    for I, (g_S, gB, gN, gN16, gM) in D: ok = ok and ps.dense(base, I) == (gB, gN, gN16, gM)
    copies = []
    for _, R, C, (gV, gK, gMV, gMK, g_S) in Gm:
        V, MV, K, MK = ps.gram(base, R, C); ok = ok and (V, MV) == (gV, gMV) and gK - K == gMK - MK; copies.append(gK - K)
    w("PRICE ANCHOR: the gas schedule and the gas ratios under other references and under a safety margin")
    w("Source: %s (first session), outputs/timed_summary.txt (measured compute gas and time)" % ps.DIR)
    w("CHECK, the reference step without margin gives the constants of the patches and the closed forms give the measured compute gas in %d dense-layer rows and %d Gram rows: %s" % (len(D), len(Gm), "PASSED" if ok else "FAILED"))
    if not ok: print("\n".join(out)); sys.exit("*** CHECK FAILED: nothing is written ***")
    w("")
    w("RATE OF THE REFERENCE (ns per gas)")
    w("%-28s | %s" % ("reference", " | ".join("%-15s" % label[pb] for pb in label)))
    for name, s, r in res: w("%-28s | %s" % (name, " | ".join("%15.3f" % r[pb] for pb in label)))
    w("")
    w("SCHEDULE (XMACC_N and XMATMUL: call, entry, group of eight, strided or packed element)")
    w("%-28s | %5s | %5s | %6s | %-16s | %-18s" % ("reference", "XMACC", "XRELU", "XSUM32", "XMACC_N", "XMATMUL"))
    for name, s, r in res:
        w("%-28s | %5d | %5d | %6d | %-16s | %-18s" % (name, s["XMACC"], s["XRELU"], s["XSUM32"], "%d, %d, %d, %d" % s["XMACC_N"], "%d, %d, %d, %d" % s["XMATMUL"]))
    w("")
    w("RANGE OF THE GAS RATIO OF PATH S TO EACH PATH (Path S uses standard instructions and does not change)")
    w("%-28s | %-13s | %-13s | %-13s | %-13s | %-13s | %-13s" % ("reference", "dense S/B", "dense S/N", "dense S/M", "Gram S/V", "Gram S/K", "Gram S/MV"))
    for name, s, r in res:
        d = [[g[0] / x for x in ps.dense(s, I)] for I, g in D]
        g = []
        for (_, R, C, gg), cp in zip(Gm, copies):
            V, MV, K, MK = ps.gram(s, R, C); g.append([gg[4] / V, gg[4] / (K + cp), gg[4] / MV])
        rng = lambda rows, i: "%.2f to %.2f" % (min(x[i] for x in rows), max(x[i] for x in rows))
        w("%-28s | %-13s | %-13s | %-13s | %-13s | %-13s | %-13s" % (name, rng(d, 0), rng(d, 1), rng(d, 3), rng(g, 0), rng(g, 1), rng(g, 2)))
    w("")
    w("*** ANCHOR ANALYSIS COMPLETE ***")
    t = "\n".join(out) + "\n"; open("outputs/price_anchor.txt", "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
