#!/usr/bin/env python3
# symmetric_bound.py -- What the Gram-matrix gain would be against a baseline that uses the symmetry of G.
# G = A^T A is symmetric, so a scalar baseline can compute the upper triangle only, which is C(C+1)/2 of the
# C*C entries, a share of (C+1)/(2C). XMATMUL computes all pairs of rows and cannot use this. No such baseline
# was written or measured. This script only scales the measured compute gas of Path S by that share and
# recomputes the ratio to the two matrix-level paths, for the 23 measured shapes. Nothing is measured again.
#   Input:  outputs/timed_summary.txt (compute gas of every Gram-matrix path, as measured)
#   Output: outputs/symmetric_bound.txt
# CHECK. The ratios S/MV and S/MK recomputed from the gas columns must give the range that the summary file
# states in its own "Range of the gas ratio" line. The script stops if they do not.
# Usage (from the repository root): python3 training/symmetric_bound.py
import re, sys

SRC = "outputs/timed_summary.txt"
OUT = "outputs/symmetric_bound.txt"


def gram_rows(text):
    a = text.index("GRAM MATRIX"); b = text.index("Range of the gas ratio", a)
    rows = []
    for ln in text[a:b].split("\n"):
        f = [x.strip() for x in ln.split("|")]
        if len(f) == 12 and f[1].isdigit():
            rows.append(dict(data=f[0], R=int(f[1]), C=int(f[2]), MV=int(f[5]), MK=int(f[6]), S=int(f[7])))
    stated = text[b:text.index("\n", b)]
    return rows, stated


def main():
    text = open(SRC).read(); rows, stated = gram_rows(text); out = []; w = out.append
    w("GAIN OF THE MATRIX-LEVEL PATHS AGAINST A SCALAR BASELINE RESTRICTED TO THE UPPER TRIANGLE (scaled, not measured)")
    w("share = (C+1)/(2C), the part of the C*C entries that lies in the upper triangle including the diagonal")
    w("scaled ratio = measured compute gas of Path S * share / measured compute gas of the path")
    w("")
    mv = [r["S"] / r["MV"] for r in rows]; mk = [r["S"] / r["MK"] for r in rows]
    m = re.search(r"S/MV ([0-9.]+) to ([0-9.]+), S/MK ([0-9.]+) to ([0-9.]+)", stated)
    ok = (len(rows) == 23 and m is not None and
          ["%.2f" % min(mv), "%.2f" % max(mv), "%.2f" % min(mk), "%.2f" % max(mk)] == list(m.groups()))
    w("CHECK, 23 rows read and the recomputed ranges of S/MV and S/MK equal the stated ones (%s): %s"
      % (stated.strip(), "PASSED" if ok else "FAILED"))
    if not ok: print("\n".join(out)); sys.exit("*** CHECK FAILED: nothing is written ***")
    w("")
    w("%13s | %4s | %4s | %7s | %10s | %10s | %10s | %6s | %6s | %9s | %9s"
      % ("data", "R", "C", "share", "gas S", "gas MV", "gas MK", "S/MV", "S/MK", "scaled MV", "scaled MK"))
    smv = []; smk = []
    for r in rows:
        share = (r["C"] + 1) / (2 * r["C"]); a = r["S"] * share / r["MV"]; b = r["S"] * share / r["MK"]
        smv.append(a); smk.append(b)
        w("%13s | %4d | %4d | %7.4f | %10d | %10d | %10d | %6.2f | %6.2f | %9.2f | %9.2f"
          % (r["data"], r["R"], r["C"], share, r["S"], r["MV"], r["MK"], r["S"] / r["MV"], r["S"] / r["MK"], a, b))
    w("")
    w("Range over the 23 rows, measured:  S/MV %.2f to %.2f, S/MK %.2f to %.2f" % (min(mv), max(mv), min(mk), max(mk)))
    w("Range over the 23 rows, scaled:    S/MV %.2f to %.2f, S/MK %.2f to %.2f" % (min(smv), max(smv), min(smk), max(smk)))
    w("Rows in which a scaled ratio is below 1: MV %d, MK %d" % (sum(x < 1 for x in smv), sum(x < 1 for x in smk)))
    w("")
    w("The share is the smallest part of its work that a baseline restricted to the upper triangle can keep. The packed")
    w("multiplications of Path S cover eight columns at a time and keep a larger part, (g+1)/(2g) with g = C/8, and")
    w("the loads of the scalar factors are not reduced at all. The scaled ratios are therefore not above the ratios")
    w("that a symmetric form of Path S would give.")
    w("*** SYMMETRIC BOUND COMPLETE ***")
    t = "\n".join(out) + "\n"; open(OUT, "w").write(t); print(t, end="")


if __name__ == "__main__":
    main()
