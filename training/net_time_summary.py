#!/usr/bin/env python3
# net_time_summary.py -- Execution time of the four network contracts (Paths S, N, N16 and M, weights as contract
# code) on the builds of run_nettime.sh, next to their gas.
#   Input:  outputs/net_runs/<machine>_run<1,2,3>_net_<path>_<build>.txt (run_nettime.sh; x86, arm64 or both)
#   Output: outputs/net_time_summary.txt
# A time is the median of the three runs of a build. The marginal time per image is (time of one call with 16
# images - time of one call with 1 image) / 15, formed inside every run. Ratios are formed from medians measured
# on the same build. Every number is read from the output files; nothing is typed in.
# Usage (from the repository root): python3 training/net_time_summary.py
import os, re, statistics, sys

D = "outputs/net_runs"
BUILDS = [("x86", "avx2", "x86-64 AVX2"), ("x86", "scalar", "x86-64 scalar fallback"), ("x86", "autovec", "x86-64 auto-vectorized"),
          ("arm64", "neon", "AArch64 NEON"), ("arm64", "scalar", "AArch64 scalar fallback"), ("arm64", "autovec", "AArch64 auto-vectorized")]
PATHS = ["S", "N", "N16", "M"]


def line(path):
    t = open(path).read(); ok = "ALL CHECKS PASSED" in t
    f = [x.strip() for x in next(l for l in t.split("\n") if l.startswith("NETTIME")).split("|")]
    return dict(ok=ok, t=[float(x) for x in f[3:8]], marg=float(f[9]), gas=int(f[11]))


def main():
    out = []; w = out.append; good = True
    builds = [b for b in BUILDS if all(os.path.exists(f"{D}/{b[0]}_run{r}_net_{q}_{b[1]}.txt") for r in (1, 2, 3) for q in PATHS)]
    if not builds: sys.exit("no files of run_nettime.sh in %s; nothing is written" % D)
    w("EXECUTION TIME OF THE NETWORK CONTRACTS (MNIST, weights as contract code), medians of three runs")
    w("Source: %s/<machine>_run<1,2,3>_net_<path>_<build>.txt (run_nettime.sh)" % D)
    gas = {}
    for p, b, label in builds:
        R = {q: [line(f"{D}/{p}_run{r}_net_{q}_{b}.txt") for r in (1, 2, 3)] for q in PATHS}
        good = good and all(x["ok"] for q in PATHS for x in R[q])
        for q in PATHS:
            g = {x["gas"] for x in R[q]}; good = good and len(g) == 1 and gas.setdefault(q, R[q][0]["gas"]) == R[q][0]["gas"]
        m = {q: statistics.median(x["marg"] for x in R[q]) for q in PATHS}
        t1 = {q: statistics.median(x["t"][0] for x in R[q]) for q in PATHS}; t16 = {q: statistics.median(x["t"][4] for x in R[q]) for q in PATHS}
        sp = {q: (max(x["marg"] for x in R[q]) - min(x["marg"] for x in R[q])) / m[q] for q in PATHS}
        w(""); w("=" * 12 + " " + label + " " + "=" * 12)
        w("%5s | %14s | %15s | %21s | %10s | %12s | %10s | %6s" % ("path", "ms, 1 image", "ms, 16 images", "marginal ms per image", "time S/path", "marginal gas", "gas S/path", "spread"))
        for q in PATHS:
            w("%5s | %14.5f | %15.5f | %21.6f | %10.2f | %12d | %10.2f | %5.1f%%" % (q, t1[q], t16[q], m[q], m["S"] / m[q], gas[q], gas["S"] / gas[q], 100 * sp[q]))
        w("ns per gas of the marginal cost: " + ", ".join("Path %s %.3f" % (q, 1e6 * m[q] / gas[q]) for q in PATHS))
        w("time ratio divided by gas ratio: " + ", ".join("S/%s %.2f" % (q, (m["S"] / m[q]) / (gas["S"] / gas[q])) for q in PATHS[1:]))
    w("")
    w("*** NET TIME SUMMARY COMPLETE: every run passed its checks and the marginal gas is the same in all runs ***" if good else "*** INSPECT: a run did not pass its checks or the gas differs ***")
    t = "\n".join(out) + "\n"
    if good: open("outputs/net_time_summary.txt", "w").write(t)
    print(t, end="")


if __name__ == "__main__":
    main()
