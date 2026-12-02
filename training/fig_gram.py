#!/usr/bin/env python3
# fig_gram.py -- Two figures of the Gram matrix G = A^T A with R = 128 samples, each written to its own file.
# outputs/fig_gram_gas.pdf: computational gas per multiply-accumulate against the feature count C for the five
# paths. outputs/fig_gram_cap.pdf: the largest feature count whose whole transaction stays within the
# per-transaction cap of 2^24 gas, with the number of multiply-accumulates of that shape. Every number is read
# from the gas tables of outputs/scaling_runs/x86_run1_gram_avx2.txt (gram_views); the gas tables are the same
# on every build.
# Usage (from the repository root): python3 training/fig_gram.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = open("outputs/scaling_runs/x86_run1_gram_avx2.txt").read().split("\n")
def table(start):
    i = next(n for n, x in enumerate(L) if x.startswith(start)); hdr = [h.strip() for h in L[i + 1].split(" | ")]; rows = []
    for x in L[i + 2:]:
        f = [y.strip() for y in x.split(" | ")]
        if len(f) < len(hdr): break
        rows.append(dict(zip(hdr, f)))
    return rows
per = [r for r in table("COMPUTE GAS PER MULTIPLY-ACCUMULATE") if r["data"] == "random" and r["R"] == "128"]
i = next(n for n, x in enumerate(L) if x.startswith("LARGEST FEATURE COUNT WITHIN THE PER-TRANSACTION CAP"))
hdr = [h.strip() for h in L[i + 1].split(" | ")]; assert hdr[6] == "whole transaction: largest C" and hdr[8] == "mult-acc"
cap = {}                                            # path -> (largest C of the whole transaction, its multiply-accumulates)
for x in L[i + 2:]:
    f = [y.strip() for y in x.split(" | ")]
    if len(f) < len(hdr): break
    assert f[12] == "yes"; cap[f[0]] = (int(f[6]), int(f[8]))
C = [int(r["C"]) for r in per]
BLACK, RED, BLUE = "black", "#C8312B", "#0072B2"
paths = [("S", "S, packed scalar", BLACK, "s", (0, (4, 2)), "white"), ("V", "V, row level, view", RED, "o", (0, (1, 1.5)), "white"),
         ("K", "K, row level, copy", RED, "o", "-", None), ("MK", "MK, matrix level, copy", BLUE, "D", (0, (4, 2)), "white"),
         ("MV", "MV, matrix level, view", BLUE, "D", "-", None)]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.5, "hatch.linewidth": 0.5})
def finish(fig, ax, name):
    ax.grid(axis="y", linewidth=0.3, color="0.85"); ax.set_axisbelow(True); ax.tick_params(width=0.5, length=2.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3); fig.savefig(name); print("wrote " + name)

fig, a = plt.subplots(figsize=(3.35, 2.75))            # one column
for key, label, color, marker, ls, face in paths:
    y = [float(r[key + " gas/MAC"]) for r in per]
    a.plot(C, y, color=color, marker=marker, markersize=3.5, linewidth=1.0, linestyle=ls, label=label, markerfacecolor=face if face else color)
    print("%-3s gas per multiply-accumulate: %s" % (key, " ".join("%.3f" % v for v in y)))
a.set_xscale("log", base=2); a.set_xticks(C); a.set_xticklabels([str(n) for n in C], fontsize=7, rotation=45); a.minorticks_off()
a.set_yscale("log"); a.set_yticks([1, 2, 3, 5, 10]); a.set_yticklabels(["1", "2", "3", "5", "10"]); a.set_ylim(1, 13)
a.set_xlabel("feature count $C$ ($R = 128$ samples)"); a.set_ylabel("gas per multiply-accumulate")
a.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=2.4, columnspacing=1.0, borderaxespad=0.1)
finish(fig, a, "outputs/fig_gram_gas.pdf")

fig, b = plt.subplots(figsize=(3.35, 2.3))             # one column
order = sorted(cap, key=lambda p: cap[p]); col = {"S": "#4D4D4D", "V": RED, "K": RED, "MK": BLUE, "MV": BLUE}; hat = {"V": "////", "MK": "////"}
for k, p in enumerate(order):
    c, mac = cap[p]
    b.bar(k, c, 0.62, color="white" if p in hat else col[p], edgecolor=col[p], hatch=hat.get(p), linewidth=0.6)
    b.text(k, c + 4, "%d\n%.2f M" % (c, mac / 1e6), ha="center", va="bottom", fontsize=7)
    print("%-3s largest C %d, multiply-accumulates %d" % (p, c, mac))
b.set_xticks(range(len(order))); b.set_xticklabels(["Path " + p for p in order], fontsize=7); b.set_ylim(0, 300)
b.set_ylabel("largest $C$ within the cap")
finish(fig, b, "outputs/fig_gram_cap.pdf")
