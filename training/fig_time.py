#!/usr/bin/env python3
# fig_time.py -- Figure: time ratio of the packed scalar program (Path S) to the matrix-level program on the
# four builds, with the gas ratio of the same rows. Panel (a): dense layer, Path S / Path M against the row
# length. Panel (b): Gram matrix with R = 128 samples of the pseudo-random data, Path S / Path MV against the
# feature count. Times are medians of three runs. Every number is read from outputs/timed_summary.txt
# (training/timed_summary.py); nothing is typed in.
# Usage (from the repository root): python3 training/timed_summary.py && python3 training/fig_time.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = open("outputs/timed_summary.txt").read().split("\n")
def rows_after(i):
    hdr = [h.strip() for h in L[i].split(" | ")]; rows = []
    for x in L[i + 1:]:
        f = [y.strip() for y in x.split(" | ")]
        if len(f) < len(hdr) - 1 or x.startswith("Range"): break
        rows.append(dict(zip(hdr, f)))
    return rows
data = {}; sec = None                                # section -> {"gas": rows, build label: rows}
for i, x in enumerate(L):
    if x.startswith("=" * 20 + " GRAM"): sec = "gram"; data[sec] = {}
    if x.startswith("=" * 20 + " DENSE"): sec = "dense"; data[sec] = {}
    if x.startswith("=" * 20 + " TIME RATIO"): sec = None
    if sec and x.startswith("Compute gas"): assert x.endswith("yes"); data[sec]["gas"] = rows_after(i + 1)
    if sec and x.startswith("Time of the computation, "): data[sec][x.split(", ")[1]] = rows_after(i + 1)
builds = [("x86-64 AVX2", "x86-64, AVX2", "#0072B2", "-", "o", None), ("x86-64 scalar", "x86-64, scalar fallback", "#0072B2", (0, (4, 2)), "o", "white"),
          ("AArch64 NEON", "AArch64, NEON", "#C8312B", "-", "s", None), ("AArch64 scalar", "AArch64, scalar fallback", "#C8312B", (0, (4, 2)), "s", "white")]
panels = [("dense", "S/M", lambda r: True, "I", "row length $I$ (128 neurons)", "(a) dense layer, Path S / Path M"),
          ("gram", "S/MV", lambda r: r["data"] == "random" and r["R"] == "128", "C", "feature count $C$ ($R = 128$ samples)", "(b) Gram matrix, Path S / Path MV")]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.5})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, (sec, ratio, keep, xkey, xlabel, title) in zip(axes, panels):
    idx = [k for k, r in enumerate(data[sec]["gas"]) if keep(r)]; x = [int(data[sec]["gas"][k][xkey]) for k in idx]
    for key, label, color, ls, marker, face in builds:
        y = [float(data[sec][key][k][ratio]) for k in idx]
        ax.plot(x, y, color=color, linestyle=ls, marker=marker, markersize=3.5, linewidth=1.0, markerfacecolor=face if face else color, label=label)
        print("%-6s %-15s %s" % (sec, key, " ".join("%.2f" % v for v in y)))
    g = [float(data[sec]["gas"][k][ratio]) for k in idx]
    ax.plot(x, g, color="black", linestyle=(0, (1, 1.5)), linewidth=1.2, label="gas ratio (every build)")
    print("%-6s %-15s %s" % (sec, "gas", " ".join("%.2f" % v for v in g)))
    ax.set_xscale("log", base=2); ax.set_xticks(x); ax.set_xticklabels([str(n) for n in x], fontsize=7, rotation=45); ax.minorticks_off()
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=8, loc="left", pad=3); ax.set_ylim(0, 13)
    ax.grid(axis="y", linewidth=0.3, color="0.85"); ax.set_axisbelow(True); ax.tick_params(width=0.5, length=2.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("ratio of Path S to the\nmatrix-level path")
axes[1].legend(frameon=False, fontsize=7, loc="upper left", ncol=2, handlelength=2.6, columnspacing=1.0, borderaxespad=0.1)
fig.tight_layout(pad=0.3, w_pad=1.2); fig.savefig("outputs/fig_time.pdf")
print("wrote outputs/fig_time.pdf")
