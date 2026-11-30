#!/usr/bin/env python3
# fig_dense.py -- Figure: computational gas per multiply-accumulate of the dense layer (128 neurons x I inputs)
# against the row length I, for the packed scalar program (Path S), the group-level program (Path B), the
# row-level program (Path N) and the matrix-level program (Path M). Path N16 has the gas of Path N within
# ten percent at every length and is left out of the drawing. Every number is read from
# outputs/timed_summary.txt (training/timed_summary.py); the division by 128 * I is done here.
# Usage (from the repository root): python3 training/timed_summary.py && python3 training/fig_dense.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = open("outputs/timed_summary.txt").read().split("\n")
i = next(n for n, x in enumerate(L) if x.startswith("=") and "DENSE LAYER" in x)
assert L[i + 1].startswith("Compute gas, the same table in all twelve files: yes")
hdr = [h.strip() for h in L[i + 2].split(" | ")]; rows = []
for x in L[i + 3:]:
    f = [y.strip() for y in x.split(" | ")]
    if len(f) < len(hdr): break
    rows.append(dict(zip(hdr, f)))
I = [int(r["I"]) for r in rows]
paths = [("S", "Path S, packed scalar", "black", "s", (0, (4, 2))), ("B", "Path B, group level", "#8C8C8C", "^", "-"),
         ("N", "Path N, row level", "#A3202F", "o", "-"), ("M", "Path M, matrix level", "#1F4E8C", "D", "-")]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(3.35, 2.5))
for key, label, color, marker, ls in paths:
    y = [int(r["gas " + key]) / (128.0 * n) for r, n in zip(rows, I)]
    ax.plot(I, y, color=color, marker=marker, markersize=3.5, linewidth=1.0, linestyle=ls, label=label)
    print("%-3s gas per multiply-accumulate: %s" % (key, " ".join("%.3f" % v for v in y)))
ax.set_xscale("log", base=2); ax.set_xticks(I); ax.set_xticklabels([str(n) for n in I], fontsize=7, rotation=45)
ax.minorticks_off(); ax.set_ylim(0, 7.4); ax.set_xlabel("row length $I$ (inputs per neuron)"); ax.set_ylabel("gas per multiply-accumulate")
ax.grid(axis="y", linewidth=0.3, color="0.85"); ax.set_axisbelow(True); ax.tick_params(width=0.5, length=2.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2, handlelength=2.2, columnspacing=1.0, borderaxespad=0.1)
fig.tight_layout(pad=0.3); fig.savefig("outputs/fig_dense.pdf")
print("wrote outputs/fig_dense.pdf")
