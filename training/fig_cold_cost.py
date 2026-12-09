#!/usr/bin/env python3
# fig_cold_cost.py -- Figure: cold single-image inference cost of six deployable contracts of the MNIST
# network, named by their execution path and by the place of the weights (storage slots or contract code).
# Every number is read from the output files of run_all.sh; nothing is typed in.
# Usage (from the repository root): python3 training/fig_cold_cost.py
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def grab(filename, pattern):
    text = open("outputs/" + filename).read()
    return int(re.search(pattern, text).group(1))

BLACK, RED = "#4D4D4D", "#C8312B"
bars = [   # label, gas, colour, hatch
    ("Path S,\nstorage",          grab("mnist_loops.txt",         r"\[S2 N= 1\] cold/warm = (\d+)/"),           BLACK, None),
    ("Path N,\nstorage",          grab("mnist_rowmacc.txt",       r"\[N= 1\] N-deployable cold/warm = (\d+)/"), RED,   None),
    ("Path S,\ncode",             grab("mnist_swar_codecopy.txt", r"\[N= 1\] cold/warm = (\d+)/"),              BLACK, None),
    ("Path N,\ncode",             grab("mnist_codecopy.txt",      r"\[N= 1\] cold/warm = (\d+)/"),              RED,   None),
    ("Path N16,\ncode",           grab("mnist_codecopy16.txt",    r"\[N= 1\] cold/warm = (\d+)/"),              RED,   "////"),
    ("Path M,\ncode",             grab("mnist_matmul.txt",        r"\[N= 1\] cold/warm = (\d+)/"),              RED,   "xxxx"),
]
cap = grab("mnist_codecopy.txt", r"EIP-7825 cap (\d+)")
for name, gas, _, _ in bars: print("%-18s %10d  %.1f%% of the cap" % (name.replace("\n", " "), gas, 100.0 * gas / cap))
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "sans-serif", "axes.linewidth": 0.5, "hatch.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(3.35, 2.45))          # 85 mm wide, one column
y = list(range(len(bars)))[::-1]                      # first contract on top
for yi, (name, gas, color, hatch) in zip(y, bars):
    ax.barh(yi, gas, color="white" if hatch else color, edgecolor=color, hatch=hatch, height=0.5, linewidth=0.6)
    ax.text(gas * 1.12, yi, f"{gas:,}", va="center", ha="left", fontsize=7)
ax.axvline(cap, color="#555555", linestyle=(0, (3, 2)), linewidth=0.8)
ax.annotate("per-transaction\ngas cap (EIP-7825)\n16,777,216", xy=(cap, 1.0), xytext=(cap * 1.25, 1.0), fontsize=6.8, color="#555555", va="center", ha="left")
ax.set_xscale("log"); ax.set_xlim(1e5, 1e9); ax.set_ylim(-0.6, len(bars) - 0.4)
ax.set_yticks(y); ax.set_yticklabels([b[0] for b in bars], fontsize=6.8, linespacing=0.95)
ax.set_xlabel("cold single-image inference cost (gas)")
for side in ("top", "right"): ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0); ax.tick_params(width=0.5, length=2.5)
ax.grid(axis="x", color="#dddddd", linewidth=0.4); ax.set_axisbelow(True)
fig.tight_layout(pad=0.3); fig.savefig("outputs/fig_cold_cost.pdf")
print("wrote outputs/fig_cold_cost.pdf")
