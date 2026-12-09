#!/usr/bin/env python3
# tx_overhead.py -- What a whole transaction adds to the execution gas of the network contracts, and a test of
# the call-data floor of EIP-7623 for every whole transaction reported in the paper.
#
# The network programs (mnist_swar_codecopy, mnist_codecopy, mnist_codecopy16, mnist_matmul) report the execution gas of the
# call. A transaction that carries one image also pays the intrinsic gas (21000) and its call data (16 gas per
# non-zero byte, 4 per zero byte). The call data of an image is known from the image alone: a pixel is 0..255 and
# occupies one byte that is non-zero when the pixel is, and every other byte of the payload is zero. The payload
# has 32 bytes per 8 pixels (Paths S and N) or per 16 pixels (Paths N16 and M).
#
# EIP-7623 charges a transaction  21000 + max(4 * tokens + execution, 10 * tokens)  with
# tokens = zero bytes + 4 * non-zero bytes. The floor (second term) decides only when execution < 6 * tokens.
# The script tests this for the four cold network transactions and for the five Gram-matrix transactions at the
# per-transaction cap (table of gram_views).
#
# Every number is read from data/ and outputs/; nothing is typed in except the protocol constants above.
# Usage (from the repository root): python3 training/tx_overhead.py     (writes outputs/tx_overhead.txt)
import re

G_TX, G_NZ, G_Z, STD, FLOOR = 21000, 16, 4, 4, 10


def grab(filename, pattern):
    return int(re.search(pattern, open("outputs/" + filename).read()).group(1))


def main():
    out = []; w = out.append
    tok = open("data/mnist_batch.txt").read().split()
    pix = [int(x) for x in tok[14:14 + 784]]                      # first image: after 2 header values, label, prediction, 10 scores
    assert len(pix) == 784 and min(pix) >= 0 and max(pix) <= 255
    nz = sum(1 for p in pix if p != 0)
    cap = grab("mnist_codecopy.txt", r"EIP-7825 cap (\d+)")
    rows = [("S", 8, grab("mnist_swar_codecopy.txt", r"\[N= 1\] cold/warm = (\d+)/")),
            ("N", 8, grab("mnist_codecopy.txt", r"\[N= 1\] cold/warm = (\d+)/")),
            ("N16", 16, grab("mnist_codecopy16.txt", r"\[N= 1\] cold/warm = (\d+)/")),
            ("M", 16, grab("mnist_matmul.txt", r"\[N= 1\] cold/warm = (\d+)/"))]      # 784 pixels of two bytes, the same 1568 bytes as Path N16
    w("WHOLE TRANSACTION OF THE NETWORK CONTRACTS (weights as contract code, cold, first test image)")
    w("intrinsic gas %d | call data %d gas per non-zero byte and %d per zero byte | cap %d | non-zero pixels of the image: %d of 784" % (G_TX, G_NZ, G_Z, cap, nz))
    w(" path | call data bytes | non-zero | call data gas | intrinsic + call data | execution gas | share of cap | transaction gas | share of cap")
    tx = {}; checks = []
    for name, lanes, ex in rows:
        nbytes = -(-784 // lanes) * 32; cd = G_NZ * nz + G_Z * (nbytes - nz); add = G_TX + cd; tx[name] = (ex, ex + add)
        w("%5s | %15d | %8d | %13d | %21d | %13d | %11.2f%% | %15d | %11.2f%%" % (name, nbytes, nz, cd, add, ex, 100.0 * ex / cap, ex + add, 100.0 * (ex + add) / cap))
        checks.append(("network, Path %s" % name, (nbytes - nz) + 4 * nz, ex))
    w("ratio Path S / Path N16: execution gas %.2f | whole transaction %.2f" % (tx["S"][0] / tx["N16"][0], tx["S"][1] / tx["N16"][1]))
    w("ratio Path S / Path N:   execution gas %.2f | whole transaction %.2f" % (tx["S"][0] / tx["N"][0], tx["S"][1] / tx["N"][1]))
    w("ratio Path S / Path M:   execution gas %.2f | whole transaction %.2f" % (tx["S"][0] / tx["M"][0], tx["S"][1] / tx["M"][1]))

    L = open("outputs/scaling_runs/x86_run1_gram_avx2.txt").read().split("\n")
    i = next(n for n, x in enumerate(L) if x.startswith("LARGEST FEATURE COUNT"))
    for x in L[i + 2:i + 7]:
        f = [y.strip() for y in x.split(" | ")]
        intr, total = int(f[9]), int(f[10]); assert (intr - G_TX) % STD == 0
        checks.append(("Gram matrix, Path %s, C = %s" % (f[0], f[6]), (intr - G_TX) // STD, total - intr))
    w("")
    w("CALL-DATA FLOOR OF EIP-7623: gas = %d + max(%d * tokens + execution, %d * tokens), tokens = zero bytes + 4 * non-zero bytes" % (G_TX, STD, FLOOR))
    w("%-30s | %8s | %13s | %10s | %19s | %s" % ("transaction", "tokens", "execution gas", "6 * tokens", "execution / 6 tokens", "floor decides"))
    hit = 0
    for name, t, ex in checks:
        dec = STD * t + ex < FLOOR * t; hit += dec
        w("%-30s | %8d | %13d | %10d | %19.1f | %s" % (name, t, ex, 6 * t, ex / (6.0 * t), "YES" if dec else "no"))
    w("the floor decides the gas of %d of the %d transactions" % (hit, len(checks)))
    w("*** TX OVERHEAD COMPLETE ***")
    text = "\n".join(out) + "\n"; open("outputs/tx_overhead.txt", "w").write(text); print(text, end="")


main()
