#!/usr/bin/env python3
# argmax_updates.py -- Why the cold gas of the Path N16 contract differs between the MNIST and the Fashion-MNIST
# weights although both contracts are produced by the same generator.
#
# The only branch of the contract that depends on the input is in its argmax loop: the loop starts with the
# score of class 0 and stores a new running maximum (value and index) whenever a later class has a larger score.
# This script recomputes the integer scores of the first test image of each dataset with the arithmetic of the
# contract (the C++ reference of mnist_codecopy16.cpp: 32-bit sums, right shift, clip to 0..32767, output-layer
# bias), counts these updates and sets them against the measured gas of the two contracts.
#
# Every number is read from data/ and outputs/; nothing is typed in.
# Usage (from the repository root): python3 training/argmax_updates.py     (writes outputs/argmax_updates.txt)
import re


def scores(pfx, batch):
    S, SH1, SH2, H1, H2 = [int(x) for x in open("data/%smeta.txt" % pfx).read().split()[:5]]
    rd = lambda n: [int(x) for x in open("data/%s%s.txt" % (pfx, n)).read().split()]
    W1, W2, W3, b1, b2, b3 = rd("W1"), rd("W2"), rd("W3"), rd("b1"), rd("b2"), rd("b3")
    g = [int(x) for x in open("data/" + batch).read().split()[14:14 + 784]]     # first image
    rss = lambda v, sh: min(max(v, 0) >> sh, 32767)
    h1 = [rss(b1[n] + sum(g[i] * W1[i * H1 + n] for i in range(784)), SH1) for n in range(H1)]
    h2 = [rss(b2[n] + sum(h1[i] * W2[i * H2 + n] for i in range(H1)), SH2) for n in range(H2)]
    return [b3[c] + sum(h2[i] * W3[i * 10 + c] for i in range(H2)) for c in range(10)]


def updates(sc):
    best, n = sc[0], 0
    for s in sc[1:]:
        if s > best: best, n = s, n + 1
    return n


def grab(filename, pattern):
    return [int(x) for x in re.search(pattern, open("outputs/" + filename).read()).groups()]


def main():
    out = []; w = out.append
    w("ARGMAX UPDATES OF THE FIRST TEST IMAGE AND THE GAS OF THE PATH N16 CONTRACT")
    res = {}
    for name, pfx, batch, f in (("MNIST", "deep_", "mnist_batch.txt", "mnist_codecopy16.txt"), ("Fashion-MNIST", "fashion_", "fashion_batch.txt", "fashion_codecopy16.txt")):
        sc = scores(pfx, batch); u = updates(sc)
        cold = grab(f, r"\[N= 1\] cold/warm = (\d+)/")[0]; marg = grab(f, r"marginal per image \(memory-stripped\): (\d+) ")[0]
        res[name] = (u, cold, marg)
        w("%-14s | predicted class %d | updates of the running maximum %d | cold gas, one image %d | marginal gas per image %d" % (name, sc.index(max(sc)), u, cold, marg))
    a, b = res["MNIST"], res["Fashion-MNIST"]
    w("difference Fashion-MNIST minus MNIST | updates %d | cold gas %d | marginal gas %d" % (b[0] - a[0], b[1] - a[1], b[2] - a[2]))
    if b[0] != a[0]: w("gas per update of the running maximum: %.1f" % ((b[1] - a[1]) / (b[0] - a[0])))
    w("*** ARGMAX UPDATES COMPLETE ***")
    text = "\n".join(out) + "\n"; open("outputs/argmax_updates.txt", "w").write(text); print(text, end="")


main()
