// mnist_matmul.cpp: the code-as-storage network contract with the MATRIX-LEVEL instruction (Path M).
//
// Each layer is one XMATMUL over two matrix views (32-byte MatrixHeader, 16-bit little-endian elements):
// the weights of the layer are a view of (neurons) x (inputs + 2) elements and the input of the layer is a view
// of 1 x (inputs + 2) elements. The two extra elements carry the bias inside the product: the input view ends
// with the constants 32767 and 1, and row n of the weight view ends with q_n and r_n, where
// bias_n = q_n * 32767 + r_n and both parts fit in 16 bits. One XMATMUL therefore writes
// sum_i w_ni x_i + bias_n for every neuron of the layer, as one 32-bit word per neuron.
// BETWEEN THE LAYERS the contract uses standard instructions only. A loop per neuron reads the output word,
// applies the rectifier, the right shift and the clip to 0..32767 (the same idiom as Path S) and writes the
// result as a 16-bit element into the input view of the next layer with two MSTORE8.
// The ten output words of the third XMATMUL are the scores (output-layer bias included); the argmax loop is
// that of mnist_codecopy16. Weights are read from data contracts with EXTCODECOPY, as in mnist_codecopy16;
// the headers of the three weight views are part of that data, and the headers and constants of the three
// input views are written once per call. The call data of an image is 784 pixels of two bytes each.
// Optional argument "fashion": the same generator on the Fashion-MNIST files.
// CHECKS: (1) 20 images, C++ reference == contract (2) cold-warm == data contracts * 2,500 for every batch
// size (3) MSIZE == expected (4) repeat run identical (5) code size under 24,576 (6) marginal cost per
// image constant over N = 1..16 (7) the ten output scores == C++ on 20 images.
// Deployment costs are computed from the gas schedule and printed as such; they are not measured.
// Compile with -DLOCAL_TEST to dump the bytecode, data contracts and calldata instead of running evmone.
#ifndef LOCAL_TEST
#include <evmc/evmc.h>
#include <evmc/evmc.hpp>
#include <evmc/mocked_host.hpp>
#include <dlfcn.h>
#endif
#include "net_timing.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static long long memgas(long long bytes) { long long a = (bytes + 31) / 32; return 3 * a + (a * a) / 512; }
static long long pad32(long long x) { return (x + 31) / 32 * 32; }

int main(int argc, char** argv) {
    // optional argument "fashion": the same contract generator on the Fashion-MNIST weight files (fashion_*.txt,
    // fashion_batch.txt); without it the MNIST files (deep_*.txt, mnist_batch.txt) are used
    const bool fashion = (argc > 1 && std::string(argv[1]) == "fashion");
    const std::string pfx = fashion ? "fashion_" : "deep_";
    const std::string batchFile = fashion ? "fashion_batch.txt" : "mnist_batch.txt";
    printf("dataset: %s (weights %s*.txt, images %s)\n", fashion ? "Fashion-MNIST" : "MNIST", pfx.c_str(), batchFile.c_str());
    int S, SHIFT1, SHIFT2, H1, H2;
    { std::ifstream f(pfx + "meta.txt"); f >> S >> SHIFT1 >> SHIFT2 >> H1 >> H2; }
    const int I = 784, CDIMG = I * 2;            // call data of one image: 784 pixels, two bytes each
    std::vector<int> W1(H1 * I), W2(H2 * H1), W3(H2 * 10);
    { std::ifstream f(pfx + "W1.txt"); for (auto& x : W1) f >> x; }
    { std::ifstream f(pfx + "W2.txt"); for (auto& x : W2) f >> x; }
    { std::ifstream f(pfx + "W3.txt"); for (auto& x : W3) f >> x; }
    std::vector<long long> b1(H1), b2(H2), b3(10);
    { std::ifstream f(pfx + "b1.txt"); for (auto& x : b1) f >> x; }
    { std::ifstream f(pfx + "b2.txt"); for (auto& x : b2) f >> x; }
    { std::ifstream f(pfx + "b3.txt"); for (auto& x : b3) f >> x; }
    std::ifstream bf(batchFile); int Nb, wsc; bf >> Nb >> wsc;
    const int N_RUN = std::min(Nb, 500);
    std::vector<std::vector<int>> imgs(N_RUN, std::vector<int>(I));
    for (int im = 0; im < N_RUN; ++im) { int tlb, pfo; bf >> tlb >> pfo; double tmp; for (int i = 0; i < 10; ++i) bf >> tmp; for (int i = 0; i < I; ++i) bf >> imgs[im][i]; }
    auto rss = [&](long long v, int sh) -> int { if (v < 0) v = 0; v >>= sh; if (v > 32767) v = 32767; return (int)v; };
    auto cppScores = [&](int im, std::vector<long long>& sc) -> int {
        std::vector<int>& g = imgs[im];
        std::vector<int> h1r(H1); for (int n = 0; n < H1; ++n) { long long s = b1[n]; for (int i = 0; i < I; ++i) s += (long long)g[i] * W1[i * H1 + n]; h1r[n] = rss(s, SHIFT1); }
        std::vector<int> h2r(H2); for (int n = 0; n < H2; ++n) { long long s = b2[n]; for (int i = 0; i < H1; ++i) s += (long long)h1r[i] * W2[i * H2 + n]; h2r[n] = rss(s, SHIFT2); }
        sc.assign(10, 0); for (int c = 0; c < 10; ++c) { long long s = b3[c]; for (int i = 0; i < H2; ++i) s += (long long)h2r[i] * W3[i * 10 + c]; sc[c] = s; }
        return (int)(std::max_element(sc.begin(), sc.end()) - sc.begin());
    };
    auto cppPred = [&](int im) -> int { std::vector<long long> sc; return cppScores(im, sc); };

    // matrix views: 32-byte header (rows, cols, row stride, column stride as 64-bit little-endian words) and
    // 16-bit little-endian elements; every view is padded to whole words
    const int C1 = I + 2, C2 = H1 + 2, C3 = H2 + 2;          // inputs of a layer plus the two bias columns
    const int X1 = 0, INP = X1 + 32;                          // input view of layer 1; the pixels are copied to INP
    const int X1SZ = (int)pad32(32 + 2 * C1);
    const int W1M = X1 + X1SZ;                                // data region (weight views), contiguous
    const int W1V = W1M, W1SZ = (int)pad32(32 + 2 * (long long)H1 * C1);
    const int W2V = W1V + W1SZ, W2SZ = (int)pad32(32 + 2 * H2 * C2);
    const int W3V = W2V + W2SZ, W3SZ = (int)pad32(32 + 2 * 10 * C3);
    const int DATA_END = W3V + W3SZ;
    const int X2 = DATA_END, X2SZ = (int)pad32(32 + 2 * C2);  // input views of layers 2 and 3
    const int X3 = X2 + X2SZ, X3SZ = (int)pad32(32 + 2 * C3);
    const int O1 = X3 + X3SZ, O2 = O1 + H1 * 32, SCO = O2 + H2 * 32;      // output words of the three products
    const int NCNT = SCO + 10 * 32, MAXV = NCNT + 32, MAXI = MAXV + 32, CNT2 = MAXI + 32;
    const int NIMG = CNT2 + 32, ICNT = NIMG + 32, PREDS = ICNT + 32;

    auto header = [&](long long rows, long long cols) { std::vector<uint8_t> h(32, 0); long long f[4] = {rows, cols, cols, 1}; for (int k = 0; k < 4; ++k) for (int b = 0; b < 8; ++b) h[k * 8 + b] = (uint8_t)(f[k] >> (8 * b)); return h; };
    auto el16 = [&](std::vector<uint8_t>& v, long long val) { if (val < -32768 || val > 32767) { printf("*** element %lld does not fit in 16 bits, stop ***\n", val); std::exit(1); } uint16_t u = (uint16_t)(int16_t)val; v.push_back(u & 0xFF); v.push_back(u >> 8); };
    // bias = q * 32767 + r with |r| <= 16383; q must fit in 16 bits
    auto biasParts = [&](long long b, long long& q, long long& r) { q = (b >= 0 ? b + 16383 : b - 16383) / 32767; r = b - q * 32767; };
    std::vector<uint8_t> data;                                // the three weight views in memory order
    auto addView = [&](int rows, int cols, const std::vector<int>& W, int outs, const std::vector<long long>& bias, int size) {
        size_t start = data.size(); std::vector<uint8_t> h = header(rows, cols + 2); data.insert(data.end(), h.begin(), h.end());
        for (int n = 0; n < rows; ++n) { for (int i = 0; i < cols; ++i) el16(data, W[(size_t)i * outs + n]); long long q, r; biasParts(bias[n], q, r); el16(data, q); el16(data, r); }
        while (data.size() < start + (size_t)size) data.push_back(0);
    };
    addView(H1, I, W1, H1, b1, W1SZ); addView(H2, H1, W2, H2, b2, W2SZ); addView(10, H2, W3, 10, b3, W3SZ);
    if ((int)data.size() != DATA_END - W1M) { printf("*** data region has the wrong size, stop ***\n"); return 1; }
    const int matWords = (int)data.size() / 32;
    const long long MACS = (long long)I * H1 + (long long)H1 * H2 + (long long)H2 * 10;
    // data contracts: STOP byte + up to 24,575 data bytes each (EIP-170 limit 24,576)
    const int CHUNK = 24575;
    std::vector<std::vector<uint8_t>> dcode; std::vector<int> dlen, ddest;
    for (size_t off = 0; off < data.size(); off += CHUNK) {
        int len = (int)std::min((size_t)CHUNK, data.size() - off);
        std::vector<uint8_t> c; c.push_back(0x00); c.insert(c.end(), data.begin() + off, data.begin() + off + len);
        dcode.push_back(c); dlen.push_back(len); ddest.push_back(W1M + (int)off);
    }
    const int NDATA = (int)dcode.size();

    // ================= M-deployable (looped loader, batch loop, one XMATMUL per layer) =================
    std::vector<uint8_t> code;
    auto B_ = [&](uint8_t x) { code.push_back(x); };
    auto P1 = [&](uint8_t v) { B_(0x60); B_(v); };
    auto P3 = [&](int v) { B_(0x62); B_((v >> 16) & 0xFF); B_((v >> 8) & 0xFF); B_(v & 0xFF); };
    auto PUSH = [&](int v) { if (v < 256) P1((uint8_t)v); else if (v < 65536) { B_(0x61); B_((v >> 8) & 0xFF); B_(v & 0xFF); } else P3(v); };
    auto P4 = [&](uint32_t v) { B_(0x63); B_((v >> 24) & 0xFF); B_((v >> 16) & 0xFF); B_((v >> 8) & 0xFF); B_(v & 0xFF); };
    auto P32 = [&](const std::vector<uint8_t>& w) { B_(0x7F); for (int i = 0; i < 32; ++i) B_(w[i]); };
    const uint8_t xgtcfg = (1 << 5) | 2;
    auto patch3 = [&](int ph, int target) { code[ph] = (target >> 16) & 0xFF; code[ph + 1] = (target >> 8) & 0xFF; code[ph + 2] = target & 0xFF; };
    auto emitCodeLoader = [&]() {      // EXTCODECOPY(addr_k, dest_k, 1, len_k) for every data contract
        for (int d = 0; d < NDATA; ++d) {
            PUSH(dlen[d]); P1(1); PUSH(ddest[d]);
            B_(0x73); for (int b = 0; b < 19; ++b) B_(0x00); B_((uint8_t)(0xD0 + d));   // PUSH20 address
            B_(0x3C);
        }
    };
    auto emitSetup = [&]() {           // headers of the three input views and their constants 32767 and 1, once per call
        std::vector<uint8_t> cw(32, 0); cw[0] = 0xFF; cw[1] = 0x7F; cw[2] = 0x01;      // elements 32767 and 1, little-endian
        const int xv[3] = {X1, X2, X3}, cols[3] = {C1, C2, C3};
        for (int k = 0; k < 3; ++k) { P32(header(1, cols[k])); PUSH(xv[k]); B_(0x52); P32(cw); PUSH(xv[k] + 32 + 2 * (cols[k] - 2)); B_(0x52); }
    };
    // between two layers, standard instructions only: for every neuron, output word -> rectifier, shift, clip ->
    // 16-bit element of the next input view
    auto activation = [&](int M, int OSRC, int XDST, int SHIFT) {
        P1(0); PUSH(NCNT); B_(0x52);
        int outer = (int)code.size(); B_(0x5B);
        PUSH(NCNT); B_(0x51); PUSH(M); B_(0x11); B_(0x15); P3(0); int oe_ph = (int)code.size() - 3; B_(0x57);
        PUSH(NCNT); B_(0x51); P1(32); B_(0x02); PUSH(OSRC); B_(0x01); B_(0x51);                  // [v] output word of the neuron
        P1(3); B_(0x0B);                                                                          // SIGNEXTEND(3): signed 32-bit value
        B_(0x80); P1(0); B_(0x13); B_(0x15); B_(0x02);                                            // rectifier: v * (v >= 0)
        P1((uint8_t)SHIFT); B_(0x1C);                                                             // right shift -> [h]
        B_(0x80); PUSH(32767); B_(0x90); B_(0x13);                                                // [h, h > 32767]
        PUSH(32767); B_(0x82); B_(0x90); B_(0x03); B_(0x02); B_(0x01);                            // clip: h + (h > 32767) * (32767 - h)
        PUSH(NCNT); B_(0x51); P1(1); B_(0x1B); PUSH(XDST + 32); B_(0x01);                         // [h, addr] addr = element NCNT of the next view
        B_(0x81); B_(0x81); B_(0x53);                                                             // MSTORE8(addr, h): low byte
        B_(0x90); P1(8); B_(0x1C); B_(0x90); P1(1); B_(0x01); B_(0x53);                           // MSTORE8(addr + 1, h >> 8): high byte
        PUSH(NCNT); B_(0x51); P1(1); B_(0x01); PUSH(NCNT); B_(0x52);
        PUSH(outer); B_(0x56);
        int oe = (int)code.size(); B_(0x5B); patch3(oe_ph, oe);
    };
    auto emitBody = [&]() {
        PUSH(O1); PUSH(X1); PUSH(W1V); B_(0xE9);              // XMATMUL(W1 view, x view) -> H1 output words
        activation(H1, O1, X2, SHIFT1);
        PUSH(O2); PUSH(X2); PUSH(W2V); B_(0xE9);
        activation(H2, O2, X3, SHIFT2);
        PUSH(SCO); PUSH(X3); PUSH(W3V); B_(0xE9);             // the ten scores, output-layer bias included
        PUSH(SCO); B_(0x51); PUSH(MAXV); B_(0x52); P1(0); PUSH(MAXI); B_(0x52); P1(1); PUSH(CNT2); B_(0x52);
        int am = (int)code.size(); B_(0x5B);
        PUSH(CNT2); B_(0x51); P1(10); B_(0x11); B_(0x15); P3(0); int amend_ph = (int)code.size() - 3; B_(0x57);
        PUSH(MAXV); B_(0x51); PUSH(CNT2); B_(0x51); P1(32); B_(0x02); PUSH(SCO); B_(0x01); B_(0x51);
        B_(0xCA); B_(xgtcfg); P4(0xFFFFFFFF); B_(0x16); B_(0x15); P3(0); int amskip_ph = (int)code.size() - 3; B_(0x57);
        PUSH(CNT2); B_(0x51); P1(32); B_(0x02); PUSH(SCO); B_(0x01); B_(0x51); PUSH(MAXV); B_(0x52);
        PUSH(CNT2); B_(0x51); PUSH(MAXI); B_(0x52);
        int amskip = (int)code.size(); B_(0x5B); patch3(amskip_ph, amskip);
        PUSH(CNT2); B_(0x51); P1(1); B_(0x01); PUSH(CNT2); B_(0x52);
        PUSH(am); B_(0x56);
        int amend = (int)code.size(); B_(0x5B); patch3(amend_ph, amend);
    };
    code.clear();
    emitCodeLoader();
    emitSetup();
    B_(0x36); PUSH(CDIMG); B_(0x90); B_(0x04); PUSH(NIMG); B_(0x52);          // NIMG = CALLDATASIZE / 1568
    P1(0); PUSH(ICNT); B_(0x52);
    int lp = (int)code.size(); B_(0x5B);
    PUSH(ICNT); B_(0x51); PUSH(NIMG); B_(0x51); B_(0x11); B_(0x15); P3(0); int eph = (int)code.size() - 3; B_(0x57);
    PUSH(CDIMG); PUSH(ICNT); B_(0x51); PUSH(CDIMG); B_(0x02); PUSH(INP); B_(0x37);
    emitBody();
    PUSH(MAXI); B_(0x51); PUSH(ICNT); B_(0x51); P1(32); B_(0x02); PUSH(PREDS); B_(0x01); B_(0x52);
    PUSH(ICNT); B_(0x51); P1(1); B_(0x01); PUSH(ICNT); B_(0x52);
    PUSH(lp); B_(0x56);
    int ed = (int)code.size(); B_(0x5B); patch3(eph, ed);
    PUSH(NIMG); B_(0x51); P1(32); B_(0x02); PUSH(PREDS); B_(0xF3);
    std::vector<uint8_t> codeD = code;
    std::vector<uint8_t> codeDm = codeD; { for (int t = 0; t < 13; ++t) codeDm.pop_back(); uint8_t t2[] = {0x59, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xF3}; for (uint8_t x : t2) codeDm.push_back(x); }

    printf("Bytecode: inference contract %zu B | %d data contracts of at most %d bytes (%zu data bytes, %d words) | one XMATMUL per layer, 270 gas per call, 5 per output entry and 9 per entry and group of eight elements\n\n", codeD.size(), NDATA, CHUNK + 1, data.size(), matWords);
    auto imgWords = [&](int im, std::vector<uint8_t>& dst) { for (int i = 0; i < I; ++i) { int val = imgs[im][i]; dst.push_back((uint8_t)(val & 0xFF)); dst.push_back((uint8_t)((val >> 8) & 0xFF)); } };

#ifdef LOCAL_TEST
    auto dump = [](const char* name, const std::vector<uint8_t>& v) { std::ofstream f(name, std::ios::binary); f.write((const char*)v.data(), (std::streamsize)v.size()); };
    dump("mm_codeD.bin", codeD); dump("mm_codeDm.bin", codeDm);
    for (int d = 0; d < NDATA; ++d) dump(("mm_data_" + std::to_string(d) + ".bin").c_str(), dcode[d]);
    { std::ofstream f("mm_expected.txt"); f << NDATA << " " << matWords << " " << MACS << " " << SCO << " " << PREDS << " " << W1M << "\n";
      for (int im = 0; im < std::min(N_RUN, 20); ++im) { std::vector<long long> sc; int p = cppScores(im, sc); f << p; for (auto v : sc) f << " " << v; f << "\n";
          std::vector<uint8_t> cd; imgWords(im, cd); dump(("mm_calldata_" + std::to_string(im) + ".bin").c_str(), cd); } }
    printf("LOCAL_TEST: bytecode, data contracts, calldata and expected values written.\n");
    (void)cppPred;
    return 0;
#else
    void* h = dlopen("build/lib/libevmone.so", RTLD_NOW);
    if (!h) { std::cerr << "libevmone not found\n"; return 1; }
    auto create = (evmc_vm * (*)())dlsym(h, "evmc_create_evmone");
    evmc_vm* vm = create();
    evmc::address ADDR{}; ADDR.bytes[18] = 0xc0; ADDR.bytes[19] = 0xde;
    evmc::MockedHost host;
    for (int d = 0; d < NDATA; ++d) { evmc::address a{}; a.bytes[19] = (uint8_t)(0xD0 + d); host.accounts[a].code.assign(dcode[d].begin(), dcode[d].end()); }
    const evmc_host_interface& IF = evmc::MockedHost::get_interface();
    const int64_t GBIG = 200000000000LL;
    auto run = [&](std::vector<uint8_t>& kk, std::vector<uint8_t>& cd, std::vector<int>& preds, long long& w0) -> long long {
        evmc_message msg{}; msg.kind = EVMC_CALL; msg.gas = GBIG; msg.recipient = ADDR; msg.code_address = ADDR;
        msg.input_data = cd.data(); msg.input_size = cd.size();
        auto res = vm->execute(vm, &IF, host.to_context(), EVMC_SHANGHAI, &msg, kk.data(), kk.size());
        long long g = GBIG - res.gas_left; preds.clear(); w0 = -1;
        if (res.status_code == 0 && res.output_data && res.output_size >= 32) {
            long long m = 0; for (int b = 24; b < 32; ++b) m = (m << 8) | res.output_data[b]; w0 = m;
            int n = (int)(res.output_size / 32);
            for (int i = 0; i < n; ++i) { int p = ((int32_t)res.output_data[i * 32 + 28] << 24) | ((int32_t)res.output_data[i * 32 + 29] << 16) | ((int32_t)res.output_data[i * 32 + 30] << 8) | (int32_t)res.output_data[i * 32 + 31]; preds.push_back(p); }
        } else if (res.status_code != 0) printf("  [EXECUTE ERROR] status=%d\n", (int)res.status_code);
        if (res.release) res.release(&res);
        return g;
    };
    // cold run: no account accessed yet in this transaction; warm run: the data contracts were accessed by a previous run
    auto runCold = [&](std::vector<uint8_t>& kk, std::vector<uint8_t>& cd, std::vector<int>& preds, long long& w0) { host.recorded_account_accesses.clear(); return run(kk, cd, preds, w0); };
    auto runWarm = [&](std::vector<uint8_t>& kk, std::vector<uint8_t>& cd, std::vector<int>& preds, long long& w0) { host.recorded_account_accesses.clear(); run(kk, cd, preds, w0); return run(kk, cd, preds, w0); };

    // CHECK 1: 20 images, C++ == contract
    int ok = 0; long long w0; std::vector<int> pr;
    for (int im = 0; im < std::min(N_RUN, 20); ++im) {
        std::vector<uint8_t> cd; imgWords(im, cd); int cp = cppPred(im);
        runCold(codeD, cd, pr, w0); int pD = pr.empty() ? -1 : pr[0];
        if (pD == cp) ok++; else printf("  [MISMATCH] im=%d C++=%d contract=%d\n", im, cp, pD);
    }
    printf("[CHECK 1] 20 images, C++ == contract (code-as-storage, one XMATMUL per layer): %d/20 %s\n", ok, ok == 20 ? "PASSED" : "FAILED");
    if (ok != 20) { printf("*** CHECK 1 FAILED -> no measurement ***\n"); vm->destroy(vm); dlclose(h); return 1; }
    bool fail = false;
    // CHECK 7: the ten output scores of the contract equal the C++ scores (20 images). The contract returns the
    // prediction only, so the same code is run with a tail that returns the score words instead.
    { std::vector<uint8_t> cs = codeD; for (int t = 0; t < 13; ++t) cs.pop_back();
      uint8_t t3[] = {0x61, 0x01, 0x40, 0x62, (uint8_t)(SCO >> 16), (uint8_t)(SCO >> 8), (uint8_t)SCO, 0xF3}; for (uint8_t x : t3) cs.push_back(x);   // RETURN(SCO, 320)
      int good = 0;
      for (int im = 0; im < std::min(N_RUN, 20); ++im) {
          std::vector<uint8_t> cd; imgWords(im, cd); std::vector<long long> sc; cppScores(im, sc); host.recorded_account_accesses.clear();
          evmc_message msg{}; msg.kind = EVMC_CALL; msg.gas = GBIG; msg.recipient = ADDR; msg.code_address = ADDR; msg.input_data = cd.data(); msg.input_size = cd.size();
          auto res = vm->execute(vm, &IF, host.to_context(), EVMC_SHANGHAI, &msg, cs.data(), cs.size()); bool eq = res.status_code == 0 && res.output_size == 320;
          for (int c = 0; c < 10 && eq; ++c) { int32_t v = 0; for (int b = 28; b < 32; ++b) v = (int32_t)(((uint32_t)v << 8) | res.output_data[c * 32 + b]); if ((long long)v != sc[c]) eq = false; }
          good += eq; if (res.release) res.release(&res); }
      printf("[CHECK 7] 20 images, the ten output scores (output-layer bias included) == C++: %d/20 %s\n", good, good == 20 ? "PASSED" : "FAILED");
      if (good != 20) fail = true; }
    printf("[CHECK 5] EIP-170 (<24,576): inference contract %zu B, largest data contract %zu B %s\n", codeD.size(), dcode[0].size(), (codeD.size() < 24576 && dcode[0].size() <= 24576) ? "PASSED" : "FAILED");
    if (codeD.size() >= 24576 || dcode[0].size() > 24576) fail = true;

    // batch N = 1, 2, 4, 8, 16: cold, cold repeat, warm, MSIZE
    std::vector<int> Ns = {1, 2, 4, 8, 16};
    long long GD_c[5], GD_w[5], MSD[5];
    const long long coldSurcharge = (long long)NDATA * 2500;
    for (int ni = 0; ni < 5; ++ni) {
        int N = Ns[ni]; std::vector<uint8_t> cd; for (int r = 0; r < N; ++r) imgWords(0, cd);
        GD_c[ni] = runCold(codeD, cd, pr, w0);
        long long r2 = runCold(codeD, cd, pr, w0);
        if (GD_c[ni] != r2) { printf("[CHECK 4] N=%d repeat MISMATCH\n", N); fail = true; }
        GD_w[ni] = runWarm(codeD, cd, pr, w0);
        runWarm(codeDm, cd, pr, MSD[ni]);
        long long expMS = (((long long)PREDS + N * 32 + 31) / 32) * 32;
        bool g2 = (GD_c[ni] - GD_w[ni] == coldSurcharge), g3 = (MSD[ni] == expMS);
        printf("[N=%2d] cold/warm = %lld/%lld | cold-warm %lld (expected %d x 2,500 = %lld) %s | MSIZE %lld (expected %lld) %s | repeat %s\n",
               N, GD_c[ni], GD_w[ni], GD_c[ni] - GD_w[ni], NDATA, coldSurcharge, g2 ? "OK" : "FAILED", MSD[ni], expMS, g3 ? "OK" : "FAILED", GD_c[ni] == r2 ? "identical" : "DIFFERENT");
        if (!g2 || !g3) fail = true;
    }
    printf("[CHECK 2] cold-warm == data contracts x 2,500 at every batch size: %s\n", fail ? "see above" : "PASSED");
    printf("[CHECK 3] MSIZE == expected at every batch size: %s\n", fail ? "see above" : "PASSED");
    printf("[CHECK 4] repeat runs identical: %s\n", fail ? "see above" : "PASSED");
    long long D[5]; for (int i = 0; i < 5; ++i) D[i] = GD_w[i] - memgas(MSD[i]);
    long long m01 = D[1] - D[0], m12 = (D[2] - D[1]) / 2, m23 = (D[3] - D[2]) / 4, m34 = (D[4] - D[3]) / 8;
    bool lin = (m01 == m12 && m12 == m23 && m23 == m34);
    printf("[CHECK 6] marginal per image (memory-stripped): %lld %lld %lld %lld -> %s\n", m01, m12, m23, m34, lin ? "EXACTLY CONSTANT" : "FAILED");
    if (!lin) fail = true;

    // components of the cold single-image run
    long long copyWords = 0; for (int d = 0; d < NDATA; ++d) copyWords += (dlen[d] + 31) / 32;
    const long long readCold = (long long)NDATA * 2600 + 3 * copyWords;      // account access (cold) + copy cost
    const long long readWarm = (long long)NDATA * 100 + 3 * copyWords;
    long long mem1 = memgas(MSD[0]);
    long long rest = GD_c[0] - readCold - mem1;                                 // compute + loop + calldata + loader pushes
    const long long CAP = 16777216;
    printf("\n================ CODE-AS-STORAGE WEIGHTS, MATRIX-LEVEL INSTRUCTION (EXTCODECOPY loader, one XMATMUL per layer) ================\n");
    printf("  single image, cold: total %lld = weight read %lld (%d cold account accesses x 2,600 + %lld copied words x 3) + memory %lld (MSIZE %lld) + the rest %lld\n", GD_c[0], readCold, NDATA, copyWords, mem1, MSD[0], rest);
    printf("  single image, warm: total %lld (weight read %lld)\n", GD_w[0], readWarm);
    printf("  weight-read share of the cold total: %.2f%%\n", 100.0 * readCold / GD_c[0]);
    {   // the three products and the two conversion loops, from the gas schedule and the instruction counts of the generator
        const long long x1 = 270 + (long long)H1 * (5 + 9 * ((C1 + 7) / 8)), x2 = 270 + (long long)H2 * (5 + 9 * ((C2 + 7) / 8)), x3 = 270 + 10LL * (5 + 9 * ((C3 + 7) / 8));
        printf("  XMATMUL charges (gas schedule): layer 1 %lld + layer 2 %lld + layer 3 %lld = %lld | the remaining %lld of the marginal cost are the standard instructions (conversion between the layers, argmax, loop, copies)\n", x1, x2, x3, x1 + x2 + x3, m01 - (x1 + x2 + x3));
    }
    if (!fashion) {
        const double S = 956662.0, N8 = 737107.0, N16 = 390823.0, mS = 427813.0, mN8 = 220748.0, mN16 = 223141.0;
        printf("  MNIST anchors, cold single image, weights as code: Path S 956,662 (mnist_swar_codecopy) | Path N 737,107 (mnist_codecopy) | Path N16 390,823 (mnist_codecopy16)\n");
        printf("  MNIST anchors, marginal per image: Path S 427,813 | Path N 220,748 | Path N16 223,141\n");
        printf("  cold single-image ratios: Path S / Path M = %.2fx | Path N / Path M = %.2fx | Path N16 / Path M = %.2fx\n", S / GD_c[0], N8 / GD_c[0], N16 / GD_c[0]);
        printf("  marginal ratios: Path S / Path M = %.2fx | Path N / Path M = %.2fx | Path N16 / Path M = %.2fx\n", mS / m01, mN8 / m01, mN16 / m01);
    }
    printf("  EIP-7825 cap %lld: single image %s (%.1f%% of the cap) | batch of 16 cold %lld %s\n", CAP, GD_c[0] < CAP ? "FITS in one transaction" : "does NOT fit", 100.0 * GD_c[0] / CAP, GD_c[4], GD_c[4] < CAP ? "fits" : "does not fit");
    printf("  marginal per image %lld | code %zu B | memory map compact (data at %d..%d, scratch to %d)\n", m01, codeD.size(), W1M, DATA_END, PREDS);
    // deployment, from the gas schedule (not measured): code deposit 200 gas per byte + 32,000 per creation
    long long depBytes = 0; for (int d = 0; d < NDATA; ++d) depBytes += (long long)dcode[d].size();
    long long depCode = 200 * depBytes + 32000LL * NDATA;
    long long depSlots = (long long)matWords * 22100;   // SSTORE of a fresh slot in a cold access: 20,000 + 2,100
    printf("  deployment (gas schedule, not measured): %d data contracts, %lld bytes x 200 + %d x 32,000 = %lld | SLOAD layout of the same words: %d x 22,100 = %lld\n", NDATA, depBytes, NDATA, depCode, matWords, depSlots);
    if (fail) printf("\n*** AT LEAST ONE CHECK FAILED -> numbers are UNRELIABLE, do NOT record ***\n");
    else printf("\n*** ALL CHECKS PASSED -> numbers are valid ***\n");
    if (std::getenv("NET_TIMING")) {   // execution time, see net_timing.hpp; off by default
        std::vector<uint8_t> cds[17]; for (int N : {1, 2, 4, 8, 16}) for (int r = 0; r < N; ++r) imgWords(0, cds[N]);
        netTiming(fashion ? "M (Fashion-MNIST)" : "M", m01, [&](int N) { run(codeD, cds[N], pr, w0); });
    }
    vm->destroy(vm); dlclose(h); return fail ? 1 : 0;
#endif
}
