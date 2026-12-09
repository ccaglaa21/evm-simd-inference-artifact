// net_timing.hpp: execution time of a network contract, switched on with NET_TIMING=1 in the environment.
//
// The contract is called with batches of 1, 2, 4, 8 and 16 images (warm data contracts) and each batch size is
// timed with the method of gram_views.cpp: after one call that sizes the repetition, every sample repeats the call
// until it lasts at least 10 ms, and the time of a batch size is the median of at least seven samples that
// together last at least one second. The marginal time per image is (time of 16 images - time of 1 image) / 15.
// The bytecode analysis, the call setup and the weight read are the same in both calls and cancel in the
// difference, so the marginal time is the counterpart in time of the marginal gas per image.
// Without NET_TIMING the programs print nothing of this, and their gas outputs are unchanged.
#ifndef NET_TIMING_HPP
#define NET_TIMING_HPP
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

template <class Once> static double netMedian(Once once, const char* path, int n) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now(); once(); auto t1 = clk::now();
    double est = std::chrono::duration<double>(t1 - t0).count(); if (est <= 0) est = 1e-7;
    long long Rp = (long long)std::ceil(0.010 / est); if (Rp < 1) Rp = 1; if (Rp > 20000) Rp = 20000;
    std::vector<double> S; double tot = 0;
    while (true) { auto a = clk::now(); for (long long i = 0; i < Rp; ++i) once(); auto b = clk::now();
        double dt = std::chrono::duration<double>(b - a).count(); S.push_back(dt / Rp); tot += dt; size_t k = S.size();
        if (k >= 3 && ((k >= 7 && tot >= 1.0) || k >= 31 || tot >= 60.0)) break; }
    std::sort(S.begin(), S.end()); const double med = S[S.size() / 2];
    double mu = 0; for (double x : S) mu += x; mu /= S.size(); double sd = 0; for (double x : S) sd += (x - mu) * (x - mu); sd = std::sqrt(sd / S.size());
    std::printf("  [Path %s, %2d images] med=%.7f s  min=%.7f  max=%.7f  CV=%.1f%%  (samples=%zu, inner-reps=%lld)\n", path, n, med, S.front(), S.back(), 100.0 * sd / mu, S.size(), Rp);
    return med;
}

// call(N) executes one call of the contract with a batch of N images (the call data is prepared by the caller)
template <class Call> static void netTiming(const char* path, long long marginalGas, Call call) {
    static const int Ns[5] = {1, 2, 4, 8, 16}; double t[5];
    std::printf("\nTIME OF THE NETWORK CONTRACT (NET_TIMING is set): one call with a batch of N images, warm data contracts\n");
    for (int i = 0; i < 5; ++i) t[i] = netMedian([&]() { call(Ns[i]); }, path, Ns[i]);
    const double marg = (t[4] - t[0]) / 15.0;
    std::printf("NETTIME | path %s | ms of one call at N = 1, 2, 4, 8, 16 | %.5f | %.5f | %.5f | %.5f | %.5f | marginal ms per image | %.6f | marginal gas per image | %lld | ns per gas | %.4f\n",
                path, 1e3 * t[0], 1e3 * t[1], 1e3 * t[2], 1e3 * t[3], 1e3 * t[4], 1e3 * marg, marginalGas, 1e9 * marg / (double)marginalGas);
}
#endif
