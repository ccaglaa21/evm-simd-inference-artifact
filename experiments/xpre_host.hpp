// xpre_host.hpp: a test host with a reference precompile for the matrix product.
//
// The precompile is the function evmone_xmatmul_precompile of the patched library (xprecompile.patch): the row
// kernel of XMATMUL behind a call interface, compiled with the same options as the instructions on every build.
// The host maps it to the address PRE_ADDR. A contract reaches it with STATICCALL, with the two views as one byte
// range of its memory ([view B][view A], view A at the first multiple of 32 bytes behind view B), and the
// result is returned in a buffer that the call copies back into the memory of the contract.
// The address counts as warm, as precompile addresses do (EIP-2929), so the call itself costs 100 gas. The gas
// of the precompile has the form of the XMATMUL charge,
//     PRE_CALL + entries * (PRE_ENTRY + PRE_GROUP * groups of eight elements),
// and its constants are derived from measured time by training/price_precompile.py with the rule of the paper.
// LIMIT. This host has no state, no journal and no snapshot, so its call path is shorter than that of a client.
// The measured time of a call is therefore a lower bound, which favours the precompile.
#ifndef XPRE_HOST_HPP
#define XPRE_HOST_HPP
#include <evmc/evmc.hpp>
#include <evmc/mocked_host.hpp>
#include <dlfcn.h>
#include <cstdint>
#include <cstring>
#include <vector>

static const long long PRE_CALL = 270, PRE_ENTRY = 5, PRE_GROUP = 9;   // the constants of XMATMUL; training/price_precompile.py recomputes the gas of Path P with the constants that it derives
typedef int64_t (*xpre_fn)(const uint8_t*, size_t, uint8_t*, size_t);
static xpre_fn XPRE = nullptr;
static bool xpreInit(void* lib) { XPRE = (xpre_fn)dlsym(lib, "evmone_xmatmul_precompile"); return XPRE != nullptr; }
static evmc::address preAddress() { evmc::address a{}; a.bytes[18] = 0x01; a.bytes[19] = 0x00; return a; }

struct PreHost : evmc::MockedHost {
    std::vector<uint8_t> buf;
    evmc_access_status access_account(const evmc::address& a) noexcept override {
        if (a == preAddress()) return EVMC_ACCESS_WARM;
        return evmc::MockedHost::access_account(a);
    }
    evmc::Result call(const evmc_message& msg) noexcept override {
        if (!(msg.recipient == preAddress())) return evmc::MockedHost::call(msg);
        if (msg.input_size < 32 || XPRE == nullptr) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        uint64_t rb, n, ra = 0; std::memcpy(&rb, msg.input_data, 8); std::memcpy(&n, msg.input_data + 8, 8);
        if (rb > 0x7fffffffULL || n > 0x7fffffffULL) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        buf.resize(32);                                   // the entry count is known only after the call; charge first from the headers
        uint64_t srb, scb; std::memcpy(&srb, msg.input_data + 16, 8); std::memcpy(&scb, msg.input_data + 24, 8);
        const unsigned __int128 extB = 32 + ((rb && n) ? ((unsigned __int128)(rb - 1) * srb + (unsigned __int128)(n - 1) * scb) * 2 + 2 : 0);
        if (extB > msg.input_size) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        const uint64_t offA = ((uint64_t)extB + 31) / 32 * 32;
        if (offA + 32 > msg.input_size) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        std::memcpy(&ra, msg.input_data + offA, 8);
        if (ra > 0x7fffffffULL) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        const int64_t charge = PRE_CALL + (int64_t)(ra * rb) * (PRE_ENTRY + PRE_GROUP * (int64_t)((n + 7) / 8));
        if (charge > msg.gas) return evmc::Result{EVMC_OUT_OF_GAS, 0, 0};
        buf.resize((size_t)(ra * rb) * 32);
        const int64_t e = XPRE(msg.input_data, msg.input_size, buf.data(), buf.size());
        if (e < 0) return evmc::Result{EVMC_PRECOMPILE_FAILURE, 0, 0};
        return evmc::Result{EVMC_SUCCESS, msg.gas - charge, 0, buf.data(), buf.size()};
    }
};
#endif
