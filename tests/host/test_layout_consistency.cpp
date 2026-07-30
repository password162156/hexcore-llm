// tests/host/test_layout_consistency.cpp
//
// Pure host test (no CUDA toolkit required -- runs with any C++20
// compiler). Verifies hexcore::host::KVCacheConfig's byte-layout math
// against values derived BY HAND (not by calling the same code path),
// so a bug shared between the "production" formula and a copy-pasted
// "test" formula can't hide from this test.
//
// This is a *supplement* to, not a replacement for, the real
// cross-check against hexcore::cuda::bytes_per_token_vector -- see
// tests/cuda/test_layout_cross_check.cu, which requires nvcc/CUDA and
// could not be compiled or run in the sandbox this was written in.

#include "hexcore/host/kv_cache_config.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using hexcore::host::KVPrecision;

namespace {

int g_failures = 0;
int g_checks = 0;

void expect_eq(size_t actual, size_t expected, const std::string& msg) {
    g_checks++;
    if (actual != expected) {
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- expected %zu, got %zu\n",
                     msg.c_str(), expected, actual);
    }
}

void expect_throws(const std::string& msg, const std::function<void()>& fn) {
    g_checks++;
    try {
        fn();
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- expected an exception, none thrown\n", msg.c_str());
    } catch (const std::invalid_argument&) {
        // expected
    }
}

// Hand-derivation, independent of hexcore::host's implementation:
// for FP16, packed = head_dim * 2 bytes, rounded up to 16.
// no metadata. total = packed rounded up to 16 (already is).
size_t hand_bytes_fp16(int head_dim) {
    size_t raw = static_cast<size_t>(head_dim) * 2;
    return (raw + 15) / 16 * 16;
}

// For INT4: packed = head_dim * 4 bits = head_dim/2 bytes (head_dim
// assumed even in these tests), rounded to 16. metadata = (head_dim /
// group_size) groups * 2 floats * 4 bytes = groups * 8 bytes. total =
// round16(packed) + metadata, then round16 again.
size_t hand_bytes_int4(int head_dim, int group_size) {
    size_t packed_raw = (static_cast<size_t>(head_dim) * 4 + 7) / 8;
    size_t packed = (packed_raw + 15) / 16 * 16;
    size_t groups = static_cast<size_t>(head_dim) / group_size;
    size_t meta = groups * 8;
    size_t total = packed + meta;
    return (total + 15) / 16 * 16;
}

size_t hand_bytes_int2(int head_dim, int group_size) {
    size_t packed_raw = (static_cast<size_t>(head_dim) * 2 + 7) / 8;
    size_t packed = (packed_raw + 15) / 16 * 16;
    size_t groups = static_cast<size_t>(head_dim) / group_size;
    size_t meta = groups * 8;
    size_t total = packed + meta;
    return (total + 15) / 16 * 16;
}

} // namespace

int main() {
    using namespace hexcore::host;

    // --- FP16, several head_dims (including a non-multiple-of-8 one,
    // which is the case most likely to expose an off-by-one in the
    // 16-byte rounding) ---
    for (int hd : {32, 64, 96, 100, 128, 256}) {
        expect_eq(bytes_per_token_vector(KVPrecision::FP16, hd, 32),
                  hand_bytes_fp16(hd),
                  "FP16 head_dim=" + std::to_string(hd));
    }

    // --- INT4, group sizes 16 and 32, head_dims from real model shapes ---
    for (int hd : {64, 128, 256}) {
        for (int gs : {16, 32}) {
            if (hd % gs != 0) continue;
            expect_eq(bytes_per_token_vector(KVPrecision::INT4, hd, gs),
                      hand_bytes_int4(hd, gs),
                      "INT4 head_dim=" + std::to_string(hd) + " group_size=" + std::to_string(gs));
        }
    }

    // --- INT2 ---
    for (int hd : {64, 128}) {
        for (int gs : {16, 32}) {
            if (hd % gs != 0) continue;
            expect_eq(bytes_per_token_vector(KVPrecision::INT2, hd, gs),
                      hand_bytes_int2(hd, gs),
                      "INT2 head_dim=" + std::to_string(hd) + " group_size=" + std::to_string(gs));
        }
    }

    // --- validate_quant_layout should reject known-bad configs ---
    expect_throws("head_dim=0 rejected", [] { validate_quant_layout(KVPrecision::FP16, 0, 32); });
    expect_throws("negative head_dim rejected", [] { validate_quant_layout(KVPrecision::INT4, -8, 32); });
    expect_throws("group_size=0 rejected for INT4", [] { validate_quant_layout(KVPrecision::INT4, 128, 0); });
    expect_throws("group_size > max rejected", [] { validate_quant_layout(KVPrecision::INT4, 128, 64); });
    expect_throws("non-power-of-two group_size rejected", [] { validate_quant_layout(KVPrecision::INT4, 128, 24); });
    expect_throws("head_dim not divisible by group_size rejected",
                  [] { validate_quant_layout(KVPrecision::INT4, 100, 32); });
    // FP16 should NOT throw even with a "bad" group_size, since group_size is ignored for FP16.
    g_checks++;
    try {
        validate_quant_layout(KVPrecision::FP16, 100, 3);
    } catch (...) {
        g_failures++;
        std::fprintf(stderr, "FAIL: FP16 should ignore group_size and not throw\n");
    }

    // --- KVCacheConfig aggregate math: layer_head_stride / bytes_per_block ---
    {
        KVCacheConfig cfg;
        cfg.precision = KVPrecision::INT4;
        cfg.head_dim = 128;
        cfg.group_size = 32;
        cfg.num_layers = 2;
        cfg.num_kv_heads = 4;
        cfg.block_size = 16;
        cfg.validate();

        const size_t per_vec = cfg.bytes_per_token_vector();
        expect_eq(per_vec, hand_bytes_int4(128, 32), "KVCacheConfig per-vector INT4/128/32");
        expect_eq(cfg.layer_head_stride(), per_vec * 16, "layer_head_stride = per_vec * block_size");
        expect_eq(cfg.bytes_per_block(), per_vec * 16 * 2 * 4 * 2,
                   "bytes_per_block = per_vec * block_size * 2(K/V) * num_kv_heads * num_layers");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
