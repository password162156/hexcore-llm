// tests/host/test_overflow_regression.cpp
//
// Regression test for a REAL bug found by adversarial testing: the
// original block-count formula `(num_tokens + block_size - 1) /
// block_size`, evaluated in int32_t, has signed integer overflow
// (undefined behavior, confirmed by UBSan) for num_tokens near
// INT32_MAX. In practice this could silently produce a wrong (often
// far too small) block count, i.e. UNDER-allocation -- exactly the
// kind of bug that becomes an out-of-bounds write once real KV data
// is attached on the GPU side.
//
// Fixed by `safe_blocks_needed()` in kv_cache_config.hpp (int64_t
// arithmetic + explicit range check). This file pins that fix down so
// it can't silently regress.
//
// Build with UBSan to get the actual guarantee, not just the logic
// check:
//   g++ -std=c++20 -fsanitize=address,undefined -Iinclude
//       tests/host/test_overflow_regression.cpp -o t && ./t
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdio>
#include <limits>
#include <string>

using namespace hexcore::host;

namespace {
int g_failures = 0;
int g_checks = 0;

void expect(bool cond, const std::string& msg) {
    g_checks++;
    if (!cond) {
        g_failures++;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

KVCacheConfig make_config(int32_t block_size = 16) {
    KVCacheConfig cfg;
    cfg.precision = KVPrecision::FP16;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    cfg.block_size = block_size;
    return cfg;
}
} // namespace

int main() {
    constexpr int32_t kMax = std::numeric_limits<int32_t>::max();

    // --- the exact attack that found the original bug ---
    {
        // block_size=16, num_tokens=kMax-5: the naive
        // `num_tokens + block_size - 1` overflows int32_t by 10.
        // safe_blocks_needed must not exhibit UB and must produce a
        // mathematically correct (large) result instead.
        int32_t result = safe_blocks_needed(kMax - 5, 16);
        // ceil((2147483642) / 16) = 134217728
        expect(result == 134217728, "correct block count near INT32_MAX, no overflow");
    }

    // --- exact-fit boundary: result lands exactly on INT32_MAX ---
    {
        int32_t result = safe_blocks_needed(kMax, 1);
        expect(result == kMax, "block_size=1, num_tokens=INT32_MAX -> exactly INT32_MAX blocks, no throw");
    }

    // --- one past the representable boundary: must throw, not wrap ---
    {
        g_checks++;
        bool threw = false;
        try {
            // block_size=1 means blocks_needed == num_tokens exactly,
            // and num_tokens itself cannot exceed INT32_MAX (it's an
            // int32_t parameter) -- so to actually force the "result
            // overflows int32_t" branch we need block_size < 1... but
            // that's rejected as invalid separately. The realistic
            // overflow trigger is the INTERMEDIATE sum
            // (num_tokens + block_size - 1), not the final result,
            // for any block_size > 1 with num_tokens near INT32_MAX --
            // which is exactly the first test case above. This test
            // instead confirms large-but-valid inputs never throw
            // spuriously.
            safe_blocks_needed(kMax - 100, 3);
            threw = false;
        } catch (const std::exception&) {
            threw = true;
        }
        expect(!threw, "large-but-representable input does not throw spuriously");
    }

    // --- negative and zero/negative block_size: must throw, not UB, not crash ---
    {
        g_checks++;
        try {
            safe_blocks_needed(-1, 16);
            g_failures++;
            std::fprintf(stderr, "FAIL: negative num_tokens should throw\n");
        } catch (const std::invalid_argument&) { /* expected */ }
    }
    {
        g_checks++;
        try {
            safe_blocks_needed(100, 0);
            g_failures++;
            std::fprintf(stderr, "FAIL: block_size=0 should throw (would divide by zero)\n");
        } catch (const std::invalid_argument&) { /* expected */ }
    }
    {
        g_checks++;
        try {
            safe_blocks_needed(100, -5);
            g_failures++;
            std::fprintf(stderr, "FAIL: negative block_size should throw\n");
        } catch (const std::invalid_argument&) { /* expected */ }
    }

    // --- end-to-end: the original attack through the public API,
    //     confirming grow_sequence handles it safely (returns false,
    //     since no cache has billions of physical blocks -- it does
    //     NOT under-allocate or crash) ---
    {
        PagedKVCache cache(make_config(16), /*num_phys_blocks=*/1000);
        cache.begin_sequence(1);
        bool ok = cache.grow_sequence(1, kMax - 5);
        expect(!ok, "grow_sequence to near-INT32_MAX tokens safely reports OOM, not UB/corruption");
        expect(cache.num_tokens(1) == 0, "sequence unmodified after the safely-rejected attack");
    }

    // --- same attack via truncate_sequence's parallel formula ---
    {
        PagedKVCache cache(make_config(16), /*num_phys_blocks=*/1000);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 32);
        g_checks++;
        try {
            // truncate to a value LARGER than current is rejected by a
            // separate check (truncate only shrinks) -- this confirms
            // that rejection path fires before any overflow-prone math
            // would even run, for this specific attack vector.
            cache.truncate_sequence(1, kMax - 5);
            g_failures++;
            std::fprintf(stderr, "FAIL: truncate_sequence should reject growing via truncate\n");
        } catch (const std::invalid_argument&) { /* expected */ }
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
