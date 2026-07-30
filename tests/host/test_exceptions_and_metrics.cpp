// tests/host/test_exceptions_and_metrics.cpp
//
// Covers the additions from the "graceful degradation" pass:
//   - HexcoreOOMException / HexcoreInvalidBlockException are thrown
//     (not std::invalid_argument) for the specific failure modes they
//     name, and carry the right HexcoreStatus.
//   - grow_sequence_or_throw() throws on OOM instead of returning false.
//   - Every try_* method returns a status code and genuinely never
//     throws, including when the underlying condition (OOM, bad
//     block_id, unknown sequence) would make the throwing API throw.
//   - MetricsCollector, when attached to a PagedKVCache, actually gets
//     updated by real allocator operations (not just in isolation,
//     which test_metrics.cpp already covers).

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/metrics.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdio>
#include <functional>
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

template <typename ExceptionType>
void expect_throws_typed(const std::string& msg, const std::function<void()>& fn) {
    g_checks++;
    try {
        fn();
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- expected an exception, none thrown\n", msg.c_str());
    } catch (const ExceptionType&) {
        // expected
    } catch (const std::exception& e) {
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- threw wrong exception type: %s\n", msg.c_str(), e.what());
    }
}

KVCacheConfig make_config() {
    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.block_size = 16;
    return cfg;
}
} // namespace

int main() {
    // ============================================================
    // Part 1: typed exceptions
    // ============================================================

    // --- HexcoreOOMException, via grow_sequence_or_throw ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/1);
        cache.begin_sequence(1);
        cache.grow_sequence_or_throw(1, 1); // fits in the only block, should NOT throw
        expect(true, "grow_sequence_or_throw succeeds when there's room");

        expect_throws_typed<HexcoreOOMException>(
            "grow_sequence_or_throw throws HexcoreOOMException when out of blocks",
            [&] { cache.grow_sequence_or_throw(1, 100); });

        // Confirm it's specifically catchable as HexcoreOOMException,
        // and that .status() reports kOutOfMemory.
        g_checks++;
        try {
            cache.grow_sequence_or_throw(1, 999);
            g_failures++;
            std::fprintf(stderr, "FAIL: expected throw\n");
        } catch (const HexcoreOOMException& e) {
            if (e.status() != HexcoreStatus::kOutOfMemory) {
                g_failures++;
                std::fprintf(stderr, "FAIL: HexcoreOOMException.status() != kOutOfMemory\n");
            }
        }
    }

    // --- HexcoreInvalidBlockException, via share_block and refcount ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/4);
        cache.begin_sequence(1);
        cache.begin_sequence(2);

        expect_throws_typed<HexcoreInvalidBlockException>(
            "share_block with out-of-range block_id throws HexcoreInvalidBlockException",
            [&] { cache.share_block(2, 999); });

        expect_throws_typed<HexcoreInvalidBlockException>(
            "share_block with a never-allocated block_id throws HexcoreInvalidBlockException",
            [&] { cache.share_block(2, 0); });

        expect_throws_typed<HexcoreInvalidBlockException>(
            "refcount with out-of-range block_id throws HexcoreInvalidBlockException",
            [&] { cache.refcount(-1); });

        // Confirm HexcoreException base + status() works via this path too.
        g_checks++;
        try {
            cache.refcount(999);
            g_failures++;
        } catch (const HexcoreException& e) {
            if (e.status() != HexcoreStatus::kInvalidBlockId) {
                g_failures++;
                std::fprintf(stderr, "FAIL: HexcoreInvalidBlockException.status() != kInvalidBlockId\n");
            }
        }
    }

    // --- Both custom exceptions are still catchable as std::exception,
    //     so existing generic error-handling code doesn't break. ---
    {
        PagedKVCache cache(make_config(), 1);
        cache.begin_sequence(1);
        g_checks++;
        try {
            cache.grow_sequence_or_throw(1, 1000);
            g_failures++;
        } catch (const std::exception&) {
            // expected: HexcoreOOMException IS-A std::exception
        }
    }

    // ============================================================
    // Part 2: noexcept try_* status-code API never throws, and
    // reports the right status for each failure mode.
    // ============================================================
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/1);

        expect(cache.try_begin_sequence(1) == HexcoreStatus::kOk, "try_begin_sequence: ok");
        expect(cache.try_begin_sequence(1) == HexcoreStatus::kSequenceAlreadyExists,
               "try_begin_sequence: already exists");

        expect(cache.try_grow_sequence(999, 1) == HexcoreStatus::kUnknownSequence,
               "try_grow_sequence: unknown sequence");
        expect(cache.try_grow_sequence(1, 1) == HexcoreStatus::kOk,
               "try_grow_sequence: ok (fits in the 1 available block)");
        expect(cache.try_grow_sequence(1, 9999) == HexcoreStatus::kOutOfMemory,
               "try_grow_sequence: out of memory (status code, no exception)");
        expect(cache.try_grow_sequence(1, 0) == HexcoreStatus::kInvalidArgument,
               "try_grow_sequence: shrinking via grow is invalid argument");

        expect(cache.try_truncate_sequence(999, 0) == HexcoreStatus::kUnknownSequence,
               "try_truncate_sequence: unknown sequence");
        expect(cache.try_truncate_sequence(1, 0) == HexcoreStatus::kOk,
               "try_truncate_sequence: ok");

        auto rc = cache.try_refcount(-1);
        expect(!rc.ok(), "try_refcount: not ok for bad id");
        expect(rc.status == HexcoreStatus::kInvalidBlockId, "try_refcount: kInvalidBlockId status");
        expect(rc.value == -1, "try_refcount: sentinel value on failure");

        expect(cache.try_share_block(999, 0) == HexcoreStatus::kUnknownSequence,
               "try_share_block: unknown sequence");
        cache.try_begin_sequence(2);
        expect(cache.try_share_block(2, 999) == HexcoreStatus::kInvalidBlockId,
               "try_share_block: bad block id");

        expect(cache.try_end_sequence(999) == HexcoreStatus::kUnknownSequence,
               "try_end_sequence: unknown sequence");
        expect(cache.try_end_sequence(1) == HexcoreStatus::kOk, "try_end_sequence: ok");
        expect(cache.try_end_sequence(1) == HexcoreStatus::kUnknownSequence,
               "try_end_sequence: already ended -> unknown sequence");
    }

    // ============================================================
    // Part 3: MetricsCollector wired into a real PagedKVCache
    // ============================================================
    {
        MetricsCollector metrics;
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/8, &metrics);

        expect(cache.metrics() == &metrics, "metrics() returns the attached collector");
        expect(metrics.active_block_count() == 0, "starts at 0 active blocks");

        cache.begin_sequence(1);
        cache.grow_sequence(1, 16); // 1 fresh block -> 1 miss, 1 allocation latency sample

        expect(metrics.active_block_count() == 1, "1 active block after fresh allocation");
        expect(metrics.cache_misses() == 1, "fresh allocation recorded as a cache miss");
        expect(metrics.cache_hits() == 0, "no hits yet");
        expect(metrics.allocation_count() == 1, "1 allocation-latency sample recorded");

        BlockId shared = cache.blocks_for(1)[0];
        cache.begin_sequence(2);
        cache.share_block(2, shared); // reuse, not a fresh allocation -> hit

        expect(metrics.cache_hits() == 1, "share_block recorded as a cache hit");
        expect(metrics.active_block_count() == 1, "sharing doesn't increase active block count");
        {
            double hr = metrics.hit_rate();
            g_checks++;
            if (hr < 0.49 || hr > 0.51) { // 1 hit / (1 hit + 1 miss) = 0.5
                g_failures++;
                std::fprintf(stderr, "FAIL: hit_rate expected ~0.5, got %f\n", hr);
            }
        }

        cache.end_sequence(1); // shared block still held by seq 2
        expect(metrics.active_block_count() == 1, "block still active (seq 2 holds it)");
        cache.end_sequence(2);
        expect(metrics.active_block_count() == 0, "block freed once last owner ends");
    }

    // --- A PagedKVCache with no attached metrics still works exactly
    //     as before (metrics wiring is opt-in, zero-impact when absent). ---
    {
        PagedKVCache cache(make_config(), 4); // no metrics pointer
        cache.begin_sequence(1);
        expect(cache.grow_sequence(1, 16), "works fine with metrics_ == nullptr");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
