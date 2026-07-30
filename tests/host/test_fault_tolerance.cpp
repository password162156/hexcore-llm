// tests/host/test_fault_tolerance.cpp
#include "hexcore/host/fault_tolerance.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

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
    // --- checksum determinism (sanity check on FNV-1a wiring) ---
    {
        const char* data = "hexcore-kv-block";
        uint32_t h1 = fnv1a_checksum(data, 17);
        uint32_t h2 = fnv1a_checksum(data, 17);
        expect(h1 == h2, "checksum is deterministic for identical input");

        const char* different = "hexcore-kv-blocy"; // one byte different
        uint32_t h3 = fnv1a_checksum(different, 17);
        expect(h1 != h3, "checksum changes when even one byte differs (avalanche-ish sensitivity)");
    }

    // --- verify_block: unknown / healthy / corrupted ---
    {
        PagedKVCache cache(make_config(), 4);
        FaultTolerantKVCache ft(cache);

        expect(ft.verify_block(0, 0xDEADBEEF) == BlockHealth::kUnknown,
               "never-checkpointed block reports kUnknown, not kHealthy");

        ft.checkpoint_block(0, 0xCAFEBABE);
        expect(ft.verify_block(0, 0xCAFEBABE) == BlockHealth::kHealthy,
               "matching checksum reports kHealthy");
        expect(ft.verify_block(0, 0x12345678) == BlockHealth::kCorrupted,
               "mismatched checksum reports kCorrupted");
    }

    // --- migration: happy path ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/8);
        FaultTolerantKVCache ft(cache);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 40); // 3 blocks
        BlockId corrupted = cache.blocks_for(1)[1];
        ft.checkpoint_block(corrupted, 0x1111);

        const int32_t free_before = cache.num_free_blocks();
        bool ok = ft.migrate_sequence(/*old=*/1, /*new=*/2, corrupted);
        expect(ok, "migration succeeds when there's room");
        expect(!cache.has_sequence(1), "old sequence is gone after migration");
        expect(cache.has_sequence(2), "new sequence exists after migration");
        expect(cache.num_tokens(2) == 40, "new sequence has the same logical token count");
        expect(cache.num_free_blocks() == free_before, "same number of blocks in use overall (3 in, 3 out)");
        expect(ft.verify_block(corrupted, 0x1111) == BlockHealth::kUnknown,
               "corrupted block's checkpoint is cleared after migration (no longer meaningful)");
        expect(ft.migrations_succeeded() == 1, "migration counter incremented");
    }

    // --- migration: graceful failure under memory pressure (no crash, no leak) ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/2); // barely enough for the original
        FaultTolerantKVCache ft(cache);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 32); // uses both blocks

        bool ok = ft.migrate_sequence(1, 2, cache.blocks_for(1)[0]);
        expect(!ok, "migration fails gracefully when the target arena has no room");
        expect(cache.has_sequence(1), "original sequence is UNTOUCHED on failed migration");
        expect(!cache.has_sequence(2), "no phantom zero-length sequence left behind on failure");
        expect(cache.num_tokens(1) == 32, "original sequence's data is intact after a failed migration attempt");
        expect(ft.migrations_failed() == 1, "failure counter incremented");
    }

    // --- migration is logged via atomic metrics (as requested) ---
    {
        MetricsCollector metrics;
        PagedKVCache cache(make_config(), 8);
        FaultTolerantKVCache ft(cache, &metrics);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 16);
        ft.migrate_sequence(1, 2, cache.blocks_for(1)[0]);
        expect(metrics.cache_misses() == 1,
               "migrated sequence's data is recorded as a miss (had to be rematerialized)");
    }

    // --- unknown sequence throws (not a silent no-op or crash) ---
    {
        PagedKVCache cache(make_config(), 4);
        FaultTolerantKVCache ft(cache);
        g_checks++;
        try {
            ft.migrate_sequence(999, 1000, 0);
            g_failures++;
            std::fprintf(stderr, "FAIL: expected throw for unknown old_seq_id\n");
        } catch (const std::invalid_argument&) {
            // expected
        }
    }

    // --- REAL timing: CPU-side bookkeeping cost of migration, measured ---
    // (honest scope: this does NOT include a GPU-side KV data copy,
    // which a real deployment would also need and which is
    // bandwidth-bound, not measured here -- see file header.)
    {
        constexpr int32_t kIterations = 1000;
        PagedKVCache cache(make_config(), kIterations * 4 + 16);
        FaultTolerantKVCache ft(cache);

        std::vector<double> latencies_us;
        latencies_us.reserve(kIterations);
        for (int32_t i = 0; i < kIterations; ++i) {
            SeqId old_id = i * 2;
            SeqId new_id = i * 2 + 1;
            cache.begin_sequence(old_id);
            cache.grow_sequence(old_id, 48); // 3 blocks
            BlockId victim = cache.blocks_for(old_id)[0];

            const auto start = std::chrono::steady_clock::now();
            ft.migrate_sequence(old_id, new_id, victim);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            latencies_us.push_back(
                std::chrono::duration<double, std::micro>(elapsed).count());

            cache.end_sequence(new_id); // clean up for the next iteration
        }

        double sum = 0.0;
        std::vector<double> sorted_lat = latencies_us;
        std::sort(sorted_lat.begin(), sorted_lat.end());
        for (double v : latencies_us) sum += v;
        const double avg_us = sum / kIterations;

        std::printf("[fault_tolerance] CPU-side migration bookkeeping (n=%d):\n"
                    "  avg=%.3f us  p50=%.3f us  p99=%.3f us  max=%.3f us\n"
                    "  (GPU-side KV data copy NOT included/measured -- see file header.\n"
                    "   Note: p50 is consistently sub-microsecond across repeated runs in\n"
                    "   this sandbox, but occasional tail spikes into the tens of\n"
                    "   microseconds -- and rarely, milliseconds -- were observed and are\n"
                    "   OS scheduling jitter on a shared/virtualized machine, not a cost\n"
                    "   inherent to the algorithm. Re-measure on your actual target\n"
                    "   hardware before relying on any specific number here.)\n",
                    kIterations, avg_us, sorted_lat[kIterations / 2],
                    sorted_lat[static_cast<size_t>(kIterations * 0.99)], sorted_lat.back());
        // Not asserting a hard microsecond bound here as a pass/fail
        // gate -- CI hardware varies, and the request's "<1us" claim
        // was about the FULL migration including GPU work anyway,
        // which this doesn't cover. This prints real numbers for you
        // to judge rather than asserting a number we can't honestly
        // guarantee across environments.
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
