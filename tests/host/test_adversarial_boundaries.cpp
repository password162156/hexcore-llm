// tests/host/test_adversarial_boundaries.cpp
//
// Consolidated boundary/adversarial-input regression tests from a
// deliberate bug-hunting pass. Each test documents what was attacked
// and why the result is correct (or was a bug that got fixed --
// search this file and kv_cache_config.hpp/fault_tolerance.hpp for
// "FOUND BY ADVERSARIAL TESTING" to see exactly what changed).
#include "hexcore/host/fault_tolerance.hpp"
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

template <typename Fn>
bool throws_std_exception(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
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
    // --- PagedKVCache constructor: adversarial num_phys_blocks ---
    expect(throws_std_exception([] { PagedKVCache(make_config(), 0); }),
           "num_phys_blocks=0 rejected");
    expect(throws_std_exception([] { PagedKVCache(make_config(), -1); }),
           "num_phys_blocks=-1 rejected");
    expect(throws_std_exception([] {
               PagedKVCache(make_config(), std::numeric_limits<int32_t>::min());
           }),
           "num_phys_blocks=INT32_MIN rejected (not UB, not a crash)");
    expect(throws_std_exception([] {
               KVCacheConfig bad = make_config();
               bad.block_size = -1;
               PagedKVCache(bad, 4);
           }),
           "block_size=-1 rejected");

    // --- signed integer overflow attacks on grow_sequence/truncate_sequence
    //     (regression for the real bug found this session; see
    //     test_overflow_regression.cpp for the focused version) ---
    {
        PagedKVCache cache(make_config(), 1000);
        cache.begin_sequence(1);
        constexpr int32_t kNearMax = std::numeric_limits<int32_t>::max() - 5;
        bool ok = cache.grow_sequence(1, kNearMax);
        expect(!ok, "grow_sequence(near-INT32_MAX) safely reports OOM, no UB");
        expect(cache.num_tokens(1) == 0, "sequence state unmodified after the rejected attack");
    }

    // --- FaultTolerantKVCache: old_seq_id == new_seq_id ---
    // FOUND BY ADVERSARIAL TESTING: this used to throw an unhelpful
    // "sequence already exists" (technically safe -- no corruption --
    // but confusing). Now throws a specific, actionable message.
    {
        PagedKVCache cache(make_config(), 8);
        FaultTolerantKVCache ft(cache);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 16);
        BlockId victim = cache.blocks_for(1)[0];

        bool threw_invalid_argument = false;
        std::string msg;
        try {
            ft.migrate_sequence(1, 1, victim);
        } catch (const std::invalid_argument& e) {
            threw_invalid_argument = true;
            msg = e.what();
        }
        expect(threw_invalid_argument, "migrate_sequence(old==new) throws invalid_argument");
        expect(msg.find("must differ") != std::string::npos,
               "error message specifically explains the old==new problem, not a generic message");
        expect(cache.has_sequence(1) && cache.num_tokens(1) == 16,
               "original sequence completely intact after the rejected same-id migration");
    }

    // --- FaultTolerantKVCache: repeated migrate attempts, checking no
    //     leak accumulates whether individual attempts succeed or fail ---
    {
        PagedKVCache cache(make_config(), 8);
        FaultTolerantKVCache ft(cache);
        SeqId current = 1;
        cache.begin_sequence(current);
        cache.grow_sequence(current, 32); // 2 blocks
        const int32_t free_before_all = cache.num_free_blocks();

        // Chain migrations: each successful migration makes the OLD id
        // disappear and a NEW id take its place -- correctly tracking
        // that (via `current`, not a fixed id) is exactly what a real
        // caller managing migration would have to do, and exactly what
        // an earlier, buggier version of this test got wrong (it kept
        // calling blocks_for(1) after sequence 1 no longer existed,
        // which threw std::out_of_range and crashed the whole test
        // binary via an uncaught exception -- a bug in the TEST, but
        // it's what led to finding the real inconsistency documented
        // in paged_kv_cache.hpp's blocks_for()/num_tokens() fix above).
        for (int i = 0; i < 50; ++i) {
            SeqId next = 1000 + i;
            bool ok = ft.migrate_sequence(current, next, cache.blocks_for(current)[0]);
            expect(ok, "migration " + std::to_string(i) + " succeeds (arena has room to cycle)");
            if (ok) current = next;
        }
        expect(cache.num_free_blocks() == free_before_all,
               "50 chained successful migrations leak no blocks");
        expect(cache.has_sequence(current) && !cache.has_sequence(1),
               "only the final migrated-to sequence exists; the original id is gone");
    }

    // --- and separately: confirm blocks_for()/num_tokens() throw the
    //     SAME exception type (std::invalid_argument) as the rest of
    //     the API for an unknown sequence, not std::out_of_range ---
    {
        PagedKVCache cache(make_config(), 4);
        bool threw_invalid_argument = false;
        try {
            cache.blocks_for(999);
        } catch (const std::invalid_argument&) {
            threw_invalid_argument = true;
        } catch (const std::out_of_range&) {
            threw_invalid_argument = false; // the bug this test guards against
        }
        expect(threw_invalid_argument,
               "blocks_for(unknown) throws std::invalid_argument, consistent with the rest of the API");

        threw_invalid_argument = false;
        try {
            cache.num_tokens(999);
        } catch (const std::invalid_argument&) {
            threw_invalid_argument = true;
        } catch (const std::out_of_range&) {
            threw_invalid_argument = false;
        }
        expect(threw_invalid_argument,
               "num_tokens(unknown) throws std::invalid_argument, consistent with the rest of the API");
    }

    // --- checksum collision: documented limitation, not a bug, but
    //     verify verify_block() correctly reports kHealthy for a
    //     collision (this IS the expected/documented false-negative
    //     behavior of any 32-bit non-cryptographic checksum -- the
    //     test exists to make sure nobody "fixes" verify_block() into
    //     doing something inconsistent with that documented tradeoff) ---
    {
        // Known FNV-1a collision pair, found during this session's
        // adversarial testing (see chat history / commit message):
        // "kv-block-payload-449599" and "kv-block-payload-612382" both
        // hash to 0x1db1f942.
        const char* a = "kv-block-payload-449599";
        const char* b = "kv-block-payload-612382";
        uint32_t ha = fnv1a_checksum(a, std::string(a).size());
        uint32_t hb = fnv1a_checksum(b, std::string(b).size());
        expect(ha == hb, "the known collision pair still collides (pins the checksum function's behavior)");

        PagedKVCache cache(make_config(), 4);
        FaultTolerantKVCache ft(cache);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 16);
        BlockId block = cache.blocks_for(1)[0];
        ft.checkpoint_block(block, ha); // checkpoint with input A's checksum
        // Verifying with input B's checksum (different real data, same
        // hash) INCORRECTLY reports healthy -- this is the documented,
        // expected false-negative, not something this test "catches" as
        // a bug. It exists so a future change to checksum handling
        // can't silently start claiming stronger guarantees than a
        // 32-bit checksum actually provides.
        expect(ft.verify_block(block, hb) == BlockHealth::kHealthy,
               "documented false-negative: a checksum collision is indistinguishable from health "
               "(this is expected for a 32-bit non-cryptographic checksum, not a bug)");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
