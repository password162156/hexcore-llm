// tests/host/test_speculative_prefetch.cpp
//
// Two kinds of tests here:
//   1. REAL concurrent producer/consumer test of LockFreeRingBuffer,
//      using actual std::thread. Build with -fsanitize=thread to get
//      a genuine data-race check (see the build command in this
//      file's header comment) -- this is what actually backs the
//      "lock-free, race-free" claim, not just single-threaded logic
//      tests.
//   2. Single-threaded behavior tests of SpeculativeAllocator (hit
//      rate, rollback, OOM handling) -- this class is NOT thread-safe
//      by design (see speculative_prefetch.hpp), so these are
//      correctness tests of its sequential logic, not concurrency
//      tests.
//
// Build (race-free correctness, recommended):
//   g++ -std=c++20 -Wall -Wextra -fsanitize=thread -Iinclude -pthread
//       tests/host/test_speculative_prefetch.cpp -o t && ./t
#include "hexcore/host/speculative_prefetch.hpp"

#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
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

// --- Test 1: real concurrent SPSC correctness -----------------------
// One producer thread pushes N sequential integers; one consumer
// thread pops them. We verify EVERY item arrives, IN ORDER, exactly
// once -- the property a correct SPSC ring buffer must guarantee even
// under real concurrent execution (not just when run single-threaded).
void test_concurrent_spsc_correctness() {
    constexpr int kItems = 2'000'000; // enough iterations to make a
                                       // missed acquire/release pairing
                                       // show up as a real observed bug,
                                       // not just a theoretical one
    LockFreeRingBuffer<int, 1024> ring;
    std::atomic<bool> producer_done{false};
    std::vector<int> consumed;
    consumed.reserve(kItems);

    std::thread producer([&] {
        for (int i = 0; i < kItems; ++i) {
            while (!ring.try_push(i)) {
                std::this_thread::yield(); // ring full: back off, don't spin-corrupt
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&] {
        while (true) {
            auto item = ring.try_pop();
            if (item) {
                consumed.push_back(*item);
            } else if (producer_done.load(std::memory_order_acquire) &&
                       ring.size_approx() == 0) {
                // Producer finished AND ring drained -- but re-check
                // try_pop once more in case of a final race, then stop.
                auto last = ring.try_pop();
                if (last) consumed.push_back(*last);
                break;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();

    g_checks++;
    if (static_cast<int>(consumed.size()) != kItems) {
        g_failures++;
        std::fprintf(stderr, "FAIL: expected %d items consumed, got %zu (lost or duplicated data)\n",
                     kItems, consumed.size());
    } else {
        bool in_order = true;
        for (int i = 0; i < kItems; ++i) {
            if (consumed[static_cast<size_t>(i)] != i) { in_order = false; break; }
        }
        expect(in_order, "all items arrived exactly once, in FIFO order, under real concurrency");
    }
}

// --- Test 2: ring buffer respects capacity (never silently corrupts) ---
void test_ring_buffer_backpressure() {
    LockFreeRingBuffer<int, 4> ring; // capacity 4, but only 3 usable slots
                                      // (one slot always kept empty to
                                      // distinguish full from empty)
    int pushed = 0;
    while (ring.try_push(pushed)) ++pushed;
    expect(pushed == 3, "ring of capacity 4 accepts exactly 3 items before signaling full");

    auto popped = ring.try_pop();
    expect(popped.has_value() && *popped == 0, "pop returns items in FIFO order");
    expect(ring.try_push(99), "after popping one, one more push succeeds");
}

// --- Test 3: GrowthPredictor converges toward observed pattern ------
void test_growth_predictor() {
    GrowthPredictor p;
    expect(p.predicted_next_delta() == 1, "prior assumes +1 token/step before any observation");
    for (int i = 0; i < 50; ++i) p.observe(3); // sequence consistently grows by 3/step
    expect(p.predicted_next_delta() == 3, "converges to the observed steady-state delta");
}

// --- Test 4: SpeculativeAllocator hit path is a true no-op allocation ---
void test_speculative_hit_path() {
    PagedKVCache cache(make_config(), /*num_phys_blocks=*/8);
    SpeculativeAllocator<> alloc(cache);
    cache.begin_sequence(1);
    cache.grow_sequence(1, 15); // 1 block, room for 1 more token before spilling

    alloc.speculate(1); // predicts +1 -> 16, still fits in current block -> no prefetch needed
    expect(alloc.speculated_blocks() == 0, "no speculation needed: prediction fits in existing block");

    // Now push right to the boundary so the NEXT predicted token spills
    // into a new block, and speculate should prefetch it.
    cache.grow_sequence(1, 16);
    alloc.speculate(1); // predicts 17 -> needs a 2nd block -> should prefetch
    expect(alloc.speculated_blocks() == 1, "speculation prefetches the crossing block");
    expect(cache.blocks_for(1).size() == 2, "sequence already owns 2 blocks BEFORE grow_confirmed runs");

    bool ok = alloc.grow_confirmed(1, 17); // matches the prediction exactly
    expect(ok, "grow_confirmed succeeds");
    expect(alloc.confirmed_hits() == 1, "prediction was correct -> counted as a hit (O(1) path)");
    expect(alloc.confirmed_misses() == 0, "no real allocation needed on the confirmed path");
}

// --- Test 5: misprediction rolls back correctly (O(1), no leaks) ----
void test_misprediction_rollback() {
    PagedKVCache cache(make_config(), /*num_phys_blocks=*/8);
    SpeculativeAllocator<> alloc(cache);
    cache.begin_sequence(1);
    cache.grow_sequence(1, 16); // fills exactly 1 block

    alloc.speculate(1); // predicts +1 -> 17 -> prefetches a 2nd block
    expect(cache.blocks_for(1).size() == 2, "speculative block allocated");
    expect(cache.num_free_blocks() == 6, "6 of 8 blocks free (2 used by seq 1)");

    // Sequence actually ends at 16 tokens (e.g. hit EOS) -- the
    // speculative 2nd block was wasted. Roll it back.
    alloc.rollback(1, /*actual_final_tokens=*/16);
    expect(cache.blocks_for(1).size() == 1, "rollback released the mispredicted block");
    expect(cache.num_free_blocks() == 7, "block returned to the free pool");
    expect(alloc.mispredicted() == 1, "misprediction counter incremented");
}

// --- Test 6: speculation never forces an OOM; skips gracefully ------
void test_speculation_respects_oom() {
    PagedKVCache cache(make_config(), /*num_phys_blocks=*/1);
    SpeculativeAllocator<> alloc(cache);
    cache.begin_sequence(1);
    cache.begin_sequence(2);
    cache.grow_sequence(1, 16); // consumes the only block

    alloc.speculate(2); // seq 2 needs a block to grow into, but none free
    expect(alloc.speculation_skipped() == 1, "speculation skipped rather than forcing OOM");
    expect(cache.blocks_for(2).empty(), "seq 2 got nothing (no partial/forced allocation)");

    // The real (non-speculative) path still works via the normal
    // false-return-on-OOM contract -- speculation failing doesn't
    // break the underlying allocator's own safety guarantees.
    expect(!alloc.grow_confirmed(2, 1), "grow_confirmed correctly reports OOM (returns false)");
}

int main() {
    test_concurrent_spsc_correctness();
    test_ring_buffer_backpressure();
    test_growth_predictor();
    test_speculative_hit_path();
    test_misprediction_rollback();
    test_speculation_respects_oom();

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
