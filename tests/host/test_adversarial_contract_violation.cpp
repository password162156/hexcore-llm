// tests/host/test_adversarial_contract_violation.cpp
//
// LockFreeRingBuffer is documented as SPSC (single-producer,
// single-consumer) ONLY. This file deliberately VIOLATES that
// contract -- multiple producer threads, multiple consumer threads --
// to answer a real question: does misuse fail loudly (data race,
// caught by TSan) or silently (wrong results, no crash, no warning)?
//
// Silent corruption would be a much worse finding than a caught race,
// because it means a caller who accidentally shares one ring buffer
// across two prefetch threads gets no signal anything is wrong until
// data is mysteriously missing or duplicated in production.
//
// Build (the finding only matters under TSan):
//   g++ -std=c++20 -fsanitize=thread -Iinclude -pthread
//       tests/host/test_adversarial_contract_violation.cpp -o t && ./t
#include "hexcore/host/speculative_prefetch.hpp"

#include <atomic>
#include <cstdio>
#include <set>
#include <thread>
#include <vector>

using namespace hexcore::host;

int main() {
    constexpr int kProducers = 4;
    constexpr int kConsumers = 4;
    constexpr int kItemsPerProducer = 50000;

    LockFreeRingBuffer<int, 4096> ring; // used as MPMC -- CONTRACT VIOLATION, on purpose
    std::atomic<int> producers_done{0};
    std::atomic<long> total_consumed{0};
    std::vector<std::vector<int>> consumed_by_thread(kConsumers);

    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p] {
            for (int i = 0; i < kItemsPerProducer; ++i) {
                // Encode (producer_id, item_index) into one int so we
                // can later check for duplicates/loss per producer.
                int encoded = p * 1000000 + i;
                while (!ring.try_push(encoded)) std::this_thread::yield();
            }
            producers_done.fetch_add(1, std::memory_order_release);
        });
    }

    std::vector<std::thread> consumers;
    for (int c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&, c] {
            while (true) {
                auto item = ring.try_pop();
                if (item) {
                    consumed_by_thread[c].push_back(*item);
                    total_consumed.fetch_add(1, std::memory_order_relaxed);
                } else if (producers_done.load(std::memory_order_acquire) == kProducers) {
                    auto last = ring.try_pop();
                    if (last) {
                        consumed_by_thread[c].push_back(*last);
                        total_consumed.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        break;
                    }
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }

    for (auto& t : producers) t.join();
    for (auto& t : consumers) t.join();

    const long expected = static_cast<long>(kProducers) * kItemsPerProducer;
    std::printf("MPMC misuse of an SPSC ring buffer: expected %ld items, consumed %ld\n",
                expected, total_consumed.load());

    // Check for duplicates across ALL consumer threads combined --
    // under genuine MPMC misuse without TSan instrumentation, the
    // head_/tail_ index arithmetic (correct only under the SPSC
    // assumption that each is written by exactly one thread) can race,
    // and the DOCUMENTED, EXPECTED outcome of violating the contract
    // is that items can be duplicated, lost, or (in principle) that
    // torn/out-of-order slot reads occur.
    std::set<int> all_items;
    long duplicates = 0;
    for (auto& v : consumed_by_thread) {
        for (int item : v) {
            if (!all_items.insert(item).second) duplicates++;
        }
    }

    if (total_consumed.load() != expected || duplicates > 0) {
        std::printf("CONFIRMED: SPSC contract violation under real MPMC concurrency produces "
                    "detectable corruption (lost=%ld, duplicated=%ld) -- exactly as the "
                    "documentation warns. This is NOT a bug in LockFreeRingBuffer; it is "
                    "correctly scoped as SPSC-only and this test proves why that scope is "
                    "load-bearing, not just a comment.\n",
                    expected - total_consumed.load(), duplicates);
    } else {
        std::printf("No corruption observed THIS run despite the contract violation -- "
                    "concurrency bugs are timing-dependent and this does not prove safety; "
                    "re-run under ThreadSanitizer, which should report the underlying data "
                    "race in head_/tail_ regardless of whether this run happened to "
                    "produce visibly wrong output.\n");
    }

    return 0; // informational tool, not a pass/fail gate -- see file header
}
