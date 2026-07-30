// benchmarks/host/bench_paged_kv_cache.cpp
//
// Real, runnable microbenchmark for hexcore::host::PagedKVCache. This
// measures allocator/scheduler-path overhead ONLY -- it says nothing
// about GPU attention kernel throughput (tokens/sec, which is what
// people usually mean by "LLM inference benchmark"). It answers a
// narrower but still real question: "how much CPU time does HexCore's
// block bookkeeping cost per scheduling step, at realistic serving
// scale?" -- relevant because in a real engine this runs on every
// decode step, on the CPU, off the GPU's critical path but still
// competing for scheduler-thread time.
//
// This file WAS compiled and run in the session that wrote it (see the
// numbers reported alongside it) -- unlike the GPU kernel benchmark
// harness in benchmarks/cuda/, which could not be, for lack of a GPU.
//
// Build: g++ -O3 -std=c++20 -Iinclude benchmarks/host/bench_paged_kv_cache.cpp -o bench
#include "hexcore/host/paged_kv_cache.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace hexcore::host;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

KVCacheConfig make_config() {
    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 32;    // roughly llama-7b-scale
    cfg.num_kv_heads = 8;
    cfg.block_size = 16;
    return cfg;
}

} // namespace

int main() {
    const KVCacheConfig cfg = make_config();
    cfg.validate();
    std::printf("Config: INT4, head_dim=128, group=32, 32 layers, 8 kv heads, block_size=16\n");
    std::printf("bytes_per_token_vector = %zu, bytes_per_block = %zu (%.2f MB)\n\n",
                cfg.bytes_per_token_vector(), cfg.bytes_per_block(),
                cfg.bytes_per_block() / (1024.0 * 1024.0));

    // --- Benchmark 1: decode-step throughput, i.e. grow_sequence(+1
    // token) across many concurrently-running sequences, which is
    // called once per sequence per decode step in a real serving loop. ---
    {
        constexpr int32_t kNumSeqs = 256;      // concurrent batch size
        constexpr int32_t kNumPhysBlocks = 1 << 16; // 65536 blocks, generously sized
        constexpr int32_t kDecodeSteps = 500;

        PagedKVCache cache(cfg, kNumPhysBlocks);
        for (int32_t s = 0; s < kNumSeqs; ++s) {
            cache.begin_sequence(s);
            cache.grow_sequence(s, 64); // simulate a 64-token prompt already ingested
        }

        auto start = Clock::now();
        int64_t total_grow_calls = 0;
        for (int32_t step = 0; step < kDecodeSteps; ++step) {
            for (int32_t s = 0; s < kNumSeqs; ++s) {
                const int32_t new_len = 64 + step + 1;
                cache.grow_sequence(s, new_len);
                total_grow_calls++;
            }
        }
        const double elapsed_ms = ms_since(start);
        std::printf("[decode-step growth] %ld grow_sequence() calls (%d seqs x %d steps) in %.2f ms\n",
                    static_cast<long>(total_grow_calls), kNumSeqs, kDecodeSteps, elapsed_ms);
        std::printf("  -> %.1f ns/call, %.0f calls/sec\n\n",
                    elapsed_ms * 1e6 / total_grow_calls,
                    total_grow_calls / (elapsed_ms / 1000.0));
    }

    // --- Benchmark 2: export_block_table() cost, called once per
    // scheduling step to build the flattened arrays uploaded to the GPU. ---
    {
        constexpr int32_t kNumSeqs = 256;
        constexpr int32_t kNumPhysBlocks = 1 << 16;
        constexpr int32_t kIterations = 2000;

        PagedKVCache cache(cfg, kNumPhysBlocks);
        std::vector<SeqId> seq_ids;
        std::mt19937 rng(42);
        std::uniform_int_distribution<int32_t> len_dist(16, 2048);
        for (int32_t s = 0; s < kNumSeqs; ++s) {
            cache.begin_sequence(s);
            cache.grow_sequence(s, len_dist(rng)); // varied sequence lengths, realistic mix
            seq_ids.push_back(s);
        }

        auto start = Clock::now();
        size_t sink = 0; // prevent the optimizer from eliding the call
        for (int32_t i = 0; i < kIterations; ++i) {
            auto table = cache.export_block_table(seq_ids);
            sink += table.block_ids.size();
        }
        const double elapsed_ms = ms_since(start);
        std::printf("[export_block_table] %d calls (256 seqs, varied length up to 2048 tok) in %.2f ms\n",
                    kIterations, elapsed_ms);
        std::printf("  -> %.2f us/call (sink=%zu, ignore)\n\n", elapsed_ms * 1000.0 / kIterations, sink);
    }

    // --- Benchmark 3: prefix-cache sharing overhead (share_block) at
    // scale -- relevant for high-cache-hit workloads (e.g. shared
    // system prompts across many concurrent requests). ---
    {
        constexpr int32_t kNumPhysBlocks = 1 << 14;
        constexpr int32_t kNumSharers = 5000;

        PagedKVCache cache(cfg, kNumPhysBlocks);
        cache.begin_sequence(0);
        cache.grow_sequence(0, 16); // one shared prefix block, owned by seq 0
        BlockId shared = cache.blocks_for(0)[0];

        auto start = Clock::now();
        for (int32_t s = 1; s <= kNumSharers; ++s) {
            cache.begin_sequence(s);
            cache.share_block(s, shared);
        }
        const double elapsed_ms = ms_since(start);
        std::printf("[prefix sharing] %d share_block() calls onto 1 hot block in %.2f ms\n",
                    kNumSharers, elapsed_ms);
        std::printf("  -> %.1f ns/call, final refcount=%d\n",
                    elapsed_ms * 1e6 / kNumSharers, cache.refcount(shared));
    }

    return 0;
}
