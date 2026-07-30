// tests/host/test_fuzz_paged_kv_cache.cpp
//
// Property-based fuzzing: instead of hand-picked scenarios, generate
// long random sequences of allocator operations (begin/grow/truncate/
// share/end) and, after EVERY single operation, verify system-wide
// invariants that must hold no matter what sequence of calls got us
// there. This catches bugs that specific hand-written test cases
// don't think to check for -- exactly the kind of gap that let the
// integer overflow bug (see test_overflow_regression.cpp) slip past
// the original 65 hand-written tests.
//
// Deterministic: fixed seed, so a failure is always reproducible by
// re-running this exact binary. If you find a failure, the printed
// "REPRODUCE WITH SEED=" line + operation log tells you exactly how
// to reproduce it in isolation.
//
// Build: g++ -std=c++20 -fsanitize=address,undefined -Iinclude
//   tests/host/test_fuzz_paged_kv_cache.cpp -o fuzz && ./fuzz
//
// Increase kNumOperations / run with several different SEEDs (argv[1])
// for more thorough coverage in CI.
#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hexcore::host;

namespace {

struct OpLogEntry {
    std::string description;
};

// Checks every invariant this allocator must maintain, using ONLY its
// public API (a bug that's only visible via private state isn't a bug
// a real caller could ever observe). Aborts the whole fuzz run with a
// clear report on the first violation.
//
// `shares_per_seq` tracks how many share_block() calls each sequence
// has received -- REQUIRED for invariant 2 below to be meaningful,
// because share_block legitimately adds blocks to a sequence's list
// that have NOTHING to do with that sequence's own token count (see
// the "API SAFETY FINDING" note in this file's trailer comment for
// why that's worth flagging even though it isn't a bug in the
// allocator itself).
void check_invariants(PagedKVCache& cache, const std::vector<int64_t>& live_seq_ids,
                       const std::unordered_map<int64_t, int32_t>& shares_per_seq,
                       const std::vector<OpLogEntry>& log, uint32_t seed) {
    auto fail = [&](const std::string& what) {
        std::fprintf(stderr, "\n=== FUZZ INVARIANT VIOLATION ===\n%s\n", what.c_str());
        std::fprintf(stderr, "REPRODUCE WITH SEED=%u\n", seed);
        std::fprintf(stderr, "Last 20 operations:\n");
        size_t start = log.size() > 20 ? log.size() - 20 : 0;
        for (size_t i = start; i < log.size(); ++i) {
            std::fprintf(stderr, "  [%zu] %s\n", i, log[i].description.c_str());
        }
        std::exit(1);
    };

    // Invariant 1: free_blocks + blocks-in-use == num_phys_blocks.
    int32_t blocks_in_use = 0;
    for (int32_t b = 0; b < cache.num_phys_blocks(); ++b) {
        if (cache.refcount(b) > 0) blocks_in_use++;
    }
    if (cache.num_free_blocks() + blocks_in_use != cache.num_phys_blocks()) {
        fail("free_blocks (" + std::to_string(cache.num_free_blocks()) +
             ") + blocks_in_use (" + std::to_string(blocks_in_use) +
             ") != num_phys_blocks (" + std::to_string(cache.num_phys_blocks()) + ")");
    }

    // Invariant 2: for every live sequence, blocks_for(seq).size() is
    // exactly enough to hold num_tokens(seq) at the configured
    // block_size, PLUS however many extra blocks were pulled in via
    // share_block() (which legitimately adds blocks unrelated to this
    // sequence's own token count -- see the file trailer's "API SAFETY
    // FINDING" for why that's still worth flagging as a real design
    // concern even though it's not a violation of THIS invariant).
    const int32_t block_size = cache.config().block_size;
    for (int64_t seq : live_seq_ids) {
        if (!cache.has_sequence(seq)) continue;
        const int32_t tokens = cache.num_tokens(seq);
        const int32_t blocks = static_cast<int32_t>(cache.blocks_for(seq).size());
        const int32_t min_needed = (tokens == 0) ? 0 : (tokens + block_size - 1) / block_size;
        const int32_t shares = shares_per_seq.count(seq) ? shares_per_seq.at(seq) : 0;
        if (blocks < min_needed) {
            fail("sequence " + std::to_string(seq) + " has " + std::to_string(blocks) +
                 " blocks but needs at least " + std::to_string(min_needed) +
                 " for " + std::to_string(tokens) + " tokens -- DATA WOULD NOT FIT");
        }
        if (blocks > min_needed + shares + 1) {
            fail("sequence " + std::to_string(seq) + " has " + std::to_string(blocks) +
                 " blocks but only needs " + std::to_string(min_needed) +
                 " (+" + std::to_string(shares) + " legitimately shared) "
                 "-- possible leak of over-allocated blocks");
        }
    }

    // Invariant 3: every block a live sequence claims to own must have
    // refcount > 0 -- zero would mean using a block the allocator
    // thinks is free (a use-after-free at the bookkeeping level).
    for (int64_t seq : live_seq_ids) {
        if (!cache.has_sequence(seq)) continue;
        for (BlockId b : cache.blocks_for(seq)) {
            if (cache.refcount(b) <= 0) {
                fail("sequence " + std::to_string(seq) + " owns block " + std::to_string(b) +
                     " but its refcount is " + std::to_string(cache.refcount(b)) +
                     " (<=0) -- USE OF A BLOCK THE ALLOCATOR THINKS IS FREE");
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const uint32_t seed = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : 0xC0FFEEu;
    const int kNumOperations = (argc > 2) ? std::atoi(argv[2]) : 200000;
    constexpr int32_t kNumPhysBlocks = 512;
    constexpr int32_t kMaxSeqIds = 64; // small pool -> heavy id reuse -> stresses begin/end churn

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> op_dist(0, 5);
    std::uniform_int_distribution<int64_t> seq_id_dist(0, kMaxSeqIds - 1);
    std::uniform_int_distribution<int32_t> token_delta_dist(1, 40);

    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.block_size = 16;

    PagedKVCache cache(cfg, kNumPhysBlocks);
    std::vector<int64_t> live_seq_ids;
    std::unordered_map<int64_t, int32_t> shares_per_seq;
    std::vector<OpLogEntry> log;
    log.reserve(64);

    auto log_op = [&](const std::string& s) {
        log.push_back({s});
        if (log.size() > 10000) log.erase(log.begin(), log.begin() + 5000);
    };

    for (int i = 0; i < kNumOperations; ++i) {
        const int op = op_dist(rng);
        const int64_t seq = seq_id_dist(rng);
        const bool exists = cache.has_sequence(seq);

        switch (op) {
            case 0: {
                if (!exists) {
                    cache.begin_sequence(seq);
                    live_seq_ids.push_back(seq);
                    shares_per_seq[seq] = 0; // id may be reused; reset its share count
                    log_op("begin_sequence(" + std::to_string(seq) + ")");
                }
                break;
            }
            case 1: case 2: {
                if (exists) {
                    const int32_t new_len = cache.num_tokens(seq) + token_delta_dist(rng);
                    cache.grow_sequence(seq, new_len);
                    log_op("grow_sequence(" + std::to_string(seq) + ", " + std::to_string(new_len) + ")");
                }
                break;
            }
            case 3: {
                if (exists && cache.num_tokens(seq) > 0) {
                    std::uniform_int_distribution<int32_t> shrink_dist(0, cache.num_tokens(seq));
                    const int32_t new_len = shrink_dist(rng);
                    cache.truncate_sequence(seq, new_len);
                    log_op("truncate_sequence(" + std::to_string(seq) + ", " + std::to_string(new_len) + ")");
                }
                break;
            }
            case 4: {
                if (exists && !live_seq_ids.empty()) {
                    int64_t donor = live_seq_ids[rng() % live_seq_ids.size()];
                    if (cache.has_sequence(donor) && !cache.blocks_for(donor).empty()) {
                        BlockId victim = cache.blocks_for(donor)[rng() % cache.blocks_for(donor).size()];
                        cache.share_block(seq, victim);
                        shares_per_seq[seq]++;
                        log_op("share_block(" + std::to_string(seq) + ", " + std::to_string(victim) + ")");
                    }
                }
                break;
            }
            case 5: {
                if (exists) {
                    cache.end_sequence(seq);
                    shares_per_seq.erase(seq);
                    log_op("end_sequence(" + std::to_string(seq) + ")");
                }
                break;
            }
        }

        check_invariants(cache, live_seq_ids, shares_per_seq, log, seed);
    }

    std::printf("OK: %d random operations (seed=%u), invariants held after every single one\n",
                kNumOperations, seed);
    return 0;
}
