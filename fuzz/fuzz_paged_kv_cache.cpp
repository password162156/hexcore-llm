// fuzz/fuzz_paged_kv_cache.cpp
//
// libFuzzer harness for PagedKVCache: interprets the fuzzer-provided
// byte stream as a sequence of allocator operations (opcode + operands
// read directly from the input) and checks the same invariants as
// tests/host/test_fuzz_paged_kv_cache.cpp after every operation.
//
// This is a STRONGER testing technique than that file's random fuzzer:
// libFuzzer uses compiler-inserted coverage instrumentation to guide
// input generation toward NEW CODE PATHS (via genetic mutation of a
// corpus, not just re-rolling a fixed RNG distribution), so it can find
// sequences of operations a human wouldn't think to write and a
// uniform-random fuzzer might take far longer to stumble into.
//
// Requires clang (not g++) and its -fsanitize=fuzzer runtime.
//
// Build:
//   clang++-18 -std=c++20 -g -O1 -fsanitize=fuzzer,address,undefined \
//     -Iinclude fuzz/fuzz_paged_kv_cache.cpp -o fuzz_pkv
// Run:
//   mkdir -p corpus && ./fuzz_pkv -max_total_time=120 corpus/
// Reproduce a found crash:
//   ./fuzz_pkv crash-<hash>
#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hexcore::host;

namespace {

// Reads a little-endian value of type T from the fuzzer buffer,
// advancing `pos`. Returns 0 if not enough bytes remain (rather than
// reading out of bounds) -- the fuzz target must never crash on
// malformed/truncated input, only on a genuine bug in the code under
// test, or libFuzzer can't distinguish "found a real bug" from "ran
// off the end of a short input."
template <typename T>
T read_value(const uint8_t* data, size_t size, size_t& pos) {
    if (pos + sizeof(T) > size) {
        pos = size; // consume the rest; caller loop will stop
        return T{};
    }
    T v{};
    __builtin_memcpy(&v, data + pos, sizeof(T));
    pos += sizeof(T);
    return v;
}

void check_invariants(PagedKVCache& cache) {
    int32_t blocks_in_use = 0;
    for (int32_t b = 0; b < cache.num_phys_blocks(); ++b) {
        if (cache.refcount(b) > 0) blocks_in_use++;
    }
    if (cache.num_free_blocks() + blocks_in_use != cache.num_phys_blocks()) {
        std::fprintf(stderr, "INVARIANT VIOLATION: free(%d) + in_use(%d) != total(%d)\n",
                     cache.num_free_blocks(), blocks_in_use, cache.num_phys_blocks());
        std::abort(); // libFuzzer treats abort() as a crash to minimize + report
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 4) return 0; // need at least a config seed

    // Derive a small, bounded config from the first few input bytes so
    // libFuzzer can also explore different block_size/num_phys_blocks
    // combinations, not just operation sequences against one fixed config.
    size_t pos = 0;
    const uint8_t raw_block_size = read_value<uint8_t>(data, size, pos);
    const uint8_t raw_num_blocks = read_value<uint8_t>(data, size, pos);

    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 1;
    cfg.num_kv_heads = 1;
    // block_size must be positive; map the raw byte into [1, 64].
    cfg.block_size = static_cast<int32_t>(raw_block_size % 64) + 1;

    const int32_t num_phys_blocks = static_cast<int32_t>(raw_num_blocks % 64) + 1;

    PagedKVCache cache(cfg, num_phys_blocks);
    std::vector<int64_t> live_seq_ids;

    // Interpret the rest of the input as a stream of (opcode, operand)
    // pairs. Opcode space is deliberately small (mod 6) so short inputs
    // still produce varied operation sequences.
    while (pos < size) {
        const uint8_t opcode = read_value<uint8_t>(data, size, pos) % 6;
        const int64_t seq = read_value<uint8_t>(data, size, pos) % 16; // small ID space -> heavy reuse/collision
        const bool exists = cache.has_sequence(seq);

        switch (opcode) {
            case 0:
                if (!exists) {
                    cache.begin_sequence(seq);
                    live_seq_ids.push_back(seq);
                }
                break;
            case 1: case 2: {
                if (exists) {
                    const uint8_t delta = read_value<uint8_t>(data, size, pos);
                    const int32_t new_len = cache.num_tokens(seq) + (delta % 40) + 1;
                    cache.grow_sequence(seq, new_len); // ignore bool: OOM is expected/safe
                }
                break;
            }
            case 3: {
                if (exists && cache.num_tokens(seq) > 0) {
                    const uint8_t raw = read_value<uint8_t>(data, size, pos);
                    const int32_t new_len = raw % (cache.num_tokens(seq) + 1);
                    cache.truncate_sequence(seq, new_len);
                }
                break;
            }
            case 4: {
                if (exists && !live_seq_ids.empty()) {
                    const uint8_t idx = read_value<uint8_t>(data, size, pos);
                    int64_t donor = live_seq_ids[idx % live_seq_ids.size()];
                    if (cache.has_sequence(donor) && !cache.blocks_for(donor).empty()) {
                        const auto& donor_blocks = cache.blocks_for(donor);
                        const uint8_t bidx = read_value<uint8_t>(data, size, pos);
                        BlockId victim = donor_blocks[bidx % donor_blocks.size()];
                        cache.share_block(seq, victim);
                    }
                }
                break;
            }
            case 5:
                if (exists) cache.end_sequence(seq);
                break;
        }

        check_invariants(cache);
    }

    return 0;
}
