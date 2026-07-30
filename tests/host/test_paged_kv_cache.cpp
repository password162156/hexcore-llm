// tests/host/test_paged_kv_cache.cpp
//
// Pure host test (no CUDA toolkit required). Covers the allocator
// logic in hexcore/host/paged_kv_cache.hpp: basic grow/shrink,
// running out of physical blocks, double-free / use-after-free
// protection, prefix-cache block sharing via refcounting, and the
// exported DeviceBlockTable layout that the GPU kernel consumes.

#include "hexcore/host/paged_kv_cache.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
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

void expect_throws(const std::string& msg, const std::function<void()>& fn) {
    g_checks++;
    try {
        fn();
        g_failures++;
        std::fprintf(stderr, "FAIL: %s -- expected an exception, none thrown\n", msg.c_str());
    } catch (const std::exception&) {
        // expected
    }
}

KVCacheConfig make_config() {
    KVCacheConfig cfg;
    cfg.precision = KVPrecision::INT4;
    cfg.head_dim = 128;
    cfg.group_size = 32;
    cfg.num_layers = 2;
    cfg.num_kv_heads = 4;
    cfg.block_size = 16; // 16 tokens per block
    return cfg;
}

} // namespace

int main() {
    // --- basic grow: 1 token needs 1 block (block_size=16) ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/4);
        cache.begin_sequence(/*seq_id=*/1);
        expect(cache.grow_sequence(1, 1), "grow to 1 token succeeds");
        expect(cache.blocks_for(1).size() == 1, "1 token -> 1 block");
        expect(cache.num_free_blocks() == 3, "3 blocks remain free");

        // growing to exactly block_size still fits in 1 block
        expect(cache.grow_sequence(1, 16), "grow to 16 tokens succeeds");
        expect(cache.blocks_for(1).size() == 1, "16 tokens -> still 1 block");

        // one more token spills into a second block
        expect(cache.grow_sequence(1, 17), "grow to 17 tokens succeeds");
        expect(cache.blocks_for(1).size() == 2, "17 tokens -> 2 blocks");
        expect(cache.num_free_blocks() == 2, "2 blocks remain free");
    }

    // --- running out of physical blocks: grow_sequence returns false,
    //     doesn't partially allocate ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/1);
        cache.begin_sequence(1);
        cache.begin_sequence(2);
        expect(cache.grow_sequence(1, 1), "seq 1 takes the only free block");
        expect(!cache.grow_sequence(2, 1), "seq 2 fails: no free blocks left");
        expect(cache.blocks_for(2).empty(), "seq 2 got nothing (no partial allocation)");
        expect(cache.num_free_blocks() == 0, "0 free blocks");
    }

    // --- truncate returns blocks to the free list ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/4);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 33); // 3 blocks (16+16+1)
        expect(cache.blocks_for(1).size() == 3, "33 tokens -> 3 blocks");
        cache.truncate_sequence(1, 1); // shrink back to 1 block
        expect(cache.blocks_for(1).size() == 1, "truncate to 1 token -> 1 block");
        expect(cache.num_free_blocks() == 3, "2 blocks returned to free list");
    }

    // --- end_sequence frees everything ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/4);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 20);
        expect(cache.num_free_blocks() == 2, "2 blocks used");
        cache.end_sequence(1);
        expect(cache.num_free_blocks() == 4, "all blocks returned after end_sequence");
        expect(!cache.has_sequence(1), "sequence forgotten after end_sequence");
    }

    // --- prefix-cache sharing: two sequences share a block via refcount ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/4);
        cache.begin_sequence(1);
        cache.grow_sequence(1, 16); // seq 1 owns 1 block
        BlockId shared = cache.blocks_for(1)[0];
        expect(cache.refcount(shared) == 1, "fresh block has refcount 1");

        cache.begin_sequence(2);
        cache.share_block(2, shared);
        expect(cache.refcount(shared) == 2, "refcount bumps to 2 after sharing");
        expect(cache.num_free_blocks() == 3, "shared block doesn't consume a new physical block");

        // ending seq 1 must NOT free the block while seq 2 still references it
        cache.end_sequence(1);
        expect(cache.refcount(shared) == 1, "refcount drops to 1, block still alive");
        expect(cache.num_free_blocks() == 3, "block still not free (seq 2 holds it)");

        cache.end_sequence(2);
        expect(cache.refcount(shared) == 0, "refcount drops to 0 after last owner ends");
        expect(cache.num_free_blocks() == 4, "block finally returned to free list");
    }

    // --- misuse protection ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/2);
        expect_throws("grow_sequence on unknown seq throws",
                       [&] { cache.grow_sequence(99, 1); });
        expect_throws("begin_sequence twice throws", [&] {
            cache.begin_sequence(1);
            cache.begin_sequence(1);
        });
        expect_throws("share_block with a never-allocated block_id throws", [&] {
            cache.begin_sequence(2);
            cache.share_block(2, 0); // block 0 was never allocated -> refcount 0
        });
    }

    // --- export_block_table layout matches hexcore::cuda::DeviceBlockTable expectations ---
    {
        PagedKVCache cache(make_config(), /*num_phys_blocks=*/8);
        cache.begin_sequence(10);
        cache.begin_sequence(20);
        cache.grow_sequence(10, 40);  // 3 blocks
        cache.grow_sequence(20, 16);  // 1 block

        auto table = cache.export_block_table({10, 20});
        expect(table.num_seqs == 2, "num_seqs == 2");
        expect(table.max_logical_blocks_per_seq == 3, "max_logical_blocks_per_seq == 3 (seq 10's count)");
        expect(table.block_ids.size() == 6, "block_ids flattened to num_seqs * max_blocks = 6");

        // seq_idx 0 (seq 10): 3 real blocks, all != -1
        for (int i = 0; i < 3; ++i) {
            expect(table.block_ids[0 * 3 + i] != -1, "seq 10 slot " + std::to_string(i) + " populated");
        }
        // seq_idx 1 (seq 20): 1 real block, then 2 padding slots = -1
        expect(table.block_ids[1 * 3 + 0] != -1, "seq 20 slot 0 populated");
        expect(table.block_ids[1 * 3 + 1] == -1, "seq 20 slot 1 is padding (-1)");
        expect(table.block_ids[1 * 3 + 2] == -1, "seq 20 slot 2 is padding (-1)");

        expect(table.seq_num_tokens[0] == 40, "seq 10 num_tokens == 40");
        expect(table.seq_num_tokens[1] == 16, "seq 20 num_tokens == 16");
    }

    if (g_failures == 0) {
        std::printf("OK: %d checks passed\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "%d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
}
