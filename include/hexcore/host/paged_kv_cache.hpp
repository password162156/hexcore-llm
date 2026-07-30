// hexcore/host/paged_kv_cache.hpp
//
// CPU-side block allocator for HexCore's paged KV-cache. This owns
// *logical* bookkeeping only (which physical block IDs are free, which
// sequence owns which blocks, refcounts for prefix-cache sharing). It
// does not itself call cudaMalloc / own device memory -- the caller is
// expected to allocate one flat device buffer of
// `config.bytes_per_block() * num_phys_blocks` bytes (this repo has no
// CUDA toolkit available to compile/link cudaMalloc calls against in
// this environment; see the integration note at the bottom of this
// file for exactly what the caller needs to do on a real CUDA machine).
//
// The `export_block_table()` method produces flattened arrays in
// EXACTLY the layout `hexcore::cuda::DeviceBlockTable` expects
// (see include/hexcore/cuda/paged_attention_kernel.cuh):
//   block_ids:       [num_seqs * max_logical_blocks_per_seq], row-major
//   seq_num_tokens:  [num_seqs]
// so they can be memcpy'd to device as-is.
#pragma once

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/metrics.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace hexcore::host {

using SeqId = int64_t;
using BlockId = int32_t;

// Flattened, upload-ready block table. Field names/layout match
// hexcore::cuda::DeviceBlockTable exactly.
struct DeviceBlockTable {
    std::vector<int32_t> block_ids;       // [num_seqs * max_logical_blocks_per_seq]
    std::vector<int32_t> seq_num_tokens;  // [num_seqs]
    int32_t max_logical_blocks_per_seq = 0;
    int32_t num_seqs = 0;
};

class PagedKVCache {
public:
    // `metrics`, if non-null, must outlive this PagedKVCache. Passing
    // nullptr (the default) disables all instrumentation with zero
    // overhead beyond a single null check per call -- attaching a
    // MetricsCollector is opt-in, not mandatory.
    PagedKVCache(KVCacheConfig config, int32_t num_phys_blocks, MetricsCollector* metrics = nullptr)
        : config_(std::move(config)), num_phys_blocks_(num_phys_blocks), metrics_(metrics) {
        config_.validate();
        if (num_phys_blocks_ <= 0) {
            throw std::invalid_argument("num_phys_blocks must be positive");
        }
        free_blocks_.reserve(num_phys_blocks_);
        // Push in descending order so allocate_block() pops low IDs
        // first -- keeps the physical arena compact/low-address-first,
        // which is a friendlier access pattern for profiling and makes
        // test output deterministic.
        for (int32_t i = num_phys_blocks_ - 1; i >= 0; --i) {
            free_blocks_.push_back(i);
        }
        refcount_.assign(num_phys_blocks_, 0);
        if (metrics_) metrics_->set_active_block_count(0);
    }

    const KVCacheConfig& config() const { return config_; }
    int32_t num_phys_blocks() const { return num_phys_blocks_; }
    int32_t num_free_blocks() const { return static_cast<int32_t>(free_blocks_.size()); }
    MetricsCollector* metrics() const noexcept { return metrics_; }

    // Registers a new sequence with zero tokens / zero blocks. Throws
    // if seq_id already exists.
    void begin_sequence(SeqId seq_id) {
        if (seq_blocks_.count(seq_id)) {
            throw std::invalid_argument("sequence already exists");
        }
        seq_blocks_[seq_id] = {};
        seq_num_tokens_[seq_id] = 0;
    }

    // noexcept status-code variant of begin_sequence. Never throws.
    HexcoreStatus try_begin_sequence(SeqId seq_id) noexcept {
        if (seq_blocks_.count(seq_id)) return HexcoreStatus::kSequenceAlreadyExists;
        try {
            begin_sequence(seq_id);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    bool has_sequence(SeqId seq_id) const { return seq_blocks_.count(seq_id) != 0; }

    // Grows a sequence to `new_num_tokens`, allocating whatever
    // additional physical blocks are needed. Safe to call repeatedly
    // as decode progresses (typical usage: +1 token per decode step).
    // Returns false (and allocates nothing) if there are not enough
    // free physical blocks -- caller should trigger eviction/preemption
    // in that case rather than treating it as a hard error. This is
    // the "safe" (non-throwing-on-OOM) path; see grow_sequence_or_throw
    // below if you'd rather get a HexcoreOOMException instead of a bool.
    bool grow_sequence(SeqId seq_id, int32_t new_num_tokens) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence; call begin_sequence first");
        }
        const int32_t old_num_tokens = seq_num_tokens_.at(seq_id);
        if (new_num_tokens < old_num_tokens) {
            throw std::invalid_argument("grow_sequence: new_num_tokens must not decrease "
                                         "(use truncate_sequence to shrink)");
        }
        std::vector<BlockId>& blocks = it->second;
        // safe_blocks_needed (not raw (x + block_size - 1) / block_size)
        // -- see its doc comment for the adversarial-input overflow bug
        // this specifically fixes.
        const int32_t needed_blocks = safe_blocks_needed(new_num_tokens, config_.block_size);
        const int32_t blocks_to_alloc = needed_blocks - static_cast<int32_t>(blocks.size());

        if (blocks_to_alloc > num_free_blocks()) {
            return false; // caller should evict/preempt and retry
        }
        if (blocks_to_alloc > 0) {
            const auto alloc_start = std::chrono::steady_clock::now();
            for (int32_t i = 0; i < blocks_to_alloc; ++i) {
                blocks.push_back(allocate_block());
            }
            if (metrics_) {
                metrics_->record_allocation_latency(std::chrono::steady_clock::now() - alloc_start);
                // A fresh physical allocation is, by definition, KV data
                // that had to be materialized rather than reused from an
                // already-resident block -- record it as a cache miss.
                // (share_block(), below, is the corresponding hit path.)
                metrics_->record_cache_miss();
            }
        }
        seq_num_tokens_[seq_id] = new_num_tokens;
        return true;
    }

    // Same as grow_sequence, but throws HexcoreOOMException instead of
    // returning false when there aren't enough free physical blocks.
    // Use this at call sites where running out of KV-cache space is a
    // genuine error to propagate/log rather than a routine
    // "preempt and retry" signal the caller already handles.
    void grow_sequence_or_throw(SeqId seq_id, int32_t new_num_tokens) {
        if (!grow_sequence(seq_id, new_num_tokens)) {
            throw HexcoreOOMException(
                "grow_sequence: only " + std::to_string(num_free_blocks()) +
                " free block(s) available; cannot grow sequence " + std::to_string(seq_id) +
                " to " + std::to_string(new_num_tokens) + " tokens");
        }
    }

    // noexcept status-code variant of grow_sequence, for callers that
    // cannot use exceptions. Never throws.
    HexcoreStatus try_grow_sequence(SeqId seq_id, int32_t new_num_tokens) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            if (new_num_tokens < seq_num_tokens_.at(seq_id)) {
                return HexcoreStatus::kInvalidArgument;
            }
            return grow_sequence(seq_id, new_num_tokens) ? HexcoreStatus::kOk
                                                           : HexcoreStatus::kOutOfMemory;
        } catch (...) {
            // Defense in depth: has_sequence() already checked existence
            // above, so this should be unreachable, but a noexcept method
            // must never let an exception escape regardless.
            return HexcoreStatus::kUnknownError;
        }
    }

    // Shrinks a sequence's logical length. Any physical blocks that are
    // no longer needed (their refcount reaches zero after release) are
    // returned to the free list.
    void truncate_sequence(SeqId seq_id, int32_t new_num_tokens) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence");
        }
        const int32_t old_num_tokens = seq_num_tokens_.at(seq_id);
        if (new_num_tokens > old_num_tokens) {
            throw std::invalid_argument("truncate_sequence: new_num_tokens must not increase");
        }
        std::vector<BlockId>& blocks = it->second;
        const int32_t keep_blocks =
            (new_num_tokens == 0) ? 0 : safe_blocks_needed(new_num_tokens, config_.block_size);
        while (static_cast<int32_t>(blocks.size()) > keep_blocks) {
            release_block(blocks.back());
            blocks.pop_back();
        }
        seq_num_tokens_[seq_id] = new_num_tokens;
    }

    // noexcept status-code variant of truncate_sequence. Never throws.
    HexcoreStatus try_truncate_sequence(SeqId seq_id, int32_t new_num_tokens) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            if (new_num_tokens > seq_num_tokens_.at(seq_id)) {
                return HexcoreStatus::kInvalidArgument;
            }
            truncate_sequence(seq_id, new_num_tokens);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Frees every block owned by seq_id and forgets the sequence.
    void end_sequence(SeqId seq_id) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence");
        }
        for (BlockId b : it->second) release_block(b);
        seq_blocks_.erase(it);
        seq_num_tokens_.erase(seq_id);
    }

    // noexcept status-code variant of end_sequence. Never throws.
    HexcoreStatus try_end_sequence(SeqId seq_id) noexcept {
        if (!has_sequence(seq_id)) return HexcoreStatus::kUnknownSequence;
        try {
            end_sequence(seq_id);
            return HexcoreStatus::kOk;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Prefix-cache sharing: bump the refcount on a block another
    // sequence already owns, and attach it to seq_id's block list at
    // the given logical position (used when two sequences share a
    // common prompt prefix and HexCore wants to avoid recomputing /
    // reallocating those blocks). Caller is responsible for ensuring
    // seq_id's block list is contiguous (this only appends).
    //
    // Throws HexcoreInvalidBlockException (not std::invalid_argument)
    // for bad block_ids -- this is the "noto'g'ri block_id" case
    // callers should specifically be able to catch/branch on.
    void share_block(SeqId seq_id, BlockId block_id) {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("unknown sequence; call begin_sequence first");
        }
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            throw HexcoreInvalidBlockException(
                "share_block: block_id " + std::to_string(block_id) +
                " out of range [0, " + std::to_string(num_phys_blocks_) + ")");
        }
        if (refcount_[block_id] == 0) {
            throw HexcoreInvalidBlockException(
                "share_block: block " + std::to_string(block_id) +
                " is not currently allocated to anyone");
        }
        refcount_[block_id]++;
        it->second.push_back(block_id);
        // Reusing an already-resident block instead of allocating a new
        // one is exactly what a cache hit means for this allocator.
        if (metrics_) metrics_->record_cache_hit();
    }

    // noexcept status-code variant of share_block. Never throws.
    HexcoreStatus try_share_block(SeqId seq_id, BlockId block_id) noexcept {
        try {
            share_block(seq_id, block_id);
            return HexcoreStatus::kOk;
        } catch (const HexcoreException& e) {
            return e.status();
        } catch (const std::invalid_argument&) {
            return HexcoreStatus::kUnknownSequence;
        } catch (...) {
            return HexcoreStatus::kUnknownError;
        }
    }

    // Throws HexcoreInvalidBlockException for an out-of-range block_id.
    int32_t refcount(BlockId block_id) const {
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            throw HexcoreInvalidBlockException(
                "refcount: block_id " + std::to_string(block_id) +
                " out of range [0, " + std::to_string(num_phys_blocks_) + ")");
        }
        return refcount_[block_id];
    }

    // noexcept status-code variant of refcount. Never throws.
    Result<int32_t> try_refcount(BlockId block_id) const noexcept {
        if (block_id < 0 || block_id >= num_phys_blocks_) {
            return Result<int32_t>{HexcoreStatus::kInvalidBlockId, -1};
        }
        return Result<int32_t>{HexcoreStatus::kOk, refcount_[block_id]};
    }

    // Throws std::invalid_argument for an unknown seq_id -- NOT
    // std::out_of_range, unlike a naive std::unordered_map::at() call.
    // FOUND BY ADVERSARIAL TESTING: this and num_tokens() used to call
    // .at() directly, which throws std::out_of_range -- inconsistent
    // with every other method in this class (begin_sequence,
    // grow_sequence, truncate_sequence, end_sequence, share_block),
    // which all explicitly check and throw std::invalid_argument for
    // the same "unknown sequence" condition. A caller that catches
    // std::invalid_argument to handle "unknown sequence" uniformly
    // across this API would have silently missed this one -- fixed by
    // making the check (and exception type) consistent everywhere.
    const std::vector<BlockId>& blocks_for(SeqId seq_id) const {
        auto it = seq_blocks_.find(seq_id);
        if (it == seq_blocks_.end()) {
            throw std::invalid_argument("blocks_for: unknown sequence " + std::to_string(seq_id));
        }
        return it->second;
    }

    // Throws std::invalid_argument for an unknown seq_id (see blocks_for's
    // comment above -- same fix, same reasoning).
    int32_t num_tokens(SeqId seq_id) const {
        auto it = seq_num_tokens_.find(seq_id);
        if (it == seq_num_tokens_.end()) {
            throw std::invalid_argument("num_tokens: unknown sequence " + std::to_string(seq_id));
        }
        return it->second;
    }

    // Produces the flattened, GPU-upload-ready block table for a given
    // ordered list of sequences (the order becomes seq_idx on device,
    // e.g. the batch order used by the scheduler for this step).
    DeviceBlockTable export_block_table(const std::vector<SeqId>& seqs) const {
        int32_t max_blocks = 0;
        for (SeqId s : seqs) {
            max_blocks = std::max(max_blocks, static_cast<int32_t>(blocks_for(s).size()));
        }
        DeviceBlockTable table;
        table.num_seqs = static_cast<int32_t>(seqs.size());
        table.max_logical_blocks_per_seq = max_blocks;
        table.block_ids.assign(static_cast<size_t>(seqs.size()) * max_blocks, -1); // -1 = unused slot
        table.seq_num_tokens.resize(seqs.size());
        for (size_t si = 0; si < seqs.size(); ++si) {
            const auto& blocks = blocks_for(seqs[si]);
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                table.block_ids[si * max_blocks + bi] = blocks[bi];
            }
            table.seq_num_tokens[si] = num_tokens(seqs[si]);
        }
        return table;
    }

private:
    BlockId allocate_block() {
        if (free_blocks_.empty()) {
            // Should be unreachable in normal use (grow_sequence checks
            // num_free_blocks() before calling this), but this is the
            // actual point where "not enough memory" becomes concrete --
            // throw the typed OOM exception here too, as defense in
            // depth against any future caller that skips the check.
            throw HexcoreOOMException(
                "allocate_block: no free physical blocks remain (0/" +
                std::to_string(num_phys_blocks_) + " free)");
        }
        BlockId b = free_blocks_.back();
        free_blocks_.pop_back();
        refcount_[b] = 1;
        if (metrics_) metrics_->increment_active_blocks(1);
        return b;
    }

    void release_block(BlockId b) {
        if (refcount_[b] <= 0) {
            throw HexcoreInvalidBlockException(
                "release_block: double-free of block " + std::to_string(b));
        }
        if (--refcount_[b] == 0) {
            free_blocks_.push_back(b);
            if (metrics_) metrics_->increment_active_blocks(-1);
        }
    }

    KVCacheConfig config_;
    int32_t num_phys_blocks_;
    std::vector<BlockId> free_blocks_;
    std::vector<int32_t> refcount_;
    std::unordered_map<SeqId, std::vector<BlockId>> seq_blocks_;
    std::unordered_map<SeqId, int32_t> seq_num_tokens_;
    MetricsCollector* metrics_ = nullptr; // not owned; may be nullptr
};

} // namespace hexcore::host

// -----------------------------------------------------------------------
// INTEGRATION NOTE (do this on a machine with the CUDA toolkit installed
// -- not possible to verify in this sandbox, which has no nvcc/GPU):
//
//   hexcore::host::PagedKVCache cache(config, num_phys_blocks);
//   uint8_t* d_arena;
//   cudaMalloc(&d_arena, config.bytes_per_block() * num_phys_blocks);
//
//   // Every step:
//   auto table = cache.export_block_table(active_seq_ids);
//   int32_t* d_block_ids; int32_t* d_seq_num_tokens;
//   cudaMalloc(&d_block_ids, table.block_ids.size() * sizeof(int32_t));
//   cudaMalloc(&d_seq_num_tokens, table.seq_num_tokens.size() * sizeof(int32_t));
//   cudaMemcpyAsync(d_block_ids, table.block_ids.data(), ..., stream);
//   cudaMemcpyAsync(d_seq_num_tokens, table.seq_num_tokens.data(), ..., stream);
//
//   hexcore::cuda::DeviceBlockTable device_table{
//       d_block_ids, d_seq_num_tokens, table.max_logical_blocks_per_seq};
//   // ... plug device_table into PagedAttentionCommonParams::block_table
// -----------------------------------------------------------------------
