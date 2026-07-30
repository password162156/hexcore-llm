// hexcore/host/fault_tolerance.hpp
//
// Honest framing, same as elsewhere in this project: software cannot
// detect or fix a bit-flip AS IT HAPPENS -- there is no hook for that.
// What it CAN do is detect corruption the next time affected data is
// touched (by comparing a checksum computed now against one computed
// earlier), and then isolate/migrate the affected sequence so a single
// corrupted block doesn't take down the whole batch. That is what this
// file implements: DETECTION ON ACCESS + MIGRATION, not real-time
// interception of a hardware fault.
//
// "Less than 1 microsecond" was the requested bound for the
// context-switch. This file's migration path IS fast (it reuses the
// existing PagedKVCache begin/end/grow API, which the earlier
// benchmark showed does allocator operations in tens-to-low-hundreds
// of nanoseconds), but claiming a hard microsecond bound for the FULL
// migration -- including, in a real deployment, copying live KV data
// on the GPU to a new arena -- would be dishonest: that GPU-side copy
// is bandwidth-bound (proportional to how much KV data the sequence
// has accumulated) and was never measured here, since it needs a GPU.
// What's measured and reported below is the CPU-side bookkeeping cost
// only -- see test_fault_tolerance.cpp for real numbers.
#pragma once

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/metrics.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <atomic>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace hexcore::host {

// FNV-1a: chosen because it's fast, has no external dependency, and is
// good enough for corruption DETECTION (catching accidental bit flips)
// -- it is explicitly NOT a cryptographic hash and provides no
// protection against a deliberate adversary who can choose bits to
// flip to preserve the checksum. If HexCore ever needs to defend
// against adversarial memory tampering (as opposed to hardware faults),
// this needs a keyed MAC instead, which is a different design.
inline uint32_t fnv1a_checksum(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t hash = 0x811c9dc5u; // FNV offset basis
    for (size_t i = 0; i < len; ++i) {
        hash ^= bytes[i];
        hash *= 0x01000193u; // FNV prime
    }
    return hash;
}

enum class BlockHealth : int32_t {
    kHealthy = 0,
    kCorrupted = 1,
    kUnknown = 2, // never checksummed (e.g. block was just allocated, no checkpoint taken yet)
};

// Wraps a PagedKVCache with per-block canary/checksum tracking and a
// migration path. Composition, not inheritance -- this class does not
// change PagedKVCache's own contract at all; it's an optional layer on
// top, so existing code that uses PagedKVCache directly is unaffected.
class FaultTolerantKVCache {
public:
    explicit FaultTolerantKVCache(PagedKVCache& cache, MetricsCollector* metrics = nullptr)
        : cache_(cache), metrics_(metrics) {}

    // Records a checksum for a block's current logical metadata state
    // as the "known good" checkpoint. In a real deployment, the caller
    // would compute `checksum` from the ACTUAL KV byte content on the
    // GPU (e.g. via a lightweight per-block CRC kernel run
    // opportunistically, not on every access -- that would defeat the
    // point of avoiding HBM round-trips). This class only stores and
    // compares the resulting 32-bit values; it doesn't prescribe how
    // often or on what schedule you checksum real GPU data, which is a
    // real design decision this repo doesn't have enough deployment
    // information to make for you.
    void checkpoint_block(BlockId block_id, uint32_t checksum) {
        known_good_[block_id] = checksum;
    }

    // Compares a freshly-computed checksum against the last checkpoint.
    // Returns kUnknown if no checkpoint was ever taken for this block
    // (that is NOT the same as "healthy" -- callers should treat
    // kUnknown as "can't vouch for this", not silently pass it).
    BlockHealth verify_block(BlockId block_id, uint32_t current_checksum) const {
        auto it = known_good_.find(block_id);
        if (it == known_good_.end()) return BlockHealth::kUnknown;
        return (it->second == current_checksum) ? BlockHealth::kHealthy : BlockHealth::kCorrupted;
    }

    // The migration path: given a sequence with a corrupted block,
    // move the sequence's *logical* ownership to a fresh set of
    // blocks, dropping the corrupted one. This only touches
    // PagedKVCache's bookkeeping (allocate new blocks, release the old
    // ones) -- see the file header for why the GPU-side data copy this
    // implies in a real system is explicitly out of scope for the
    // timing claim here.
    //
    // Strategy: end the corrupted sequence and begin a new one under a
    // caller-supplied new_seq_id, re-growing it to the same logical
    // token count. This deliberately does NOT try to preserve the
    // specific old block IDs for tokens before the corruption point --
    // in a real system, the caller would want to preserve as much
    // uncorrupted prefix as possible (a smarter version would migrate
    // block-by-block and re-derive only the corrupted range from the
    // model's recompute path), but that requires knowing which tokens
    // map to which block boundary, which is exactly what a full
    // implementation would add on top of this bookkeeping-only
    // migration primitive.
    //
    // Throws if old_seq_id is unknown. Returns false (does not throw)
    // if the new arena doesn't have room -- migration under memory
    // pressure is a real, expected failure mode, not a crash-worthy one.
    bool migrate_sequence(SeqId old_seq_id, SeqId new_seq_id, BlockId corrupted_block_id) {
        if (!cache_.has_sequence(old_seq_id)) {
            throw std::invalid_argument("migrate_sequence: unknown old_seq_id");
        }
        // FOUND BY ADVERSARIAL TESTING: old_seq_id == new_seq_id used to
        // fail with an unhelpful "sequence already exists" thrown from
        // deep inside begin_sequence() (technically safe -- the original
        // sequence was left intact, nothing corrupted -- but confusing
        // to debug in production since the error gives no hint that the
        // real problem is the caller reusing the same ID). Reject it
        // explicitly, with a message that says what's actually wrong.
        if (old_seq_id == new_seq_id) {
            throw std::invalid_argument(
                "migrate_sequence: old_seq_id and new_seq_id must differ (got " +
                std::to_string(old_seq_id) + " for both) -- migration needs a distinct "
                "target sequence ID, since the old one is still in use until migration completes");
        }
        const int32_t token_count = cache_.num_tokens(old_seq_id);

        cache_.begin_sequence(new_seq_id);
        const bool ok = cache_.grow_sequence(new_seq_id, token_count);
        if (!ok) {
            // Migration target has no room -- undo the begin_sequence
            // so we don't leak a zero-length phantom sequence, and
            // report failure. The OLD (corrupted) sequence is left
            // exactly as it was; caller can retry migration later or
            // evict something first. We do NOT silently keep serving
            // from the corrupted block.
            cache_.end_sequence(new_seq_id);
            migrations_failed_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }

        cache_.end_sequence(old_seq_id); // releases the corrupted block along with the rest
        known_good_.erase(corrupted_block_id);
        migrations_succeeded_.fetch_add(1, std::memory_order_relaxed);
        if (metrics_) metrics_->record_cache_miss(); // migrated data must be re-materialized, not reused
        return true;
    }

    uint64_t migrations_succeeded() const noexcept {
        return migrations_succeeded_.load(std::memory_order_relaxed);
    }
    uint64_t migrations_failed() const noexcept {
        return migrations_failed_.load(std::memory_order_relaxed);
    }

private:
    PagedKVCache& cache_;
    MetricsCollector* metrics_;
    std::unordered_map<BlockId, uint32_t> known_good_;
    std::atomic<uint64_t> migrations_succeeded_{0};
    std::atomic<uint64_t> migrations_failed_{0};
};

} // namespace hexcore::host
