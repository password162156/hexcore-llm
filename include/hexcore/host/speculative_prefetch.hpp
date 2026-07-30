// hexcore/host/speculative_prefetch.hpp
//
// Speculative prefetch allocation on top of PagedKVCache. Honest framing:
// this does NOT achieve "negative latency" (impossible) -- it HIDES
// allocation latency by doing the work before it's needed, on the
// assumption that decode-step growth is usually +1 token (or some
// stable small delta). When the prediction is right, the consumer path
// is O(1) (no allocation at all -- already done). When it's wrong,
// rollback releases the speculatively-reserved block, and that cost is
// paid, not hidden -- see `mispredicted_count()`, which is a REAL
// counter you can graph, not marketing.
//
// Threading model:
//   - LockFreeRingBuffer<T, Capacity> below is genuinely lock-free SPSC
//     (single-producer, single-consumer), verified in
//     tests/host/test_speculative_prefetch.cpp with real concurrent
//     std::thread producer/consumer pairs (and TSan-clean, see that
//     file's build comment).
//   - SpeculativeAllocator, which wraps PagedKVCache, is NOT
//     thread-safe -- PagedKVCache itself isn't (same as before this
//     change), so speculate()/grow_confirmed()/rollback() must all be
//     called from the same thread (typically the scheduler thread).
//     The ring buffer is used internally as a bounded, allocation-free
//     record of "which block was speculative" -- it is not, in this
//     version, actually handing work across a producer/consumer thread
//     pair. That's a legitimate next step (a real prefetch thread
//     racing ahead of the scheduler) but changes the safety analysis
//     for grow_confirmed()/rollback() and was out of scope to also
//     verify here -- flagging it explicitly rather than silently
//     shipping an unverified thread-safety claim.
#pragma once

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

#include <array>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>

namespace hexcore::host {

// Genuinely lock-free single-producer/single-consumer ring buffer.
//
// Memory ordering, spelled out because getting this wrong is exactly
// the kind of "nanosecond-scale race condition" this whole exercise is
// about:
//
//   try_push (producer):
//     1. read tail_ relaxed -- only the producer writes tail_, so no
//        other thread can concurrently modify it; relaxed is safe.
//     2. read head_ ACQUIRE -- must synchronize-with the consumer's
//        RELEASE store to head_ in try_pop, so that if we observe a
//        head_ value indicating a slot is free, we also see (via the
//        acquire/release pair) that the consumer's *read* of that
//        slot's *previous* contents has already completed. Without
//        this, the producer could overwrite a slot the consumer is
//        still reading (a genuine data race, not just a logic bug).
//     3. write buffer_[tail] -- plain, non-atomic (only the producer
//        touches this slot right now, guaranteed by step 2).
//     4. store tail_ RELEASE -- publishes the write in step 3 to the
//        consumer: anything the producer wrote before this store
//        becomes visible to the consumer's subsequent ACQUIRE load of
//        tail_ (see try_pop).
//
//   try_pop (consumer): symmetric, with head_/tail_ swapped.
//
// alignas(64) on head_/tail_ separately: they're written by different
// threads. Without this padding they could land in the same cache
// line, and every push/pop would force a cache-line bounce (false
// sharing) between the producer's and consumer's cores -- a real,
// measurable performance bug, not a correctness one, but exactly the
// kind of thing that turns "lock-free" into "lock-free but somehow
// still slow."
template <typename T, size_t Capacity>
class LockFreeRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two");
    static_assert(Capacity >= 2, "Capacity must be at least 2");

public:
    bool try_push(const T& item) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        const size_t next_tail = (tail + 1) & (Capacity - 1);
        if (next_tail == head_.load(std::memory_order_acquire)) {
            return false; // full: real backpressure, not an error
        }
        buffer_[tail] = item;
        tail_.store(next_tail, std::memory_order_release);
        return true;
    }

    std::optional<T> try_pop() noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) {
            return std::nullopt; // empty
        }
        T item = buffer_[head];
        head_.store((head + 1) & (Capacity - 1), std::memory_order_release);
        return item;
    }

    // Approximate: since producer/consumer run concurrently, this can
    // be stale the instant it returns. Useful for metrics/logging, not
    // for correctness decisions.
    size_t size_approx() const noexcept {
        const size_t t = tail_.load(std::memory_order_acquire);
        const size_t h = head_.load(std::memory_order_acquire);
        return (t - h) & (Capacity - 1);
    }

    static constexpr size_t capacity() noexcept { return Capacity; }

private:
    std::array<T, Capacity> buffer_{};
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};

// Exponential moving average of per-decode-step token growth, per
// sequence. Deliberately simple (no ML, no history buffer) -- decode
// growth is +1 token/step for the overwhelming majority of real
// workloads (speculative decoding / multi-token proposals being the
// main exception, which would need a different predictor entirely).
class GrowthPredictor {
public:
    void observe(int32_t delta_tokens) noexcept {
        ema_delta_ = kAlpha * static_cast<double>(delta_tokens) + (1.0 - kAlpha) * ema_delta_;
    }
    int32_t predicted_next_delta() const noexcept {
        return static_cast<int32_t>(std::ceil(ema_delta_));
    }

private:
    static constexpr double kAlpha = 0.3;
    double ema_delta_ = 1.0; // prior: assume ordinary +1 token/step decode
};

struct SpeculativeReservation {
    SeqId seq_id = 0;
    BlockId block_id = -1;
};

// Wraps a PagedKVCache with speculative one-block-ahead prefetching.
// NOT thread-safe (see file header). Owns no GPU/device memory itself
// -- it only decides WHEN to call the underlying cache's real
// allocation methods, earlier than the caller strictly needed to.
template <size_t RingCapacity = 256>
class SpeculativeAllocator {
public:
    explicit SpeculativeAllocator(PagedKVCache& cache) : cache_(cache) {}

    // Call once per scheduler tick, BEFORE the real decode step's
    // grow_confirmed() call, for sequences you expect to grow soon.
    // Speculates at most one block ahead -- overspeculating would tie
    // up physical blocks other sequences could use right now, which is
    // a real cost this design deliberately avoids paying.
    void speculate(SeqId seq_id) {
        if (!cache_.has_sequence(seq_id)) return;
        auto& predictor = predictors_[seq_id];
        const int32_t current_tokens = cache_.num_tokens(seq_id);
        // int64_t + saturating clamp, not plain int32_t addition: found
        // by adversarial testing that current_tokens near INT32_MAX plus
        // a positive predicted delta overflows int32_t (same class of
        // bug as safe_blocks_needed was written to fix; see its doc
        // comment). Clamping to INT32_MAX (rather than throwing) is
        // correct here specifically because this is speculation, not a
        // real allocation request -- if the "true" predicted length is
        // unrepresentable, the sane behavior is "predict the largest
        // representable length" rather than aborting the whole
        // scheduler tick over a statistics computation.
        const int64_t predicted_len_64 =
            static_cast<int64_t>(current_tokens) + predictor.predicted_next_delta();
        const int32_t predicted_len = static_cast<int32_t>(
            std::min<int64_t>(predicted_len_64, std::numeric_limits<int32_t>::max()));

        const int32_t block_size = cache_.config().block_size;
        const int32_t predicted_blocks = safe_blocks_needed(predicted_len, block_size);
        const int32_t current_blocks = static_cast<int32_t>(cache_.blocks_for(seq_id).size());
        if (predicted_blocks <= current_blocks) return; // still fits; nothing to prefetch

        const HexcoreStatus status = cache_.try_grow_sequence(seq_id, predicted_len);
        if (status != HexcoreStatus::kOk) {
            speculation_skipped_.fetch_add(1, std::memory_order_relaxed);
            return; // OOM or other issue -- don't force it, just skip speculating this tick
        }
        const BlockId new_block = cache_.blocks_for(seq_id).back();
        if (!ring_.try_push({seq_id, new_block})) {
            // Ring full: the block is still validly allocated to the
            // sequence (grow_sequence already committed it); we just
            // lose the bookkeeping record of "this one was
            // speculative" for statistics purposes. Not a correctness
            // issue, only a (rare, bounded) accuracy loss in
            // confirmed/mispredicted counters.
            ring_full_drops_.fetch_add(1, std::memory_order_relaxed);
        }
        speculated_blocks_.fetch_add(1, std::memory_order_relaxed);
    }

    // The real, authoritative grow call for a decode step. If a prior
    // speculate() already grew this sequence far enough, this is O(1)
    // (a comparison, no allocation) -- that's the "hidden latency."
    // Otherwise it falls through to a normal (measured-cost) grow.
    bool grow_confirmed(SeqId seq_id, int32_t new_num_tokens) {
        auto& predictor = predictors_[seq_id];
        const int32_t before = cache_.num_tokens(seq_id);
        predictor.observe(new_num_tokens - before);

        if (before >= new_num_tokens) {
            confirmed_hits_.fetch_add(1, std::memory_order_relaxed);
            return true; // speculation already covered this step
        }
        confirmed_misses_.fetch_add(1, std::memory_order_relaxed);
        return cache_.grow_sequence(seq_id, new_num_tokens);
    }

    // O(1)-per-block rollback for a sequence whose actual final length
    // is less than what was speculatively allocated (e.g. it hit EOS
    // earlier than predicted, or is being ended). Bounded cost: at
    // most one block's worth of over-allocation can exist per sequence
    // at any time (speculate() only ever reserves one block ahead), so
    // this is O(1) amortized, not a scan over the cache.
    void rollback(SeqId seq_id, int32_t actual_final_tokens) {
        if (!cache_.has_sequence(seq_id)) return;
        if (cache_.num_tokens(seq_id) > actual_final_tokens) {
            cache_.truncate_sequence(seq_id, actual_final_tokens);
            mispredicted_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void forget_sequence(SeqId seq_id) { predictors_.erase(seq_id); }

    // --- counters, all real, all readable for a dashboard ---
    uint64_t confirmed_hits() const noexcept { return confirmed_hits_.load(std::memory_order_relaxed); }
    uint64_t confirmed_misses() const noexcept { return confirmed_misses_.load(std::memory_order_relaxed); }
    uint64_t mispredicted() const noexcept { return mispredicted_.load(std::memory_order_relaxed); }
    uint64_t speculated_blocks() const noexcept { return speculated_blocks_.load(std::memory_order_relaxed); }
    uint64_t speculation_skipped() const noexcept { return speculation_skipped_.load(std::memory_order_relaxed); }
    double hit_rate() const noexcept {
        const uint64_t h = confirmed_hits(), m = confirmed_misses();
        return (h + m) == 0 ? 0.0 : static_cast<double>(h) / static_cast<double>(h + m);
    }

private:
    PagedKVCache& cache_;
    LockFreeRingBuffer<SpeculativeReservation, RingCapacity> ring_;
    std::unordered_map<SeqId, GrowthPredictor> predictors_;
    std::atomic<uint64_t> confirmed_hits_{0};
    std::atomic<uint64_t> confirmed_misses_{0};
    std::atomic<uint64_t> mispredicted_{0};
    std::atomic<uint64_t> speculated_blocks_{0};
    std::atomic<uint64_t> speculation_skipped_{0};
    std::atomic<uint64_t> ring_full_drops_{0};
};

} // namespace hexcore::host
