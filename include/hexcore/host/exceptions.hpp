// hexcore/host/exceptions.hpp
//
// Exception hierarchy + status-code system for hexcore::host. Two ways
// to handle allocator failures, both non-crashing:
//
//   1. Throwing API (default): failures raise a HexcoreException
//      subtype. All HexCore exceptions derive from std::runtime_error,
//      so existing `catch (const std::exception&)` code keeps working
//      unmodified, but callers who care can catch the specific type
//      (HexcoreOOMException, HexcoreInvalidBlockException) or read
//      `.status()` off the base HexcoreException.
//
//   2. noexcept status-code API (`try_*` methods on PagedKVCache):
//      for callers who can't or don't want to use exceptions (hot
//      loops, code that must never throw, FFI boundaries). These
//      return a HexcoreStatus or Result<T> and are guaranteed not to
//      throw or crash.
//
// Neither path ever calls std::abort/std::terminate or lets a
// segfault happen for an out-of-memory or invalid-block-id condition
// -- that's the actual "graceful degradation" property this file
// exists to provide.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace hexcore::host {

enum class HexcoreStatus : int32_t {
    kOk = 0,
    kOutOfMemory = 1,          // not enough free physical blocks
    kInvalidBlockId = 2,       // block_id out of range, or not currently allocated
    kUnknownSequence = 3,      // seq_id was never begin_sequence()'d (or already ended)
    kSequenceAlreadyExists = 4,
    kInvalidArgument = 5,      // e.g. shrinking via grow_sequence, growing via truncate_sequence
    kUnknownError = 99,        // safety net: an exception type this API doesn't know about
};

inline const char* to_string(HexcoreStatus status) noexcept {
    switch (status) {
        case HexcoreStatus::kOk: return "Ok";
        case HexcoreStatus::kOutOfMemory: return "OutOfMemory";
        case HexcoreStatus::kInvalidBlockId: return "InvalidBlockId";
        case HexcoreStatus::kUnknownSequence: return "UnknownSequence";
        case HexcoreStatus::kSequenceAlreadyExists: return "SequenceAlreadyExists";
        case HexcoreStatus::kInvalidArgument: return "InvalidArgument";
        case HexcoreStatus::kUnknownError: return "UnknownError";
    }
    return "Unrecognized HexcoreStatus";
}

// Base for every exception HexCore throws deliberately (as opposed to
// e.g. std::bad_alloc from the C++ runtime itself). Carries a
// HexcoreStatus so a catch site can branch on `.status()` without
// string-matching `.what()`.
class HexcoreException : public std::runtime_error {
public:
    HexcoreException(HexcoreStatus status, const std::string& what)
        : std::runtime_error(what), status_(status) {}

    HexcoreStatus status() const noexcept { return status_; }

private:
    HexcoreStatus status_;
};

// Thrown when an operation needs more physical KV-cache blocks than
// are currently free. This is an EXPECTED, recoverable condition in a
// serving engine (it means "preempt/evict something and retry", not
// "the process is broken") -- that's why PagedKVCache::grow_sequence()
// still returns bool by default rather than always throwing; this
// exception exists for callers who specifically want throw-on-OOM
// semantics (e.g. PagedKVCache::grow_sequence_or_throw), and for the
// allocator's own internal invariant checks.
class HexcoreOOMException : public HexcoreException {
public:
    explicit HexcoreOOMException(const std::string& what)
        : HexcoreException(HexcoreStatus::kOutOfMemory, what) {}
};

// Thrown when a BlockId is out of range, refers to a block that isn't
// currently allocated to anyone, or is otherwise used inconsistently
// (e.g. double-free). This is almost always a caller bug (a stale
// block_id, a race between two callers, memory corruption upstream)
// rather than a transient/recoverable condition -- unlike OOM, retrying
// the same call won't help.
class HexcoreInvalidBlockException : public HexcoreException {
public:
    explicit HexcoreInvalidBlockException(const std::string& what)
        : HexcoreException(HexcoreStatus::kInvalidBlockId, what) {}
};

// Lightweight typed result for the noexcept `try_*` API, used where a
// status code alone isn't enough (the caller also wants a value on
// success). `ok()` / `operator bool()` let callers write
// `if (auto r = cache.try_refcount(id)) { use(r.value); }`.
template <typename T>
struct Result {
    HexcoreStatus status = HexcoreStatus::kOk;
    T value{};

    bool ok() const noexcept { return status == HexcoreStatus::kOk; }
    explicit operator bool() const noexcept { return ok(); }
};

} // namespace hexcore::host
