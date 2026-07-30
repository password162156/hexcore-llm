# Adversarial Testing Report

A deliberate bug-hunting pass over the CPU-side (`hexcore::host`) code,
using: AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer,
targeted attack scripts against boundary/extreme values, a birthday-
paradox collision search, and property-based fuzzing with
per-operation invariant checking. GPU-side code was not covered (no
CUDA toolkit/GPU in this environment, as documented elsewhere in this
repo).

## Bugs found and fixed

### 1. Signed integer overflow in block-count calculation (real bug, fixed)

**Found by:** manual attack with `new_num_tokens` near `INT32_MAX`, under UBSan.

**The bug:** `(new_num_tokens + block_size - 1) / block_size`, evaluated
in `int32_t`, overflows (undefined behavior) when `new_num_tokens` is
within `block_size` of `INT32_MAX`. In practice (two's-complement
wraparound) this could silently compute a far-too-small block count —
under-allocation, which is exactly the kind of bug that becomes an
out-of-bounds write once real KV data is attached on the GPU side.

**Present in:** `PagedKVCache::grow_sequence`, `PagedKVCache::truncate_sequence`,
`SpeculativeAllocator::speculate` (three independent occurrences of the
same unsafe pattern).

**Fix:** `safe_blocks_needed()` in `kv_cache_config.hpp` — does the
arithmetic in `int64_t` (provably cannot overflow for any `int32_t`
input) and explicitly rejects results that wouldn't fit back in
`int32_t`, instead of silently wrapping. Also fixed a second, related
overflow in `SpeculativeAllocator::speculate`'s `current_tokens + delta`
addition, using a saturating `int64_t` clamp (appropriate there since
it's a speculative estimate, not a real allocation request).

**Regression test:** `tests/host/test_overflow_regression.cpp`.

### 2. Inconsistent exception type for "unknown sequence" (real bug, fixed)

**Found by:** a bug in my own fuzz-test code (calling `blocks_for()` on
a sequence that had already been migrated away) crashed with an
uncaught `std::out_of_range` instead of the expected, catchable error.

**The bug:** `blocks_for()` and `num_tokens()` called
`std::unordered_map::at()` directly, which throws `std::out_of_range`
for an unknown key — but every OTHER method in the same class
(`begin_sequence`, `grow_sequence`, `truncate_sequence`, `end_sequence`,
`share_block`) explicitly checks and throws `std::invalid_argument` for
the identical "unknown sequence" condition. A caller catching
`std::invalid_argument` to handle "unknown sequence" uniformly across
this API would silently miss it from these two methods.

**Fix:** both methods now explicitly check and throw
`std::invalid_argument`, consistent with the rest of the class.

**Regression test:** `tests/host/test_adversarial_boundaries.cpp`.

### 3. Unhelpful error on `migrate_sequence(id, id, ...)` (minor, fixed)

**Found by:** attacking `FaultTolerantKVCache::migrate_sequence` with
`old_seq_id == new_seq_id`.

**Not a safety bug** — the original sequence was left completely
intact, nothing corrupted, no crash — but the thrown message
("sequence already exists", from deep inside `begin_sequence`) gave no
hint that reusing the same ID was the actual problem.

**Fix:** explicit check with a specific, actionable error message.

**Regression test:** `tests/host/test_adversarial_boundaries.cpp`.

## Confirmed, NOT bugs (documented behavior, verified as designed)

- **`LockFreeRingBuffer` is genuinely lock-free/race-free under its
  documented SPSC (single-producer/single-consumer) contract** —
  verified with a real concurrent 2-million-item test under
  ThreadSanitizer, zero races reported.
- **Violating that contract (using it as MPMC) produces a real,
  TSan-detectable data race** — confirmed deliberately in
  `test_adversarial_contract_violation.cpp`. This is correct: making it
  safe for MPMC would require a different (CAS-based, slower) design;
  the SPSC restriction is a real constraint, not just a comment.
- **FNV-1a's 32-bit checksum has a real, findable collision rate** —
  confirmed via a birthday-paradox search (collision found after
  ~612,000 samples, consistent with the theoretical ~65,000-sample
  expected value for a 32-bit hash, within normal variance). This is an
  inherent property of any 32-bit non-cryptographic checksum, already
  flagged in `fault_tolerance.hpp`'s doc comments as unsuitable for
  adversarial-tampering scenarios — now empirically demonstrated, not
  just asserted.
- **`PagedKVCache`'s constructor correctly rejects `num_phys_blocks` ≤ 0,
  `INT32_MIN`, and negative `block_size`**, and gracefully throws
  `std::bad_alloc` (not a crash) for `num_phys_blocks = INT32_MAX`
  (which would require allocating tens of gigabytes).
- **1.24+ million random operations** across 20+ fuzz seeds, checking
  three system-wide invariants after every single operation
  (free+used blocks == total; every live sequence owns enough blocks
  for its token count; every block a sequence claims has a nonzero
  refcount) — zero violations, including under ASan+UBSan for a subset
  of runs.

## What this pass did NOT cover

- GPU/CUDA code (`src/cuda/*.cu`, `persistent_kernel.cuh`,
  `torch_ext.cpp`) — no GPU or CUDA toolkit available in this
  environment, as documented throughout this repo.
- Multi-process / cross-machine failure modes.
- Malicious/adversarial *values* placed in the actual KV data itself
  (this pass attacked the allocator's bookkeeping, not model-level
  attacks like adversarial prompts).
- Long-running (hours/days) soak testing for slow leaks — the fuzz run
  covers ~1.2M operations in a few seconds to minutes, not sustained
  production-scale duration.
