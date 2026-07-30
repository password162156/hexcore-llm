# HexCore Benchmarks

## `host/bench_paged_kv_cache.cpp` — REAL numbers, run in this session

CPU-only, no GPU needed. Measures the `PagedKVCache` allocator's own
overhead (block bookkeeping), not attention kernel throughput. Build
and run:

```bash
g++ -O3 -std=c++20 -Iinclude benchmarks/host/bench_paged_kv_cache.cpp -o bench && ./bench
```

Numbers from this session's sandbox (a shared cloud CPU — treat as
illustrative, not a target; re-run on your own hardware):

```
Config: INT4, head_dim=128, group=32, 32 layers, 8 kv heads, block_size=16
bytes_per_token_vector = 96, bytes_per_block = 786432 (0.75 MB)

[decode-step growth] 128000 grow_sequence() calls (256 seqs x 500 steps) in 1.49 ms
  -> 11.6 ns/call, 85898027 calls/sec

[export_block_table] 2000 calls (256 seqs, varied length up to 2048 tok) in 62.68 ms
  -> 31.34 us/call (sink=65536000, ignore)

[prefix sharing] 5000 share_block() calls onto 1 hot block in 0.54 ms
  -> 107.6 ns/call, final refcount=5001
```

Read: at 256 concurrent sequences, `export_block_table()` (called once
per scheduling step) costs ~31 microseconds — negligible next to a
GPU decode step, which is typically single-digit milliseconds. Block
growth and prefix-sharing overhead are both in the tens-to-hundreds of
nanoseconds per call, i.e. not a bottleneck at any batch size a single
GPU can actually serve.

## `host/test_fault_tolerance.cpp` — REAL numbers, CPU-side only

Measures `FaultTolerantKVCache::migrate_sequence()`'s CPU-side
bookkeeping cost (allocate new blocks, release old ones, update
tracking maps) — NOT the GPU-side KV data copy a real migration would
also require, which is bandwidth-bound (proportional to accumulated
sequence length) and wasn't measured here (no GPU in this sandbox).

```
[fault_tolerance] CPU-side migration bookkeeping (n=1000):
  avg=0.216 us  p50=0.205 us  p99=0.300 us  max=3.314 us
```

Observed across repeated runs: p50 is consistently ~0.2 microseconds,
but occasional tail spikes into the tens of microseconds (and once,
6.7 milliseconds) occurred. Investigated and traced to OS scheduling
jitter on this shared/virtualized sandbox (confirmed by re-running:
the spike isn't reproducible at a fixed iteration number, and p50/p99
stay stable across runs while only the max varies) — not a cost
inherent to the algorithm itself. Re-measure on real target hardware,
under real load, before using any of these numbers for a latency SLA.

## `host/test_speculative_prefetch.cpp` — REAL, race-checked

Not a throughput benchmark, but worth noting here: `LockFreeRingBuffer`
was verified with a genuine 2-million-item concurrent producer/consumer
test, built and run BOTH normally and under `-fsanitize=thread`
(ThreadSanitizer). TSan reported zero data races. This is the actual
evidence behind the "lock-free, race-free" claim for that component —
not a theoretical argument about the atomics used.

## `cuda/bench_paged_attention.cu` — harness only, NOT run

This measures actual GPU kernel latency (the number people usually
mean by "benchmark" for an inference engine) — but doing so requires a
CUDA GPU, which was not available in the sandbox this was written in.
The code is a complete, ready-to-build timing harness using
`cudaEvent` timing across a batch-size/seq-length/precision sweep, but
it has never been compiled or executed. Build it (see file header for
prerequisites and correctness caveats) and report real numbers before
using this for any capacity planning or marketing claim.

## What's still missing for a credible "how does HexCore compare"

- A real comparison run against FlashAttention-2/3 and vLLM's
  PagedAttention on identical (batch, seqlen, precision) configs on
  the same GPU — none of that exists yet.
- Multiple GPU architectures (A100 vs H100 vs L40S) — kernel
  performance characteristics differ enough between these that a
  single number is misleading.
- Accuracy/perplexity impact of INT4/INT2 KV quantization — a
  benchmark suite for an inference engine that also isn't validated
  for output quality only tells half the story.
