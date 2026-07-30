// hexcore/cuda/persistent_kernel.cuh
//
// *** UNTESTED. No CUDA toolkit or GPU was available to compile or run
// this file. Read it as a documented design, not a working artifact. ***
//
// HONEST REFRAME OF THE REQUEST: "bypass the TDR watchdog" is not a
// real engineering target -- TDR (Timeout Detection and Recovery) is
// the OS's protection against a hung GPU; defeating it doesn't make a
// kernel faster, it just removes the safety net that would otherwise
// recover your desktop/server when something goes wrong. What real
// persistent-kernel systems actually do is CHECKPOINT AND
// COOPERATIVELY YIELD: the kernel keeps its working set (KV data) in
// shared memory / registers for many decode steps -- avoiding HBM
// round-trips, which is the actual performance win -- but periodically
// checks elapsed time, writes a small checkpoint of its logical state
// to global memory, and RETURNS. The host immediately relaunches with
// `cudaLaunchCooperativeKernel`, and the new launch reads the
// checkpoint and resumes. From the OS's perspective, no single kernel
// launch ever approaches the TDR threshold (default 2s on Windows,
// present at the driver level on Linux too) -- there's nothing to
// "bypass" because no individual launch is ever long enough to trip it.
//
// This trades a small, bounded cost (one relaunch's worth of grid
// setup + one checkpoint write/read per time-slice) for keeping the
// TDR safety net intact. That trade is *correct engineering*, not a
// compromise -- disabling/patching TDR system-wide (the only way to
// literally avoid it) turns one hung kernel into a hung machine.
//
// WHY THIS FILE COULD NOT BE VERIFIED:
//   - No nvcc / CUDA toolkit in this sandbox (checked: no cuda_runtime.h
//     anywhere on the filesystem).
//   - No GPU to run cooperative kernel launches on, and cooperative
//     launches specifically require a real device query
//     (cudaOccupancyMaxActiveBlocksPerMultiprocessor) to compute a
//     valid grid size -- that number is DEVICE-SPECIFIC and cannot be
//     guessed correctly here.
//   - Register/shared-memory budgets (how much KV data actually fits
//     "hot") depend on the target SM's register file size and the
//     compiler's actual allocation for this exact kernel body -- only
//     `nvcc --ptxas-options=-v` on a real build reports the true
//     number, which is why occupancy claims without a compiler in the
//     loop are not trustworthy.

#include "hexcore/cuda/paged_attention_kernel.cuh"
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace hexcore::cuda {
namespace cg = cooperative_groups;

// Per-sequence checkpoint written to GLOBAL memory (not registers/L1 --
// it must survive across kernel relaunches, which fully reset the
// register file and shared memory). Kept deliberately small: this is
// pure bookkeeping (where did we leave off), not the KV data itself
// (which lives in the paged arena as before and is NOT duplicated
// here).
struct PersistentDecodeCheckpoint {
    int32_t decode_step;            // how many decode steps this launch-chain has completed
    int32_t last_completed_seq_idx; // for mid-batch resume if a time-slice ends partway through
    uint32_t generation;            // incremented each relaunch; lets the host detect a stuck chain
    uint32_t canary;                // corruption/consistency check, see fault_tolerance.hpp
};

// Time-slice budget. DELIBERATELY conservative relative to the ~2s
// default TDR window: a wide safety margin because (a) time-since-launch
// as measured by clock64() has device-clock-frequency-dependent
// meaning, not wall-clock, so this must be converted per-device at
// runtime, not hardcoded, and (b) the host's relaunch latency (kernel
// teardown + cudaLaunchCooperativeKernel setup) adds on top of this
// budget from the OS's perspective. 50ms leaves roughly 40x headroom
// against a 2s TDR window even accounting for relaunch overhead --
// this number should be tuned against your actual measured relaunch
// latency, not trusted as-is.
__device__ constexpr long long kTimeSliceCycleBudget = 50'000'000; // ~50ms @ ~1GHz SM clock; RECALIBRATE per-device

// Persistent decode kernel. One thread block per sequence in the
// active batch (grid-stride over sequences if batch > gridDim.x).
// Uses cooperative groups so ALL blocks in the grid must reach
// grid.sync() together -- this is what makes "checkpoint together,
// exit together" possible instead of blocks finishing at different
// times and leaving the grid in a partially-checkpointed state.
__global__ void persistent_decode_kernel(
        PagedAttentionCommonParams common,
        const __half* __restrict__ q_batch,
        __half* __restrict__ out_batch,
        const int32_t* __restrict__ seq_indices,
        int32_t num_active_seqs,
        PersistentDecodeCheckpoint* __restrict__ checkpoint, // one entry, shared across the whole grid
        int32_t max_steps_this_launch) {
    cg::grid_group grid = cg::this_grid();
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

    const long long launch_start_cycle = clock64();

    // Resume from checkpoint. A plain global read per block is fine
    // here (one int, coalesced); grid.sync() below ensures no block
    // races ahead before this value is consistently observed.
    int32_t step = checkpoint->decode_step;

    for (int32_t local_step = 0; local_step < max_steps_this_launch; ++local_step) {
        const int32_t seq_local_idx = blockIdx.x; // one block per sequence, for this sketch
        if (seq_local_idx < num_active_seqs) {
            // ... actual attention math for this decode step would go
            // here, reusing the existing paged_attention_kernel.cu
            // per-warp logic (kept out of this sketch to avoid
            // duplicating ~400 lines of unverified-in-this-session
            // code; the point of this file is the persistence/yield
            // scaffolding around that existing kernel, not a rewrite
            // of the math).
            //
            // KEY DIFFERENCE from the non-persistent kernel: K/V for
            // the CURRENT sequence's most recent tokens are kept in
            // this block's shared memory / registers across the
            // `local_step` loop instead of being re-read from the
            // paged arena (global/HBM) every step -- that's the actual
            // HBM-bypass win. Older tokens beyond what fits still come
            // from the paged arena as before; this is a hot-tail cache,
            // not a claim that all KV data for arbitrary-length
            // sequences fits in registers (it provably cannot, for any
            // sequence longer than a few hundred tokens at realistic
            // head_dim/num_heads -- register files are tens of KB per
            // SM, KV caches are gigabytes).
        }

        // Cooperative barrier: every block in the grid must reach this
        // point before any block proceeds. This is what
        // cudaLaunchCooperativeKernel buys you over a normal kernel
        // launch (where blocks can't synchronize with each other at
        // all) -- required so the time-check below is meaningful
        // grid-wide, not just for one block.
        grid.sync();

        step++;

        // Time-slice check: ALL blocks evaluate the same condition
        // (clock64() - launch_start_cycle can differ slightly per-SM
        // due to clock domain skew, but the budget's margin, see
        // above, is sized to absorb that) so they agree on whether to
        // exit together.
        const bool time_to_yield = (clock64() - launch_start_cycle) > kTimeSliceCycleBudget;
        // Grid-wide agreement falls out of every block independently
        // computing the same decision off the same shared launch
        // timestamp, after the barrier already crossed above --
        // vote.sync/__ballot_sync operate at WARP scope, not grid
        // scope, so they're not the right primitive for this decision;
        // grid.sync() is what actually provides the grid-wide ordering
        // guarantee here.
        if (time_to_yield) break;
    }

    // Checkpoint write: only one thread should write the shared
    // checkpoint struct, to avoid a write-write race across blocks.
    // grid.sync() above guarantees every block's local state is
    // finalized before this point.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        checkpoint->decode_step = step;
        checkpoint->generation += 1;
        // Placeholder: a real implementation would derive this from
        // meaningful per-run state (see fault_tolerance.hpp for the
        // host-side equivalent pattern).
        checkpoint->canary = checkpoint->canary * 2654435761u + 1u; // Knuth multiplicative hash step
    }
    // Deliberately NO grid.sync() after the checkpoint write: the
    // kernel is about to return, and the host only reads the
    // checkpoint after cudaLaunchCooperativeKernel's implicit
    // synchronization on completion (or an explicit
    // cudaStreamSynchronize), which already orders the write before
    // the host's read -- an extra barrier here would only delay exit.
}

} // namespace hexcore::cuda

// -----------------------------------------------------------------------
// HOST-SIDE DRIVER LOOP (sketch -- also unverified). This is the piece
// that actually keeps individual launches short:
//
//   PersistentDecodeCheckpoint* d_checkpoint;
//   cudaMalloc(&d_checkpoint, sizeof(PersistentDecodeCheckpoint));
//   cudaMemset(d_checkpoint, 0, sizeof(PersistentDecodeCheckpoint));
//
//   int num_blocks_per_sm = 0;
//   cudaOccupancyMaxActiveBlocksPerMultiprocessor(
//       &num_blocks_per_sm, hexcore::cuda::persistent_decode_kernel,
//       kThreadsPerBlock, /*dynamicSMemSize=*/0);
//   int device_id; cudaGetDevice(&device_id);
//   cudaDeviceProp props; cudaGetDeviceProperties(&props, device_id);
//   const int grid_size = num_blocks_per_sm * props.multiProcessorCount;
//   // ^ THIS is why occupancy/grid-size numbers can't be hardcoded --
//   //   they come from querying the actual device, every time.
//
//   while (!sequence_generation_complete) {
//       void* args[] = {..., &d_checkpoint, &max_steps_this_launch};
//       cudaLaunchCooperativeKernel((void*)hexcore::cuda::persistent_decode_kernel,
//                                    grid_size, kThreadsPerBlock, args);
//       cudaStreamSynchronize(stream); // each launch is short (one
//                                      // time-slice) -- this sync
//                                      // returns quickly; it is NOT
//                                      // where the "persistence" lives
//       // host can inspect d_checkpoint here (cudaMemcpy back) to
//       // decide whether to keep looping, adjust batch composition
//       // (new sequences arrived, some finished), etc.
//   }
// -----------------------------------------------------------------------
