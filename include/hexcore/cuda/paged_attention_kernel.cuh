#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cstdint>
#include "hexcore/cuda/quant_layout.cuh"

namespace hexcore::cuda {

constexpr int kHeadDim = 128;
constexpr int kWarpsPerCta = 4;
constexpr int kThreadsPerCta = kWarpsPerCta * 32; // 128
constexpr int kElemsPerThread = kHeadDim / 32;    // 4
constexpr int kMaxQueryHeadsPerKVHead = 16;

struct DeviceBlockTable {
    const int32_t* __restrict__ block_ids;
    const int32_t* __restrict__ seq_num_tokens;
    int32_t max_logical_blocks_per_seq;

    __device__ __forceinline__ int32_t block_id(int32_t seq_idx, int32_t logical_block) const {
        return block_ids[static_cast<size_t>(seq_idx) * max_logical_blocks_per_seq + logical_block];
    }
    __device__ __forceinline__ int32_t num_tokens(int32_t seq_idx) const {
        return seq_num_tokens[seq_idx];
    }
};

// Fields shared by decode and prefill-chunk launches.
struct PagedAttentionCommonParams {
    const uint8_t* __restrict__ kv_arena_base;
    DeviceBlockTable block_table;
    size_t bytes_per_block;
    size_t layer_head_stride;   // = block_size * bytes_per_token_vector
    int32_t layer;
    int32_t num_layers;
    int32_t num_kv_heads;
    int32_t num_q_heads;
    int32_t head_dim;           // must equal kHeadDim
    int32_t block_size;
    int32_t quant_group_size;
    KVPrecision precision;
    float scale;

    // sm_90 TMA prep: optional descriptor for the KV arena viewed as a
    // 2D tensor [num_phys_blocks, bytes_per_block] (uint8 elements).
    // Built by create_kv_arena_tensor_map() below. Null on sm_80/89 or
    // whenever the caller hasn't built one; device code checks for
    // null and falls back to the cp.async path unconditionally.
    const CUtensorMap* __restrict__ kv_arena_tensor_map;
};

struct PagedAttentionDecodeParams {
    const __half* __restrict__ q;     // [num_seqs_capacity, num_q_heads, head_dim]
    __half* __restrict__ out;
    const int32_t* __restrict__ seq_indices;
    int32_t num_active_seqs;
    PagedAttentionCommonParams common;
};

struct PagedAttentionPrefillChunkParams {
    const __half* __restrict__ q;              // [num_active_queries, num_q_heads, head_dim]
    __half* __restrict__ out;                  // same shape
    const int32_t* __restrict__ seq_indices;    // [num_active_queries] -> which sequence
    const int32_t* __restrict__ query_abs_pos;  // [num_active_queries] -> 0-indexed absolute position in sequence
    int32_t num_active_queries;
    PagedAttentionCommonParams common;
};

__host__ __device__ __forceinline__ size_t kv_slice_offset(
        int32_t layer, int32_t kv_head, bool is_v, int32_t token_in_block,
        int32_t num_kv_heads, size_t layer_head_stride, size_t bytes_per_token_vector_) {
    const size_t plane_idx = (static_cast<size_t>(layer) * num_kv_heads + kv_head) * 2 + (is_v ? 1 : 0);
    return plane_idx * layer_head_stride + static_cast<size_t>(token_in_block) * bytes_per_token_vector_;
}

cudaError_t launch_paged_attention_decode(const PagedAttentionDecodeParams& params, cudaStream_t stream);
cudaError_t launch_paged_attention_prefill_chunk(const PagedAttentionPrefillChunkParams& params, cudaStream_t stream);

// Host-side TMA descriptor builder (sm_90 prep). Describes the KV arena
// as tensor [num_phys_blocks, bytes_per_block] of uint8 elements, box
// shape [1, box_bytes] (box_bytes must be a multiple of 16, <= 256*128
// per CUtensorMap limits). Returns cudaErrorNotSupported on pre-Hopper
// devices (checked via device compute capability at call time) or when
// bytes_per_block / box_bytes fail the CUtensorMap alignment/rank
// constraints. Device-side consumption of the returned map is not
// wired into the attention kernels yet (see paged_attention_kernel.cu
// top-of-file comment) -- this function exists so the descriptor is
// ready to plug in once the mbarrier-based completion path is added.
cudaError_t create_kv_arena_tensor_map(
        const void* kv_arena_base,
        int64_t num_phys_blocks,
        int64_t bytes_per_block,
        int64_t box_bytes,
        CUtensorMap* out_map);

} // namespace hexcore::cuda
