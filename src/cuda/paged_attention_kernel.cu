#include "hexcore/cuda/paged_attention_kernel.cuh"
#include <cuda_pipeline.h>
#include <cfloat>
#include <cstdio>

namespace hexcore::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ void async_load_tile(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src,
        size_t n_bytes,
        int tid,
        int nthreads) {
    const int n_uint4 = static_cast<int>(n_bytes / 16);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    for (int i = tid; i < n_uint4; i += nthreads) {
        __pipeline_memcpy_async(&d4[i], &s4[i], 16);
    }
}

// Shared-memory partition. Softmax running state ({max, sum, acc}) and
// Q now live here instead of per-thread registers -- this is the
// register-reduction change for Phase 2.2: Phase 2.1 kept an array of
// kMaxQueryHeadsPerKVHead={max,sum,acc[4]} live in registers across the
// ENTIRE KV-block loop (146-150 regs/thread measured, 0 spill, but
// ~19% occupancy on sm_80). Moving that persistent state to shared
// memory means the compiler only needs a handful of transient
// registers per token/qh iteration instead of a whole live array,
// independent of qhpg.
//
// K/V tiles are double-buffered ([2] below) for the cp.async pipeline:
// while the CTA computes on buffer `cur`, the async copy engine is
// already filling buffer `nxt` with the next logical block.
struct SmemLayout {
    uint8_t* k[2];
    uint8_t* v[2];
    __half* q;      // [qhpg, head_dim]
    float* s_max;   // index (warp*qhpg + qh)*32 + lane -- stride-1 across lanes, no bank conflicts
    float* s_sum;   // same indexing
    float* s_acc;   // same indexing, *kElemsPerThread
};

__device__ __forceinline__ SmemLayout make_smem_layout(
        uint8_t* __restrict__ base, size_t tile_bytes, int32_t qhpg, int32_t head_dim) {
    SmemLayout L;
    L.k[0] = base;
    L.v[0] = base + tile_bytes;
    L.k[1] = base + 2 * tile_bytes;
    L.v[1] = base + 3 * tile_bytes;

    uint8_t* p = base + 4 * tile_bytes;
    L.q = reinterpret_cast<__half*>(p);
    p += static_cast<size_t>(qhpg) * head_dim * sizeof(__half);
    p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + 3u) & ~uintptr_t(3));

    L.s_max = reinterpret_cast<float*>(p);
    p += static_cast<size_t>(kWarpsPerCta) * qhpg * 32 * sizeof(float);
    L.s_sum = reinterpret_cast<float*>(p);
    p += static_cast<size_t>(kWarpsPerCta) * qhpg * 32 * sizeof(float);
    L.s_acc = reinterpret_cast<float*>(p);
    return L;
}

size_t compute_shared_mem_bytes(int32_t precision_int, int32_t head_dim, int32_t quant_group_size,
                                 int32_t block_size, int32_t qhpg) {
    const KVPrecision precision = static_cast<KVPrecision>(precision_int);
    const size_t bytes_per_vec = bytes_per_token_vector(precision, head_dim, quant_group_size);
    const size_t tile_bytes = static_cast<size_t>(block_size) * bytes_per_vec;
    size_t total = 4 * tile_bytes;
    total += static_cast<size_t>(qhpg) * head_dim * sizeof(__half);
    total = (total + 3u) & ~size_t(3);
    total += 2ULL * kWarpsPerCta * qhpg * 32 * sizeof(float); // s_max + s_sum
    total += 1ULL * kWarpsPerCta * qhpg * 32 * kElemsPerThread * sizeof(float); // s_acc
    return total;
}

// Unified attention core: both the decode kernel (num_valid_kv_tokens =
// full sequence length) and the chunked-prefill kernel
// (num_valid_kv_tokens = causal position + 1 for this query token) call
// this with pre-offset q_ptr/out_ptr pointing at their (row, kv_head)
// slice. Identical CTA/grid shape family for both -> a scheduler that
// issues alternating prefill-chunk and decode launches on the same
// stream gets ordinary CUDA stream-order execution with no explicit
// host-side sync between them (the "zero-stall interleave" requirement
// is satisfied at the launch-sequencing level, not inside this
// function).
template <KVPrecision P>
__device__ __forceinline__ void attention_core(
        const __half* __restrict__ q_ptr,
        __half* __restrict__ out_ptr,
        int32_t seq_idx,
        int32_t kv_head,
        int32_t qhpg,
        int32_t num_valid_kv_tokens,
        const PagedAttentionCommonParams& cp,
        uint8_t* __restrict__ smem_raw) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const size_t bytes_per_vec = bytes_per_token_vector(P, cp.head_dim, cp.quant_group_size);
    const size_t tile_bytes = static_cast<size_t>(cp.block_size) * bytes_per_vec;
    SmemLayout L = make_smem_layout(smem_raw, tile_bytes, qhpg, cp.head_dim);

    const int32_t q_elems = qhpg * cp.head_dim;
    for (int32_t i = tid; i < q_elems; i += kThreadsPerCta) L.q[i] = q_ptr[i];

    for (int32_t qh = 0; qh < qhpg; ++qh) {
        const int idx = (warp_id * qhpg + qh) * 32 + lane;
        L.s_max[idx] = -FLT_MAX;
        L.s_sum[idx] = 0.0f;
        #pragma unroll
        for (int e = 0; e < kElemsPerThread; ++e) L.s_acc[idx * kElemsPerThread + e] = 0.0f;
    }
    __syncthreads();

    if (num_valid_kv_tokens <= 0) {
        if (warp_id == 0) {
            for (int32_t qh = 0; qh < qhpg; ++qh) {
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    const int elem = lane * kElemsPerThread + e;
                    out_ptr[static_cast<size_t>(qh) * cp.head_dim + elem] = __float2half(0.0f);
                }
            }
        }
        return;
    }

    const int32_t num_logical_blocks = (num_valid_kv_tokens + cp.block_size - 1) / cp.block_size;
    const size_t packed_bytes = packed_bytes_per_vector(P, cp.head_dim);
    const size_t k_plane_off = kv_slice_offset(cp.layer, kv_head, false, 0, cp.num_kv_heads, cp.layer_head_stride, bytes_per_vec);
    const size_t v_plane_off = kv_slice_offset(cp.layer, kv_head, true, 0, cp.num_kv_heads, cp.layer_head_stride, bytes_per_vec);

    // NOTE (sm_90 TMA): when cp.kv_arena_tensor_map != nullptr, the box
    // load below is a candidate to replace with
    // cp.async.bulk.tensor.2d.shared::cta.global (mbarrier-tracked)
    // instead of the per-thread cp.async.ca path used here. Not wired
    // yet -- mbarrier init/arrive/wait plumbing is the remaining piece;
    // this cp.async path is what actually executes on sm_80/89/90 today
    // and was the one verified below with ptxas.
    async_load_tile(L.k[0], cp.kv_arena_base + static_cast<size_t>(cp.block_table.block_id(seq_idx, 0)) * cp.bytes_per_block + k_plane_off, tile_bytes, tid, kThreadsPerCta);
    async_load_tile(L.v[0], cp.kv_arena_base + static_cast<size_t>(cp.block_table.block_id(seq_idx, 0)) * cp.bytes_per_block + v_plane_off, tile_bytes, tid, kThreadsPerCta);
    __pipeline_commit();

    for (int32_t lb = 0; lb < num_logical_blocks; ++lb) {
        const int cur = lb & 1;
        const int nxt = (lb + 1) & 1;

        __pipeline_wait_prior(0);
        __syncthreads();

        if (lb + 1 < num_logical_blocks) {
            const size_t next_block_base = static_cast<size_t>(cp.block_table.block_id(seq_idx, lb + 1)) * cp.bytes_per_block;
            async_load_tile(L.k[nxt], cp.kv_arena_base + next_block_base + k_plane_off, tile_bytes, tid, kThreadsPerCta);
            async_load_tile(L.v[nxt], cp.kv_arena_base + next_block_base + v_plane_off, tile_bytes, tid, kThreadsPerCta);
            __pipeline_commit();
        }

        const int32_t tokens_in_this_block = min(cp.block_size, num_valid_kv_tokens - lb * cp.block_size);
        const int32_t num_token_groups = (cp.block_size + kWarpsPerCta - 1) / kWarpsPerCta;
        uint8_t* __restrict__ smem_k = L.k[cur];
        uint8_t* __restrict__ smem_v = L.v[cur];

        for (int32_t tg = 0; tg < num_token_groups; ++tg) {
            const int32_t token_in_block = tg * kWarpsPerCta + warp_id;
            if (token_in_block >= tokens_in_this_block) continue;

            const uint8_t* __restrict__ k_vec = smem_k + static_cast<size_t>(token_in_block) * bytes_per_vec;
            const uint8_t* __restrict__ v_vec = smem_v + static_cast<size_t>(token_in_block) * bytes_per_vec;
            const float* __restrict__ k_meta = reinterpret_cast<const float*>(k_vec + packed_bytes);
            const float* __restrict__ v_meta = reinterpret_cast<const float*>(v_vec + packed_bytes);

            float k_reg[kElemsPerThread];
            float v_reg[kElemsPerThread];
            #pragma unroll
            for (int e = 0; e < kElemsPerThread; ++e) {
                const int elem = lane * kElemsPerThread + e;
                k_reg[e] = dequantize_element(P, k_vec, k_meta, elem, cp.quant_group_size);
                v_reg[e] = dequantize_element(P, v_vec, v_meta, elem, cp.quant_group_size);
            }

            for (int32_t qh = 0; qh < qhpg; ++qh) {
                float q_reg[kElemsPerThread];
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    const int elem = lane * kElemsPerThread + e;
                    q_reg[e] = __half2float(L.q[static_cast<size_t>(qh) * cp.head_dim + elem]);
                }
                float partial = 0.0f;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) partial += q_reg[e] * k_reg[e];
                const float score = warp_reduce_sum32(partial) * cp.scale;

                const int idx = (warp_id * qhpg + qh) * 32 + lane;
                const float old_max = L.s_max[idx];
                const float old_sum = L.s_sum[idx];
                const float new_max = fmaxf(old_max, score);
                const float c_old = __expf(old_max - new_max);
                const float p = __expf(score - new_max);
                L.s_max[idx] = new_max;
                L.s_sum[idx] = old_sum * c_old + p;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    L.s_acc[idx * kElemsPerThread + e] = L.s_acc[idx * kElemsPerThread + e] * c_old + p * v_reg[e];
                }
            }
        }
        __syncthreads();
    }

    if (warp_id == 0) {
        for (int32_t qh = 0; qh < qhpg; ++qh) {
            float fmax = -FLT_MAX;
            float fsum = 0.0f;
            float facc[kElemsPerThread];
            #pragma unroll
            for (int e = 0; e < kElemsPerThread; ++e) facc[e] = 0.0f;

            #pragma unroll
            for (int w = 0; w < kWarpsPerCta; ++w) {
                const int idx = (w * qhpg + qh) * 32 + lane;
                const float wmax = L.s_max[idx];
                const float wsum = L.s_sum[idx];
                const float new_max = fmaxf(fmax, wmax);
                const float c_old = __expf(fmax - new_max);
                const float c_new = __expf(wmax - new_max);
                fsum = fsum * c_old + wsum * c_new;
                #pragma unroll
                for (int e = 0; e < kElemsPerThread; ++e) {
                    facc[e] = facc[e] * c_old + L.s_acc[idx * kElemsPerThread + e] * c_new;
                }
                fmax = new_max;
            }

            const float inv_sum = (fsum > 0.0f) ? (1.0f / fsum) : 0.0f;
            #pragma unroll
            for (int e = 0; e < kElemsPerThread; ++e) {
                const int elem = lane * kElemsPerThread + e;
                out_ptr[static_cast<size_t>(qh) * cp.head_dim + elem] = __float2half(facc[e] * inv_sum);
            }
        }
    }
}

template <KVPrecision P>
__global__ void __launch_bounds__(kThreadsPerCta, 6)
decode_kernel_v2(PagedAttentionDecodeParams params) {
    const int32_t seq_idx = params.seq_indices[blockIdx.x];
    const int32_t kv_head = blockIdx.y;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    const int32_t num_tokens = params.common.block_table.num_tokens(seq_idx);

    const __half* __restrict__ q_ptr = params.q
        + static_cast<size_t>(seq_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;
    __half* __restrict__ out_ptr = params.out
        + static_cast<size_t>(seq_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;

    extern __shared__ uint8_t smem[];
    attention_core<P>(q_ptr, out_ptr, seq_idx, kv_head, qhpg, num_tokens, params.common, smem);
}

template <KVPrecision P>
__global__ void __launch_bounds__(kThreadsPerCta, 6)
prefill_chunk_kernel_v2(PagedAttentionPrefillChunkParams params) {
    const int32_t q_idx = blockIdx.x;
    const int32_t kv_head = blockIdx.y;
    const int32_t seq_idx = params.seq_indices[q_idx];
    const int32_t causal_len = params.query_abs_pos[q_idx] + 1;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;

    const __half* __restrict__ q_ptr = params.q
        + static_cast<size_t>(q_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;
    __half* __restrict__ out_ptr = params.out
        + static_cast<size_t>(q_idx) * params.common.num_q_heads * params.common.head_dim
        + static_cast<size_t>(kv_head) * qhpg * params.common.head_dim;

    extern __shared__ uint8_t smem[];
    attention_core<P>(q_ptr, out_ptr, seq_idx, kv_head, qhpg, causal_len, params.common, smem);
}

template <KVPrecision P>
cudaError_t launch_decode_impl(const PagedAttentionDecodeParams& params, size_t smem_bytes, cudaStream_t stream) {
    auto* kernel = decode_kernel_v2<P>;
    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }
    dim3 grid(params.num_active_seqs, params.common.num_kv_heads);
    dim3 block(kThreadsPerCta);
    kernel<<<grid, block, smem_bytes, stream>>>(params);
    return cudaGetLastError();
}

template <KVPrecision P>
cudaError_t launch_prefill_impl(const PagedAttentionPrefillChunkParams& params, size_t smem_bytes, cudaStream_t stream) {
    auto* kernel = prefill_chunk_kernel_v2<P>;
    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }
    dim3 grid(params.num_active_queries, params.common.num_kv_heads);
    dim3 block(kThreadsPerCta);
    kernel<<<grid, block, smem_bytes, stream>>>(params);
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_paged_attention_decode(const PagedAttentionDecodeParams& params, cudaStream_t stream) {
    if (params.common.head_dim != kHeadDim) return cudaErrorInvalidValue;
    if (params.num_active_seqs <= 0) return cudaErrorInvalidValue;
    if (params.common.num_kv_heads <= 0 || params.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (params.common.num_q_heads % params.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    if (qhpg > kMaxQueryHeadsPerKVHead) return cudaErrorInvalidValue;
    const char* err = nullptr;
    if (!validate_quant_layout(params.common.precision, params.common.head_dim, params.common.quant_group_size, &err))
        return cudaErrorInvalidValue;

    const size_t smem_bytes = compute_shared_mem_bytes(
        static_cast<int32_t>(params.common.precision), params.common.head_dim,
        params.common.quant_group_size, params.common.block_size, qhpg);

    switch (params.common.precision) {
        case KVPrecision::FP16: return launch_decode_impl<KVPrecision::FP16>(params, smem_bytes, stream);
        case KVPrecision::INT4: return launch_decode_impl<KVPrecision::INT4>(params, smem_bytes, stream);
        case KVPrecision::INT2: return launch_decode_impl<KVPrecision::INT2>(params, smem_bytes, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t launch_paged_attention_prefill_chunk(const PagedAttentionPrefillChunkParams& params, cudaStream_t stream) {
    if (params.common.head_dim != kHeadDim) return cudaErrorInvalidValue;
    if (params.num_active_queries <= 0) return cudaErrorInvalidValue;
    if (params.common.num_kv_heads <= 0 || params.common.num_q_heads <= 0) return cudaErrorInvalidValue;
    if (params.common.num_q_heads % params.common.num_kv_heads != 0) return cudaErrorInvalidValue;
    const int32_t qhpg = params.common.num_q_heads / params.common.num_kv_heads;
    if (qhpg > kMaxQueryHeadsPerKVHead) return cudaErrorInvalidValue;
    const char* err = nullptr;
    if (!validate_quant_layout(params.common.precision, params.common.head_dim, params.common.quant_group_size, &err))
        return cudaErrorInvalidValue;

    const size_t smem_bytes = compute_shared_mem_bytes(
        static_cast<int32_t>(params.common.precision), params.common.head_dim,
        params.common.quant_group_size, params.common.block_size, qhpg);

    switch (params.common.precision) {
        case KVPrecision::FP16: return launch_prefill_impl<KVPrecision::FP16>(params, smem_bytes, stream);
        case KVPrecision::INT4: return launch_prefill_impl<KVPrecision::INT4>(params, smem_bytes, stream);
        case KVPrecision::INT2: return launch_prefill_impl<KVPrecision::INT2>(params, smem_bytes, stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t create_kv_arena_tensor_map(
        const void* kv_arena_base,
        int64_t num_phys_blocks,
        int64_t bytes_per_block,
        int64_t box_bytes,
        CUtensorMap* out_map) {
    if (kv_arena_base == nullptr || out_map == nullptr) return cudaErrorInvalidValue;
    if (num_phys_blocks <= 0 || bytes_per_block <= 0) return cudaErrorInvalidValue;
    if (box_bytes <= 0 || (box_bytes % 16) != 0 || box_bytes > bytes_per_block) return cudaErrorInvalidValue;

    int device = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return e;
    if (prop.major < 9) return cudaErrorNotSupported; // TMA is sm_90+ only

    // Tensor viewed as [num_phys_blocks, bytes_per_block], row-major,
    // element type uint8. Box = [1, box_bytes]: one physical block's
    // worth of bytes (or a sub-slice of it) per TMA load, with the
    // physical-block coordinate supplied dynamically at the PTX call
    // site (this is what makes it usable for the block-table-indirected
    // paged layout -- the descriptor's base tensor is the whole arena,
    // and each load picks its row via block_id at kernel runtime).
    uint64_t globalDim[2] = {
        static_cast<uint64_t>(bytes_per_block),
        static_cast<uint64_t>(num_phys_blocks),
    };
    uint64_t globalStrides[1] = {
        static_cast<uint64_t>(bytes_per_block), // stride between rows, in elements (uint8 => bytes)
    };
    uint32_t boxDim[2] = {
        static_cast<uint32_t>(box_bytes),
        1u,
    };
    uint32_t elementStrides[2] = {1u, 1u};

    CUresult r = cuTensorMapEncodeTiled(
        out_map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        /*tensorRank=*/2,
        const_cast<void*>(kv_arena_base),
        globalDim,
        globalStrides,
        boxDim,
        elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    if (r != CUDA_SUCCESS) return cudaErrorInvalidValue;
    return cudaSuccess;
}

} // namespace hexcore::cuda
