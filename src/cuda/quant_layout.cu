// hexcore/cuda/quant_layout.cu
//
// Implementation of the batch quantize/dequantize kernels declared in
// quant_layout.cuh. See that header for the byte-layout contract this
// code produces/consumes.

#include "hexcore/cuda/quant_layout.cuh"
#include <cfloat>

namespace hexcore::cuda {

namespace {

// One CUDA block == one (vector, group) pair. blockDim.x == group_size
// (<= kMaxQuantGroupSize == 32, i.e. always a single warp -- this is
// what lets us use warp-shuffle-only min/max reduction with no shared
// memory or __syncthreads() needed for the reduction itself).
//
// EXTENSION POINT: to support group_size > 32, replace the single
// __shfl_xor_sync tree below with a two-level reduction (intra-warp
// shuffle, then a small shared-memory array combined across warps),
// and change the `blockDim.x == group_size` launch assumption in
// launch_quantize_kv() accordingly.
template <bool IS_INT4>
__global__ void quantize_kv_kernel_impl(
        const __half* __restrict__ src,
        uint8_t* __restrict__ dst,
        size_t dst_stride_bytes,
        int head_dim,
        int group_size) {
    const int vector_idx = blockIdx.x;
    const int group_idx = blockIdx.y;
    const int lane = threadIdx.x; // == index within the group, [0, group_size)

    const int elem_idx = group_idx * group_size + lane;
    const float x = __half2float(src[static_cast<size_t>(vector_idx) * head_dim + elem_idx]);

    // Warp-shuffle min/max reduction over exactly `group_size` lanes
    // (group_size is a power of two <= 32, so a full butterfly reduction
    // over log2(group_size) steps correctly reduces across the whole
    // group regardless of where in the physical warp it sits, AS LONG
    // AS group_size == blockDim.x, i.e. the whole block/warp IS the
    // group -- enforced by the host launcher).
    float local_min = x;
    float local_max = x;
    for (int offset = group_size / 2; offset > 0; offset >>= 1) {
        local_min = fminf(local_min, __shfl_xor_sync(0xFFFFFFFFu, local_min, offset, group_size));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset, group_size));
    }
    // Every lane now holds the group's true min/max.

    constexpr int kBits = IS_INT4 ? 4 : 2;
    constexpr int kMaxCode = (1 << kBits) - 1;

    float scale = (local_max - local_min) / static_cast<float>(kMaxCode);
    // Degenerate group (all values identical): avoid div-by-zero on
    // dequant; scale=0 with zero_point=local_min reproduces the exact
    // constant value for every code (0*0 + local_min == local_min).
    if (scale <= 0.0f) scale = 0.0f;
    const float zero_point = local_min;

    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int code_i = (scale > 0.0f)
        ? __float2int_rn((x - zero_point) * inv_scale)
        : 0;
    if (code_i < 0) code_i = 0;
    if (code_i > kMaxCode) code_i = kMaxCode;
    const uint8_t code = static_cast<uint8_t>(code_i);

    uint8_t* vec_dst = dst + static_cast<size_t>(vector_idx) * dst_stride_bytes;

    if constexpr (IS_INT4) {
        // 2 codes/byte: pack via a single shuffle with the neighboring
        // lane instead of shared memory, since the two lanes that share
        // a byte (2*i, 2*i+1) are always within the same warp here.
        if ((lane & 1) == 0) {
            const uint8_t partner_code = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, code_i, lane + 1, group_size));
            const int byte_idx = elem_idx >> 1;
            vec_dst[byte_idx] = static_cast<uint8_t>((code & 0x0Fu) | (partner_code << 4));
        }
    } else {
        // 4 codes/byte.
        if ((lane & 3) == 0) {
            const uint8_t c1 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, code_i, lane + 1, group_size));
            const uint8_t c2 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, code_i, lane + 2, group_size));
            const uint8_t c3 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, code_i, lane + 3, group_size));
            const int byte_idx = elem_idx >> 2;
            vec_dst[byte_idx] = static_cast<uint8_t>((code & 0x03u) | ((c1 & 0x03u) << 2) |
                                                       ((c2 & 0x03u) << 4) | ((c3 & 0x03u) << 6));
        }
    }

    if (lane == 0) {
        const size_t packed_bytes = packed_bytes_per_vector(
            IS_INT4 ? KVPrecision::INT4 : KVPrecision::INT2, head_dim);
        float* meta = reinterpret_cast<float*>(vec_dst + packed_bytes);
        meta[group_idx * 2 + 0] = scale;
        meta[group_idx * 2 + 1] = zero_point;
    }
}

__global__ void quantize_kv_kernel_fp16(
        const __half* __restrict__ src,
        uint8_t* __restrict__ dst,
        size_t dst_stride_bytes,
        int head_dim) {
    const int vector_idx = blockIdx.x;
    const int elem_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (elem_idx >= head_dim) return;
    __half* vec_dst = reinterpret_cast<__half*>(dst + static_cast<size_t>(vector_idx) * dst_stride_bytes);
    vec_dst[elem_idx] = src[static_cast<size_t>(vector_idx) * head_dim + elem_idx];
}

__global__ void dequantize_kv_kernel(
        const uint8_t* __restrict__ src,
        size_t src_stride_bytes,
        __half* __restrict__ dst,
        int head_dim,
        int group_size,
        KVPrecision precision) {
    const int vector_idx = blockIdx.x;
    const int elem_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (elem_idx >= head_dim) return;

    const uint8_t* vec_src = src + static_cast<size_t>(vector_idx) * src_stride_bytes;
    float value;
    if (precision == KVPrecision::FP16) {
        value = __half2float(reinterpret_cast<const __half*>(vec_src)[elem_idx]);
    } else {
        const size_t packed_bytes = packed_bytes_per_vector(precision, head_dim);
        const float* meta = reinterpret_cast<const float*>(vec_src + packed_bytes);
        value = dequantize_element(precision, vec_src, meta, elem_idx, group_size);
    }
    dst[static_cast<size_t>(vector_idx) * head_dim + elem_idx] = __float2half(value);
}

} // namespace

cudaError_t launch_quantize_kv(
        const __half* d_src,
        uint8_t* d_dst,
        size_t dst_stride_bytes,
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream) {
    const char* err = nullptr;
    if (!validate_quant_layout(precision, head_dim, group_size, &err)) {
        return cudaErrorInvalidValue;
    }
    if (num_vectors <= 0) return cudaErrorInvalidValue;

    if (precision == KVPrecision::FP16) {
        constexpr int kThreads = 256;
        dim3 grid(num_vectors, (head_dim + kThreads - 1) / kThreads);
        quantize_kv_kernel_fp16<<<grid, kThreads, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim);
        return cudaGetLastError();
    }

    const int num_groups = head_dim / group_size;
    dim3 grid(num_vectors, num_groups);
    dim3 block(group_size);
    if (precision == KVPrecision::INT4) {
        quantize_kv_kernel_impl<true><<<grid, block, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim, group_size);
    } else {
        quantize_kv_kernel_impl<false><<<grid, block, 0, stream>>>(d_src, d_dst, dst_stride_bytes, head_dim, group_size);
    }
    return cudaGetLastError();
}

cudaError_t launch_dequantize_kv(
        const uint8_t* d_src,
        size_t src_stride_bytes,
        __half* d_dst,
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream) {
    const char* err = nullptr;
    if (!validate_quant_layout(precision, head_dim, group_size, &err)) {
        return cudaErrorInvalidValue;
    }
    if (num_vectors <= 0) return cudaErrorInvalidValue;

    constexpr int kThreads = 256;
    dim3 grid(num_vectors, (head_dim + kThreads - 1) / kThreads);
    dequantize_kv_kernel<<<grid, kThreads, 0, stream>>>(
        d_src, src_stride_bytes, d_dst, head_dim, group_size, precision);
    return cudaGetLastError();
}

} // namespace hexcore::cuda
