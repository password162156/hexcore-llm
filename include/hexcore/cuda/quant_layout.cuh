// hexcore/cuda/quant_layout.cuh
//
// Per-token K/V vector packing format for HexCore's paged KV-cache, and
// the CUDA machinery to pack/unpack it. This header is the single
// source of truth for byte layout: both quant_layout.cu (the
// quantize/dequantize kernels) and paged_attention_kernel.cu (which
// dequantizes inline while computing attention) include ONLY this file
// for layout math, so the two can never disagree with each other.
//
// INTEGRATION STATUS: the byte layout defined here (packed codes,
// 16B-aligned, followed by float32 {scale, zero_point} pairs per group)
// is meant to match the CPU-side hexcore::host::KVCacheConfig in
// include/hexcore/host/kv_cache_config.hpp -- that header now exists
// (it didn't when this warning was first written) and is an
// INDEPENDENT re-derivation of this same math, specifically so the two
// can be diffed against each other instead of trusted by eye.
//
// The actual runtime cross-check lives in
// tests/cuda/test_layout_cross_check.cu (CMake target
// `cuda_host_layout_cross_check`): it calls both
// `hexcore::cuda::bytes_per_token_vector(...)` and
// `hexcore::host::bytes_per_token_vector(...)` for every (precision,
// head_dim, group_size) combination in the deploy matrix and fails
// loudly on any mismatch.
//
// THIS HAS NOT BEEN RUN AGAINST A REAL CUDA TOOLCHAIN: it was written
// in a sandbox with no nvcc/GPU available, so it's been verified by
// inspection and by an independent host-only re-derivation
// (tests/host/test_layout_consistency.cpp, which passes) but not by
// actually invoking nvcc on this file. Run
// `ctest -R cuda_host_layout_cross_check` on a real CUDA machine before
// trusting this integration, and before adding any new (precision,
// head_dim, group_size) combination to production, add it to the
// deploy matrix in test_layout_cross_check.cu first.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace hexcore::cuda {

enum class KVPrecision : int32_t {
    FP16 = 0,
    INT4 = 1,
    INT2 = 2,
};

// Quantization group size is capped at 32 so that the quantize kernel's
// min/max reduction can be done with a single warp shuffle tree (no
// cross-warp shared-memory reduction needed). This matches the default
// group size used throughout HexCore Stage 1 (32) and the vast majority
// of practical KV quantization schemes (AWQ/GPTQ-style group sizes are
// almost always in {32, 64, 128}; 32 is supported here, larger group
// sizes would need a small extension to the reduction in quant_layout.cu
// -- flagged there with a comment at the exact spot to extend).
constexpr int kMaxQuantGroupSize = 32;

__host__ __device__ __forceinline__ int bits_for_precision(KVPrecision p) {
    switch (p) {
        case KVPrecision::INT4: return 4;
        case KVPrecision::INT2: return 2;
        default: return 16; // FP16: not bit-packed, handled separately
    }
}

__host__ __device__ __forceinline__ size_t round_up_16(size_t n) {
    return (n + 15) & ~static_cast<size_t>(15);
}

// Bytes needed for the bit-packed quantized codes of one K or V vector
// (head_dim elements), padded up to a 16-byte boundary so every vector's
// packed region starts and ends on a uint4-load-safe address.
__host__ __device__ __forceinline__ size_t packed_bytes_per_vector(KVPrecision precision, int head_dim) {
    if (precision == KVPrecision::FP16) {
        return round_up_16(static_cast<size_t>(head_dim) * sizeof(__half));
    }
    const int bits = bits_for_precision(precision);
    const size_t total_bits = static_cast<size_t>(head_dim) * static_cast<size_t>(bits);
    const size_t raw_bytes = (total_bits + 7) / 8;
    return round_up_16(raw_bytes);
}

// Bytes needed for the per-group {scale, zero_point} float32 metadata of
// one vector. Zero for FP16 (no quantization metadata).
__host__ __device__ __forceinline__ size_t meta_bytes_per_vector(KVPrecision precision, int head_dim, int group_size) {
    if (precision == KVPrecision::FP16) return 0;
    const int groups = head_dim / group_size; // caller must ensure divisibility (validated below)
    return static_cast<size_t>(groups) * 2 * sizeof(float);
}

// Total bytes for one K (or V) vector: packed codes + metadata, padded
// to 16 bytes so consecutive per-token vectors in the arena stay 16B
// aligned (required for the cooperative uint4 global->shared loads in
// paged_attention_kernel.cu).
__host__ __device__ __forceinline__ size_t bytes_per_token_vector(KVPrecision precision, int head_dim, int group_size) {
    const size_t packed = packed_bytes_per_vector(precision, head_dim);
    const size_t meta = meta_bytes_per_vector(precision, head_dim, group_size);
    return round_up_16(packed + meta);
}

__host__ __forceinline__ bool validate_quant_layout(KVPrecision precision, int head_dim, int group_size, const char** err) {
    if (head_dim <= 0) { *err = "head_dim must be positive"; return false; }
    if (precision == KVPrecision::FP16) return true;
    if (group_size <= 0 || group_size > kMaxQuantGroupSize) {
        *err = "group_size must be in (0, kMaxQuantGroupSize]";
        return false;
    }
    if ((group_size & (group_size - 1)) != 0) {
        *err = "group_size must be a power of two (required by the warp-shuffle min/max reduction)";
        return false;
    }
    if (head_dim % group_size != 0) {
        *err = "head_dim must be divisible by group_size";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------
// Device-side element access. `vector_base` points at the start of ONE
// token's packed region (i.e. already offset to the right block/layer/
// head/token/K-or-V location by the caller -- see
// paged_attention_kernel.cu for how that offset is computed).
// ---------------------------------------------------------------------

__device__ __forceinline__ uint8_t extract_int4_code(const uint8_t* __restrict__ packed, int elem_idx) {
    const int byte_idx = elem_idx >> 1;
    const uint8_t byte = packed[byte_idx];
    return (elem_idx & 1) ? (byte >> 4) : (byte & 0x0Fu);
}

__device__ __forceinline__ uint8_t extract_int2_code(const uint8_t* __restrict__ packed, int elem_idx) {
    const int byte_idx = elem_idx >> 2;
    const int shift = (elem_idx & 3) * 2;
    const uint8_t byte = packed[byte_idx];
    return (byte >> shift) & 0x03u;
}

__device__ __forceinline__ void pack_int4_code(uint8_t* __restrict__ packed, int elem_idx, uint8_t code) {
    const int byte_idx = elem_idx >> 1;
    if (elem_idx & 1) {
        packed[byte_idx] = static_cast<uint8_t>((packed[byte_idx] & 0x0Fu) | (code << 4));
    } else {
        packed[byte_idx] = static_cast<uint8_t>((packed[byte_idx] & 0xF0u) | (code & 0x0Fu));
    }
}

__device__ __forceinline__ void pack_int2_code(uint8_t* __restrict__ packed, int elem_idx, uint8_t code) {
    const int byte_idx = elem_idx >> 2;
    const int shift = (elem_idx & 3) * 2;
    const uint8_t mask = static_cast<uint8_t>(~(0x03u << shift));
    packed[byte_idx] = static_cast<uint8_t>((packed[byte_idx] & mask) | ((code & 0x03u) << shift));
}

// Affine dequantization: real = code * scale + zero_point.
// `meta` points at the first {scale, zero_point} float pair of this
// vector's metadata region (i.e. vector_base + packed_bytes_per_vector).
__device__ __forceinline__ float dequantize_element(
        KVPrecision precision,
        const uint8_t* __restrict__ packed,
        const float* __restrict__ meta,
        int elem_idx,
        int group_size) {
    if (precision == KVPrecision::FP16) {
        return __half2float(reinterpret_cast<const __half*>(packed)[elem_idx]);
    }
    const int group = elem_idx / group_size;
    const float scale = meta[group * 2 + 0];
    const float zero = meta[group * 2 + 1];
    const uint8_t code = (precision == KVPrecision::INT4)
        ? extract_int4_code(packed, elem_idx)
        : extract_int2_code(packed, elem_idx);
    return static_cast<float>(code) * scale + zero;
}

// ---------------------------------------------------------------------
// Batch quantize / dequantize kernels (host-launchable). These operate
// over a contiguous array of `num_vectors` independent head_dim-length
// vectors -- e.g. a freshly-computed FP16 K (or V) projection for a
// whole batch of tokens/heads, laid out as [num_vectors, head_dim].
// Output is written in HexCore's packed-per-token-vector arena format
// (see bytes_per_token_vector above), so the result of
// `launch_quantize_kv` can be memcpy'd (or written directly, if you
// pass the real arena pointer + correct stride) straight into a
// PagedKVCache block's K or V region for a given (layer, head).
// ---------------------------------------------------------------------

// dst_stride_bytes: byte stride between consecutive output vectors in
// dst (pass bytes_per_token_vector(...) if writing into a tightly
// packed staging buffer, or the arena's real per-token stride if
// writing directly into a PagedKVCache block).
cudaError_t launch_quantize_kv(
        const __half* d_src,           // [num_vectors, head_dim], row-major
        uint8_t* d_dst,                // packed output arena/staging buffer
        size_t dst_stride_bytes,
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream);

cudaError_t launch_dequantize_kv(
        const uint8_t* d_src,          // packed input arena/staging buffer
        size_t src_stride_bytes,
        __half* d_dst,                 // [num_vectors, head_dim], row-major
        int num_vectors,
        int head_dim,
        int group_size,
        KVPrecision precision,
        cudaStream_t stream);

} // namespace hexcore::cuda
