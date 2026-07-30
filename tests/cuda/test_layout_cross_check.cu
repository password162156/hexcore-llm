// tests/cuda/test_layout_cross_check.cu
//
// THIS IS THE ACTUAL FIX for the risk flagged at the top of
// hexcore/cuda/quant_layout.cuh:
//
//   "the byte layout defined here ... has NOT been diffed byte-for-byte
//    against [the Stage 1 CPU header] in this session. Before pointing
//    this kernel at memory allocated by the Stage 1 PagedKVCache, add a
//    static_assert or runtime self-check comparing
//    hexcore::cuda::bytes_per_token_vector(...) against the CPU-side
//    KVCacheConfig::bytes_per_token_vector() for every (precision,
//    head_dim, group_size) combination you plan to deploy."
//
// This file is exactly that self-check. It is a small standalone host
// program (no kernel launch needed -- bytes_per_token_vector etc. are
// __host__ __device__, so they run on the CPU here too) that compares
// hexcore::cuda's layout math against hexcore::host's, for the full
// deploy matrix, and aborts loudly on any mismatch.
//
// BUILD/RUN: this requires the CUDA toolkit (nvcc) and its headers
// (cuda_runtime.h, cuda_fp16.h). It could NOT be compiled or run in the
// sandbox this was authored in (no nvcc, no GPU present). Build it with:
//
//   nvcc -std=c++20 -Iinclude tests/cuda/test_layout_cross_check.cu \
//        -o test_layout_cross_check && ./test_layout_cross_check
//
// or via CMake: it's registered as the `layout_cross_check` test target
// in CMakeLists.txt (only built when CUDA is available, i.e. always in
// this project, but flagged here since this specific file couldn't be
// exercised during this session).
//
// CI NOTE: this test should run on every PR that touches EITHER
// quant_layout.cuh OR kv_cache_config.hpp. If it starts failing, it
// means the two independently-written layout formulas have drifted
// apart -- that is exactly the silent-KV-corruption bug this test
// exists to catch before it reaches a GPU.

#include "hexcore/cuda/quant_layout.cuh"
#include "hexcore/host/kv_cache_config.hpp"

#include <cstdio>
#include <vector>

namespace {

// The full (precision, head_dim, group_size) deploy matrix. UPDATE
// THIS LIST whenever HexCore adds support for a new model shape or
// quantization config -- an untested combination here is an untested
// combination in production.
struct Config {
    hexcore::cuda::KVPrecision cuda_precision;
    hexcore::host::KVPrecision host_precision;
    int head_dim;
    int group_size;
    const char* label;
};

const std::vector<Config>& deploy_matrix() {
    static const std::vector<Config> matrix = {
        {hexcore::cuda::KVPrecision::FP16, hexcore::host::KVPrecision::FP16, 64,  32, "FP16 head_dim=64"},
        {hexcore::cuda::KVPrecision::FP16, hexcore::host::KVPrecision::FP16, 128, 32, "FP16 head_dim=128"},
        {hexcore::cuda::KVPrecision::INT4, hexcore::host::KVPrecision::INT4, 64,  32, "INT4 head_dim=64 group=32"},
        {hexcore::cuda::KVPrecision::INT4, hexcore::host::KVPrecision::INT4, 128, 32, "INT4 head_dim=128 group=32"},
        {hexcore::cuda::KVPrecision::INT4, hexcore::host::KVPrecision::INT4, 128, 16, "INT4 head_dim=128 group=16"},
        {hexcore::cuda::KVPrecision::INT2, hexcore::host::KVPrecision::INT2, 128, 32, "INT2 head_dim=128 group=32"},
    };
    return matrix;
}

} // namespace

int main() {
    int failures = 0;
    for (const Config& c : deploy_matrix()) {
        const size_t gpu_bytes = hexcore::cuda::bytes_per_token_vector(
            c.cuda_precision, c.head_dim, c.group_size);
        const size_t cpu_bytes = hexcore::host::bytes_per_token_vector(
            c.host_precision, c.head_dim, c.group_size);

        if (gpu_bytes != cpu_bytes) {
            failures++;
            std::fprintf(stderr,
                "LAYOUT MISMATCH [%s]: GPU says %zu bytes/token-vector, "
                "CPU says %zu bytes/token-vector. DO NOT DEPLOY -- this "
                "will silently corrupt the KV-cache arena.\n",
                c.label, gpu_bytes, cpu_bytes);
        } else {
            std::printf("OK [%s]: %zu bytes/token-vector (GPU/CPU agree)\n", c.label, gpu_bytes);
        }
    }

    if (failures > 0) {
        std::fprintf(stderr, "\n%d/%zu configs MISMATCHED. Fix quant_layout.cuh or "
                     "kv_cache_config.hpp before this build is allowed to deploy.\n",
                     failures, deploy_matrix().size());
        return 1;
    }
    std::printf("\nAll %zu configs agree between GPU and CPU layout math.\n", deploy_matrix().size());
    return 0;
}
