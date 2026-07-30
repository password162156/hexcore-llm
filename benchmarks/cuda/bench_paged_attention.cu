// benchmarks/cuda/bench_paged_attention.cu
//
// *** UNTESTED — no GPU or CUDA toolkit was available in the sandbox
// this was written in. This is a timing harness, not a result. ***
//
// Measures wall-clock latency of launch_paged_attention_decode using
// CUDA events, across a sweep of batch sizes and KV-cache lengths. It
// does NOT check output correctness (that's tests/cuda/test_phase_2_2.cpp's
// job) and does NOT compare against FlashAttention/vLLM -- doing that
// meaningfully requires matching their exact test harness/data
// layout, which needs to be done on a real GPU where the numbers can
// actually be sanity-checked, not guessed at here.
//
// BEFORE TRUSTING ANY NUMBER OUT OF THIS FILE:
//   1. Run `ctest -R cuda_host_layout_cross_check` first. A layout bug
//      there can make this benchmark "fast" by reading garbage instead
//      of real KV data (fewer cache misses than a correct run would have).
//   2. Run `ctest -R phase_2_2_correctness` to confirm output correctness
//      before trusting timing.
//   3. Compare against a reference at the SAME batch size / seq length /
//      precision -- these numbers are meaningless in isolation. vLLM
//      exposes `--enable-log-stats` throughput numbers, and PyTorch's
//      `torch.nn.functional.scaled_dot_product_attention` (unpaged, so
//      only a rough reference) can be timed the same way for an
//      apples-to-oranges-but-informative sanity check.
//
// Build (on a real CUDA machine): nvcc -O3 -std=c++20 -Iinclude
//   benchmarks/cuda/bench_paged_attention.cu -o bench_paged_attention

#include "hexcore/cuda/paged_attention_kernel.cuh"
#include "hexcore/cuda/quant_layout.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hexcore::cuda;

namespace {

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                     cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

struct BenchConfig {
    int32_t batch_size;
    int32_t seq_len;       // tokens per sequence currently in cache
    int32_t num_kv_heads;
    int32_t num_q_heads;
    int32_t num_layers;
    KVPrecision precision;
    const char* label;
};

// Allocates a KV arena and block table sized for one bench config,
// fills K/V with arbitrary-but-fixed data (correctness isn't the
// point here, only bandwidth/occupancy behavior), and times
// `iterations` back-to-back launches of the decode kernel.
double run_one(const BenchConfig& cfg, int iterations) {
    constexpr int32_t kBlockSize = 16;
    const int32_t group_size = (cfg.precision == KVPrecision::FP16) ? 32 : 32;
    const size_t bytes_per_vec = bytes_per_token_vector(cfg.precision, kHeadDim, group_size);
    const size_t layer_head_stride = bytes_per_vec * kBlockSize;
    const int32_t blocks_per_seq = (cfg.seq_len + kBlockSize - 1) / kBlockSize;
    const int32_t num_phys_blocks = cfg.batch_size * blocks_per_seq;
    const size_t bytes_per_block =
        layer_head_stride * 2 /*K,V*/ * cfg.num_kv_heads * cfg.num_layers;

    uint8_t* d_arena = nullptr;
    CUDA_CHECK(cudaMalloc(&d_arena, bytes_per_block * num_phys_blocks));
    CUDA_CHECK(cudaMemset(d_arena, 0x3C /* arbitrary fp16-ish bit pattern */,
                          bytes_per_block * num_phys_blocks));

    std::vector<int32_t> h_block_ids(cfg.batch_size * blocks_per_seq);
    std::vector<int32_t> h_seq_num_tokens(cfg.batch_size, cfg.seq_len);
    for (int32_t s = 0; s < cfg.batch_size; ++s)
        for (int32_t b = 0; b < blocks_per_seq; ++b)
            h_block_ids[s * blocks_per_seq + b] = s * blocks_per_seq + b;

    int32_t* d_block_ids = nullptr;
    int32_t* d_seq_num_tokens = nullptr;
    int32_t* d_seq_indices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_block_ids, h_block_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_num_tokens, h_seq_num_tokens.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_indices, cfg.batch_size * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_block_ids, h_block_ids.data(),
                          h_block_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq_num_tokens, h_seq_num_tokens.data(),
                          h_seq_num_tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_seq_indices(cfg.batch_size);
    for (int32_t i = 0; i < cfg.batch_size; ++i) h_seq_indices[i] = i;
    CUDA_CHECK(cudaMemcpy(d_seq_indices, h_seq_indices.data(),
                          cfg.batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));

    __half* d_q = nullptr;
    __half* d_out = nullptr;
    const size_t q_elems = static_cast<size_t>(cfg.batch_size) * cfg.num_q_heads * kHeadDim;
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_q, 0x3C, q_elems * sizeof(__half)));

    PagedAttentionDecodeParams params{};
    params.q = d_q;
    params.out = d_out;
    params.seq_indices = d_seq_indices;
    params.num_active_seqs = cfg.batch_size;
    params.common.kv_arena_base = d_arena;
    params.common.block_table.block_ids = d_block_ids;
    params.common.block_table.seq_num_tokens = d_seq_num_tokens;
    params.common.block_table.max_logical_blocks_per_seq = blocks_per_seq;
    params.common.bytes_per_block = bytes_per_block;
    params.common.layer_head_stride = layer_head_stride;
    params.common.layer = 0;
    params.common.num_layers = cfg.num_layers;
    params.common.num_kv_heads = cfg.num_kv_heads;
    params.common.num_q_heads = cfg.num_q_heads;
    params.common.head_dim = kHeadDim;
    params.common.block_size = kBlockSize;
    params.common.quant_group_size = group_size;
    params.common.precision = cfg.precision;
    params.common.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    params.common.kv_arena_tensor_map = nullptr;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // warmup
    for (int i = 0; i < 10; ++i) CUDA_CHECK(launch_paged_attention_decode(params, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) CUDA_CHECK(launch_paged_attention_decode(params, stream));
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    cudaFree(d_arena); cudaFree(d_block_ids); cudaFree(d_seq_num_tokens);
    cudaFree(d_seq_indices); cudaFree(d_q); cudaFree(d_out);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    return ms / iterations; // avg ms/launch
}

} // namespace

int main() {
    const std::vector<BenchConfig> configs = {
        {32,  512,  8, 32, 32, KVPrecision::FP16, "FP16  batch=32  seqlen=512"},
        {32,  512,  8, 32, 32, KVPrecision::INT4, "INT4  batch=32  seqlen=512"},
        {128, 2048, 8, 32, 32, KVPrecision::FP16, "FP16  batch=128 seqlen=2048"},
        {128, 2048, 8, 32, 32, KVPrecision::INT4, "INT4  batch=128 seqlen=2048"},
    };
    for (const auto& c : configs) {
        double avg_ms = run_one(c, /*iterations=*/100);
        std::printf("%-30s avg %.4f ms/decode-step\n", c.label, avg_ms);
    }
    return 0;
}
