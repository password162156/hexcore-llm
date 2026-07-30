#include "hexcore/cuda/quant_layout.cuh"
#include "hexcore/cuda/paged_attention_kernel.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <algorithm>

using namespace hexcore::cuda;

#define CUDA_CHECK(expr)                                                                   \
    do {                                                                                    \
        cudaError_t _e = (expr);                                                            \
        if (_e != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,  \
                          cudaGetErrorString(_e));                                          \
            std::exit(1);                                                                   \
        }                                                                                    \
    } while (0)

namespace {

int g_failures = 0;
void report(const char* name, bool ok, const std::string& d = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, d.empty() ? "" : " -- ", d.c_str());
    if (!ok) ++g_failures;
}

std::vector<float> random_vec(size_t n, std::mt19937& rng, float lo = -2.0f, float hi = 2.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}
std::vector<__half> to_half(const std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}
std::vector<float> to_float(const std::vector<__half>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = __half2float(v[i]);
    return f;
}

void cpu_reference_attention(int num_tokens, int head_dim, const std::vector<float>& q,
                              const std::vector<float>& k_all, const std::vector<float>& v_all,
                              float scale, std::vector<float>& out) {
    std::vector<double> scores(num_tokens);
    double max_score = -1e300;
    for (int t = 0; t < num_tokens; ++t) {
        double dot = 0.0;
        for (int e = 0; e < head_dim; ++e) dot += static_cast<double>(q[e]) * k_all[static_cast<size_t>(t) * head_dim + e];
        scores[t] = dot * scale;
        max_score = std::max(max_score, scores[t]);
    }
    std::vector<double> w(num_tokens);
    double sum = 0.0;
    for (int t = 0; t < num_tokens; ++t) { w[t] = std::exp(scores[t] - max_score); sum += w[t]; }
    out.assign(head_dim, 0.0f);
    for (int e = 0; e < head_dim; ++e) {
        double acc = 0.0;
        for (int t = 0; t < num_tokens; ++t) acc += w[t] * v_all[static_cast<size_t>(t) * head_dim + e];
        out[e] = static_cast<float>(acc / sum);
    }
}

// ---------------------------------------------------------------------
// Shared scenario builder: a small paged-KV arena with 2 sequences,
// used by both the decode test and the prefill-chunk test so their
// ground truth is directly comparable in the interleave test.
// ---------------------------------------------------------------------
struct Scenario {
    int32_t head_dim = 128, block_size = 16, group_size = 32;
    int32_t num_kv_heads = 2, num_q_heads = 4, qhpg = 2;
    int32_t num_layers = 1, layer = 0;
    float scale;
    KVPrecision precision;

    std::vector<int32_t> seq_num_tokens = {37, 21};
    std::vector<std::vector<int32_t>> seq_phys_blocks = {{0, 1, 2}, {3, 4}};
    int32_t max_logical_blocks = 3;
    int32_t num_phys_blocks = 5;

    size_t bytes_per_vec, layer_head_stride, bytes_per_block;
    uint8_t* d_arena = nullptr;
    int32_t* d_block_ids = nullptr;
    int32_t* d_num_tokens = nullptr;

    // ground_truth[seq][kv_head] -> [num_tokens_valid, head_dim]
    std::vector<std::vector<std::vector<float>>> gt_k, gt_v;

    void build(KVPrecision prec, std::mt19937& rng) {
        precision = prec;
        scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        bytes_per_vec = bytes_per_token_vector(precision, head_dim, group_size);
        layer_head_stride = static_cast<size_t>(block_size) * bytes_per_vec;
        bytes_per_block = 2ULL * num_layers * num_kv_heads * layer_head_stride;

        CUDA_CHECK(cudaMalloc(&d_arena, bytes_per_block * num_phys_blocks));
        CUDA_CHECK(cudaMemset(d_arena, 0, bytes_per_block * num_phys_blocks));

        const int32_t num_seqs = static_cast<int32_t>(seq_num_tokens.size());
        gt_k.assign(num_seqs, std::vector<std::vector<float>>(num_kv_heads));
        gt_v.assign(num_seqs, std::vector<std::vector<float>>(num_kv_heads));

        for (int32_t s = 0; s < num_seqs; ++s) {
            int32_t remaining = seq_num_tokens[s];
            for (size_t lb = 0; lb < seq_phys_blocks[s].size(); ++lb) {
                const int32_t phys = seq_phys_blocks[s][lb];
                const int32_t tokens_in_block = std::min<int32_t>(block_size, remaining);
                remaining -= tokens_in_block;
                for (int32_t kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
                    for (int is_v = 0; is_v < 2; ++is_v) {
                        std::vector<float> block_f = random_vec(static_cast<size_t>(block_size) * head_dim, rng);
                        std::vector<__half> block_h = to_half(block_f);
                        __half* d_src = nullptr;
                        CUDA_CHECK(cudaMalloc(&d_src, block_h.size() * sizeof(__half)));
                        CUDA_CHECK(cudaMemcpy(d_src, block_h.data(), block_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

                        const size_t plane_idx = (static_cast<size_t>(layer) * num_kv_heads + kv_head) * 2 + is_v;
                        uint8_t* dst = d_arena + static_cast<size_t>(phys) * bytes_per_block + plane_idx * layer_head_stride;
                        CUDA_CHECK(launch_quantize_kv(d_src, dst, bytes_per_vec, block_size, head_dim, group_size, precision, 0));
                        CUDA_CHECK(cudaDeviceSynchronize());

                        __half* d_rt = nullptr;
                        CUDA_CHECK(cudaMalloc(&d_rt, block_h.size() * sizeof(__half)));
                        CUDA_CHECK(launch_dequantize_kv(dst, bytes_per_vec, d_rt, block_size, head_dim, group_size, precision, 0));
                        CUDA_CHECK(cudaDeviceSynchronize());
                        std::vector<__half> rt_h(block_h.size());
                        CUDA_CHECK(cudaMemcpy(rt_h.data(), d_rt, rt_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                        std::vector<float> rt_f = to_float(rt_h);

                        auto& dst_vec = is_v ? gt_v[s][kv_head] : gt_k[s][kv_head];
                        for (int32_t t = 0; t < tokens_in_block; ++t)
                            for (int32_t e = 0; e < head_dim; ++e)
                                dst_vec.push_back(rt_f[static_cast<size_t>(t) * head_dim + e]);

                        cudaFree(d_src);
                        cudaFree(d_rt);
                    }
                }
            }
        }

        std::vector<int32_t> h_block_ids(static_cast<size_t>(num_seqs) * max_logical_blocks, -1);
        for (int32_t s = 0; s < num_seqs; ++s)
            for (size_t lb = 0; lb < seq_phys_blocks[s].size(); ++lb)
                h_block_ids[static_cast<size_t>(s) * max_logical_blocks + lb] = seq_phys_blocks[s][lb];

        CUDA_CHECK(cudaMalloc(&d_block_ids, h_block_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_num_tokens, seq_num_tokens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_block_ids, h_block_ids.data(), h_block_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_num_tokens, seq_num_tokens.data(), seq_num_tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    PagedAttentionCommonParams common() const {
        PagedAttentionCommonParams c{};
        c.kv_arena_base = d_arena;
        c.block_table = DeviceBlockTable{d_block_ids, d_num_tokens, max_logical_blocks};
        c.bytes_per_block = bytes_per_block;
        c.layer_head_stride = layer_head_stride;
        c.layer = layer;
        c.num_layers = num_layers;
        c.num_kv_heads = num_kv_heads;
        c.num_q_heads = num_q_heads;
        c.head_dim = head_dim;
        c.block_size = block_size;
        c.quant_group_size = group_size;
        c.precision = precision;
        c.scale = scale;
        c.kv_arena_tensor_map = nullptr;
        return c;
    }

    void destroy() {
        cudaFree(d_arena);
        cudaFree(d_block_ids);
        cudaFree(d_num_tokens);
    }
};

void test_decode(KVPrecision precision, const char* name, float tolerance, cudaStream_t stream) {
    std::mt19937 rng(11);
    Scenario sc;
    sc.build(precision, rng);

    const int32_t num_seqs = static_cast<int32_t>(sc.seq_num_tokens.size());
    std::vector<float> q_f = random_vec(static_cast<size_t>(num_seqs) * sc.num_q_heads * sc.head_dim, rng, -1.0f, 1.0f);
    std::vector<__half> q_h = to_half(q_f);
    __half *d_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_out, q_h.size() * sizeof(__half)));

    std::vector<int32_t> h_seq_indices = {0, 1};
    int32_t* d_seq_indices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seq_indices, h_seq_indices.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_seq_indices, h_seq_indices.data(), h_seq_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    PagedAttentionDecodeParams params{};
    params.q = d_q;
    params.out = d_out;
    params.seq_indices = d_seq_indices;
    params.num_active_seqs = static_cast<int32_t>(h_seq_indices.size());
    params.common = sc.common();

    CUDA_CHECK(launch_paged_attention_decode(params, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> out_h(q_h.size());
    CUDA_CHECK(cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> out_f = to_float(out_h);

    float max_err = 0.0f;
    bool ok = true;
    for (int32_t s = 0; s < num_seqs; ++s) {
        for (int32_t qh = 0; qh < sc.num_q_heads; ++qh) {
            const int32_t kv_head = qh / sc.qhpg;
            std::vector<float> q_vec(q_f.begin() + (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim,
                                      q_f.begin() + (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim + sc.head_dim);
            std::vector<float> ref;
            cpu_reference_attention(sc.seq_num_tokens[s], sc.head_dim, q_vec, sc.gt_k[s][kv_head], sc.gt_v[s][kv_head], sc.scale, ref);
            for (int32_t e = 0; e < sc.head_dim; ++e) {
                const size_t idx = (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim + e;
                const float err = std::fabs(out_f[idx] - ref[e]);
                max_err = std::max(max_err, err);
                if (err > tolerance) ok = false;
            }
        }
    }
    report(name, ok, "max_err=" + std::to_string(max_err));

    cudaFree(d_q); cudaFree(d_out); cudaFree(d_seq_indices);
    sc.destroy();
}

void test_prefill_chunk(KVPrecision precision, const char* name, float tolerance, cudaStream_t stream) {
    std::mt19937 rng(22);
    Scenario sc;
    sc.build(precision, rng);

    // Chunk: 4 query tokens total, at different causal positions,
    // possibly spanning both sequences, to exercise causal masking.
    struct QSpec { int32_t seq; int32_t pos; };
    std::vector<QSpec> chunk = {
        {0, 0},   // sees only token 0
        {0, 15},  // sees tokens [0,15] -- exactly one full block
        {0, 36},  // sees the full 37-token history (last valid token)
        {1, 20},  // sees the full 21-token history of seq 1
    };
    const int32_t num_q = static_cast<int32_t>(chunk.size());

    std::vector<float> q_f = random_vec(static_cast<size_t>(num_q) * sc.num_q_heads * sc.head_dim, rng, -1.0f, 1.0f);
    std::vector<__half> q_h = to_half(q_f);
    __half *d_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_q, q_h.data(), q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_out, q_h.size() * sizeof(__half)));

    std::vector<int32_t> h_seq_idx(num_q), h_pos(num_q);
    for (int32_t i = 0; i < num_q; ++i) { h_seq_idx[i] = chunk[i].seq; h_pos[i] = chunk[i].pos; }
    int32_t *d_seq_idx = nullptr, *d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seq_idx, num_q * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, num_q * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_seq_idx, h_seq_idx.data(), num_q * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), num_q * sizeof(int32_t), cudaMemcpyHostToDevice));

    PagedAttentionPrefillChunkParams params{};
    params.q = d_q;
    params.out = d_out;
    params.seq_indices = d_seq_idx;
    params.query_abs_pos = d_pos;
    params.num_active_queries = num_q;
    params.common = sc.common();

    CUDA_CHECK(launch_paged_attention_prefill_chunk(params, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> out_h(q_h.size());
    CUDA_CHECK(cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> out_f = to_float(out_h);

    float max_err = 0.0f;
    bool ok = true;
    for (int32_t i = 0; i < num_q; ++i) {
        const int32_t causal_len = chunk[i].pos + 1;
        for (int32_t qh = 0; qh < sc.num_q_heads; ++qh) {
            const int32_t kv_head = qh / sc.qhpg;
            std::vector<float> q_vec(q_f.begin() + (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim,
                                      q_f.begin() + (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim + sc.head_dim);
            std::vector<float> ref;
            cpu_reference_attention(causal_len, sc.head_dim, q_vec, sc.gt_k[chunk[i].seq][kv_head], sc.gt_v[chunk[i].seq][kv_head], sc.scale, ref);
            for (int32_t e = 0; e < sc.head_dim; ++e) {
                const size_t idx = (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim + e;
                const float err = std::fabs(out_f[idx] - ref[e]);
                max_err = std::max(max_err, err);
                if (err > tolerance) ok = false;
            }
        }
    }
    report(name, ok, "max_err=" + std::to_string(max_err));

    cudaFree(d_q); cudaFree(d_out); cudaFree(d_seq_idx); cudaFree(d_pos);
    sc.destroy();
}

// Issues a prefill-chunk launch immediately followed by a decode launch
// on the SAME stream with no cudaStreamSynchronize (and no
// cudaDeviceSynchronize) between them, then checks both results are
// correct after a single sync at the end -- demonstrating that stream
// ordering alone (no host stall) is sufficient for correctness.
void test_interleave_no_stall(cudaStream_t stream) {
    std::mt19937 rng(33);
    Scenario sc;
    sc.build(KVPrecision::FP16, rng);

    const int32_t num_seqs = static_cast<int32_t>(sc.seq_num_tokens.size());
    std::vector<float> decode_q_f = random_vec(static_cast<size_t>(num_seqs) * sc.num_q_heads * sc.head_dim, rng, -1.0f, 1.0f);
    std::vector<__half> decode_q_h = to_half(decode_q_f);
    __half *d_decode_q = nullptr, *d_decode_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_decode_q, decode_q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_decode_q, decode_q_h.data(), decode_q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_decode_out, decode_q_h.size() * sizeof(__half)));
    std::vector<int32_t> h_seq_indices = {0, 1};
    int32_t* d_seq_indices = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seq_indices, h_seq_indices.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_seq_indices, h_seq_indices.data(), h_seq_indices.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    struct QSpec { int32_t seq; int32_t pos; };
    std::vector<QSpec> chunk = {{0, 10}, {1, 5}};
    const int32_t num_q = static_cast<int32_t>(chunk.size());
    std::vector<float> prefill_q_f = random_vec(static_cast<size_t>(num_q) * sc.num_q_heads * sc.head_dim, rng, -1.0f, 1.0f);
    std::vector<__half> prefill_q_h = to_half(prefill_q_f);
    __half *d_prefill_q = nullptr, *d_prefill_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_prefill_q, prefill_q_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_prefill_q, prefill_q_h.data(), prefill_q_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_prefill_out, prefill_q_h.size() * sizeof(__half)));
    std::vector<int32_t> h_pfx_seq(num_q), h_pfx_pos(num_q);
    for (int32_t i = 0; i < num_q; ++i) { h_pfx_seq[i] = chunk[i].seq; h_pfx_pos[i] = chunk[i].pos; }
    int32_t *d_pfx_seq = nullptr, *d_pfx_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pfx_seq, num_q * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pfx_pos, num_q * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_pfx_seq, h_pfx_seq.data(), num_q * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pfx_pos, h_pfx_pos.data(), num_q * sizeof(int32_t), cudaMemcpyHostToDevice));

    PagedAttentionPrefillChunkParams pfx{};
    pfx.q = d_prefill_q; pfx.out = d_prefill_out; pfx.seq_indices = d_pfx_seq; pfx.query_abs_pos = d_pfx_pos;
    pfx.num_active_queries = num_q; pfx.common = sc.common();

    PagedAttentionDecodeParams dec{};
    dec.q = d_decode_q; dec.out = d_decode_out; dec.seq_indices = d_seq_indices;
    dec.num_active_seqs = num_seqs; dec.common = sc.common();

    // Back-to-back launches, same stream, NO sync between them.
    CUDA_CHECK(launch_paged_attention_prefill_chunk(pfx, stream));
    CUDA_CHECK(launch_paged_attention_decode(dec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream)); // single sync at the very end

    std::vector<__half> pfx_out_h(prefill_q_h.size());
    std::vector<__half> dec_out_h(decode_q_h.size());
    CUDA_CHECK(cudaMemcpy(pfx_out_h.data(), d_prefill_out, pfx_out_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dec_out_h.data(), d_decode_out, dec_out_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> pfx_out_f = to_float(pfx_out_h);
    std::vector<float> dec_out_f = to_float(dec_out_h);

    const float tol = 0.02f;
    float max_err = 0.0f;
    bool ok = true;
    for (int32_t i = 0; i < num_q; ++i) {
        const int32_t causal_len = chunk[i].pos + 1;
        for (int32_t qh = 0; qh < sc.num_q_heads; ++qh) {
            const int32_t kv_head = qh / sc.qhpg;
            std::vector<float> q_vec(prefill_q_f.begin() + (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim,
                                      prefill_q_f.begin() + (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim + sc.head_dim);
            std::vector<float> ref;
            cpu_reference_attention(causal_len, sc.head_dim, q_vec, sc.gt_k[chunk[i].seq][kv_head], sc.gt_v[chunk[i].seq][kv_head], sc.scale, ref);
            for (int32_t e = 0; e < sc.head_dim; ++e) {
                const size_t idx = (static_cast<size_t>(i) * sc.num_q_heads + qh) * sc.head_dim + e;
                const float err = std::fabs(pfx_out_f[idx] - ref[e]);
                max_err = std::max(max_err, err);
                if (err > tol) ok = false;
            }
        }
    }
    for (int32_t s = 0; s < num_seqs; ++s) {
        for (int32_t qh = 0; qh < sc.num_q_heads; ++qh) {
            const int32_t kv_head = qh / sc.qhpg;
            std::vector<float> q_vec(decode_q_f.begin() + (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim,
                                      decode_q_f.begin() + (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim + sc.head_dim);
            std::vector<float> ref;
            cpu_reference_attention(sc.seq_num_tokens[s], sc.head_dim, q_vec, sc.gt_k[s][kv_head], sc.gt_v[s][kv_head], sc.scale, ref);
            for (int32_t e = 0; e < sc.head_dim; ++e) {
                const size_t idx = (static_cast<size_t>(s) * sc.num_q_heads + qh) * sc.head_dim + e;
                const float err = std::fabs(dec_out_f[idx] - ref[e]);
                max_err = std::max(max_err, err);
                if (err > tol) ok = false;
            }
        }
    }

    report("interleave_prefill_then_decode_same_stream_no_sync", ok, "max_err=" + std::to_string(max_err));

    cudaFree(d_decode_q); cudaFree(d_decode_out); cudaFree(d_seq_indices);
    cudaFree(d_prefill_q); cudaFree(d_prefill_out); cudaFree(d_pfx_seq); cudaFree(d_pfx_pos);
    sc.destroy();
}

void test_tma_descriptor_prep() {
    uint8_t* d_arena = nullptr;
    const int64_t num_blocks = 4;
    const int64_t bytes_per_block = 4096;
    CUDA_CHECK(cudaMalloc(&d_arena, num_blocks * bytes_per_block));
    CUtensorMap map{};
    cudaError_t e = create_kv_arena_tensor_map(d_arena, num_blocks, bytes_per_block, 1536, &map);
    // On pre-Hopper this correctly returns cudaErrorNotSupported; on
    // Hopper it should succeed. Either outcome is a PASS here -- this
    // test only checks the function doesn't crash/misbehave and
    // returns a sane status.
    const bool ok = (e == cudaSuccess) || (e == cudaErrorNotSupported);
    report("tma_descriptor_prep_no_crash", ok, std::string("status=") + cudaGetErrorString(e));
    cudaFree(d_arena);
}

} // namespace

int main() {
    int device_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "No CUDA device available (%s). This suite requires a real GPU.\n",
                     cudaGetErrorString(dev_err));
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running on: %s (sm_%d%d)\n\n", prop.name, prop.major, prop.minor);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_decode(KVPrecision::FP16, "decode_fp16", 0.02f, stream);
    test_decode(KVPrecision::INT4, "decode_int4", 0.15f, stream);
    test_prefill_chunk(KVPrecision::FP16, "prefill_chunk_fp16_causal", 0.02f, stream);
    test_prefill_chunk(KVPrecision::INT4, "prefill_chunk_int4_causal", 0.15f, stream);
    test_interleave_no_stall(stream);
    test_tma_descriptor_prep();

    cudaStreamDestroy(stream);

    std::printf("\n%d test(s) failed.\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
