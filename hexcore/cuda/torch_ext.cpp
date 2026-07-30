// hexcore/cuda/torch_ext.cpp
//
// torch C++ extension exposing HexCore's paged attention CUDA kernels
// (src/cuda/paged_attention_kernel.cu) as callable PyTorch ops.
//
// *** THIS FILE COULD NOT BE COMPILED OR TESTED IN THIS SESSION. ***
// The sandbox this was authored in has no CUDA toolkit (no nvcc,
// no cuda_runtime.h) and no libtorch/torch Python package with CUDA
// support. Unlike every other file changed in this pass
// (kv_cache_config.hpp, paged_kv_cache.hpp, the host pybind11 module),
// this one is genuinely unverified -- treat it as a first draft that
// needs a real build+test pass on a CUDA machine before anyone relies
// on it, not as tested code like the rest of this session's output.
//
// See BUILD_AND_TEST.md in this directory for exact steps to build and
// smoke-test it once you have a CUDA GPU available.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "hexcore/cuda/paged_attention_kernel.cuh"
#include "hexcore/cuda/quant_layout.cuh"

namespace {

hexcore::cuda::KVPrecision precision_from_string(const std::string& s) {
    if (s == "fp16") return hexcore::cuda::KVPrecision::FP16;
    if (s == "int4") return hexcore::cuda::KVPrecision::INT4;
    if (s == "int2") return hexcore::cuda::KVPrecision::INT2;
    TORCH_CHECK(false, "unknown precision string '", s, "' (expected fp16, int4, or int2)");
}

void check_common_tensors(const torch::Tensor& q, const torch::Tensor& out,
                           const torch::Tensor& kv_arena,
                           const torch::Tensor& block_ids,
                           const torch::Tensor& seq_num_tokens) {
    TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
    TORCH_CHECK(out.is_cuda(), "out must be a CUDA tensor");
    TORCH_CHECK(kv_arena.is_cuda(), "kv_arena must be a CUDA tensor");
    TORCH_CHECK(block_ids.is_cuda(), "block_ids must be a CUDA tensor");
    TORCH_CHECK(seq_num_tokens.is_cuda(), "seq_num_tokens must be a CUDA tensor");

    TORCH_CHECK(q.scalar_type() == torch::kHalf, "q must be fp16");
    TORCH_CHECK(out.scalar_type() == torch::kHalf, "out must be fp16");
    TORCH_CHECK(kv_arena.scalar_type() == torch::kUInt8, "kv_arena must be uint8 (raw packed bytes)");
    TORCH_CHECK(block_ids.scalar_type() == torch::kInt32, "block_ids must be int32");
    TORCH_CHECK(seq_num_tokens.scalar_type() == torch::kInt32, "seq_num_tokens must be int32");

    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(kv_arena.is_contiguous(), "kv_arena must be contiguous");
    TORCH_CHECK(block_ids.is_contiguous(), "block_ids must be contiguous");
}

} // namespace

// Decode-step paged attention: one query token per sequence.
//
// q:              [num_active_seqs, num_q_heads, head_dim] fp16
// out:             same shape as q, written in place
// kv_arena:        [num_phys_blocks * bytes_per_block] uint8, raw packed KV arena
// block_ids:       [num_seqs, max_logical_blocks_per_seq] int32 (flattened, matches DeviceBlockTable)
// seq_num_tokens:  [num_seqs] int32
// seq_indices:     [num_active_seqs] int32, which row of block_ids/seq_num_tokens each active seq uses
void paged_attention_decode(
        torch::Tensor q,
        torch::Tensor out,
        torch::Tensor kv_arena,
        torch::Tensor block_ids,
        torch::Tensor seq_num_tokens,
        torch::Tensor seq_indices,
        int64_t bytes_per_block,
        int64_t layer_head_stride,
        int64_t layer,
        int64_t num_layers,
        int64_t num_kv_heads,
        int64_t block_size,
        int64_t quant_group_size,
        const std::string& precision,
        double softmax_scale) {
    check_common_tensors(q, out, kv_arena, block_ids, seq_num_tokens);
    TORCH_CHECK(seq_indices.is_cuda() && seq_indices.scalar_type() == torch::kInt32,
                "seq_indices must be a CUDA int32 tensor");
    TORCH_CHECK(q.size(-1) == hexcore::cuda::kHeadDim,
                "q's last dim (", q.size(-1), ") must equal kHeadDim (",
                hexcore::cuda::kHeadDim, ")");

    hexcore::cuda::PagedAttentionCommonParams common{};
    common.kv_arena_base = kv_arena.data_ptr<uint8_t>();
    common.block_table.block_ids = block_ids.data_ptr<int32_t>();
    common.block_table.seq_num_tokens = seq_num_tokens.data_ptr<int32_t>();
    common.block_table.max_logical_blocks_per_seq =
        static_cast<int32_t>(block_ids.size(1));
    common.bytes_per_block = static_cast<size_t>(bytes_per_block);
    common.layer_head_stride = static_cast<size_t>(layer_head_stride);
    common.layer = static_cast<int32_t>(layer);
    common.num_layers = static_cast<int32_t>(num_layers);
    common.num_kv_heads = static_cast<int32_t>(num_kv_heads);
    common.num_q_heads = static_cast<int32_t>(q.size(1));
    common.head_dim = static_cast<int32_t>(q.size(-1));
    common.block_size = static_cast<int32_t>(block_size);
    common.quant_group_size = static_cast<int32_t>(quant_group_size);
    common.precision = precision_from_string(precision);
    common.scale = static_cast<float>(softmax_scale);
    common.kv_arena_tensor_map = nullptr; // sm_90 TMA path not wired yet (see .cu file)

    hexcore::cuda::PagedAttentionDecodeParams params{};
    params.q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
    params.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    params.seq_indices = seq_indices.data_ptr<int32_t>();
    params.num_active_seqs = static_cast<int32_t>(seq_indices.size(0));
    params.common = common;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = hexcore::cuda::launch_paged_attention_decode(params, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_paged_attention_decode failed: ",
                cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attention_decode", &paged_attention_decode,
          "HexCore paged attention decode step (CUDA)",
          py::arg("q"), py::arg("out"), py::arg("kv_arena"),
          py::arg("block_ids"), py::arg("seq_num_tokens"), py::arg("seq_indices"),
          py::arg("bytes_per_block"), py::arg("layer_head_stride"),
          py::arg("layer"), py::arg("num_layers"), py::arg("num_kv_heads"),
          py::arg("block_size"), py::arg("quant_group_size"),
          py::arg("precision"), py::arg("softmax_scale"));
}
