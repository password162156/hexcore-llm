# Building & testing `hexcore.cuda` (the torch CUDA extension)

`hexcore/cuda/torch_ext.cpp` binds HexCore's paged attention CUDA
kernels as a PyTorch extension. **This has not been compiled or run
anywhere** — it was written in a sandbox with no `nvcc`, no GPU, and no
CUDA-enabled `torch` install. Everything else in this package
(`hexcore.host`, the pybind11 module) *was* built and tested for real;
this piece is the one exception. Treat it as a first draft.

## Prerequisites

- An NVIDIA GPU, driver installed (`nvidia-smi` works)
- CUDA toolkit matching your `torch` build (check `torch.version.cuda`)
- `pip install torch` (CUDA build for your platform)

## Build

```bash
pip install -e .[cuda] --config-settings="--with-cuda"
# or directly:
HEXCORE_BUILD_CUDA=1 python setup.py build_ext --inplace --with-cuda
```

If this fails, the most likely first issues, in order of likelihood:

1. **Header mismatch** between `torch_ext.cpp`'s field access
   (`common.kv_arena_base`, `params.q`, etc.) and the actual struct
   layout in `include/hexcore/cuda/paged_attention_kernel.cuh` — these
   were hand-matched by reading the header, not verified by a compiler.
   Fix by comparing field names 1:1 against the `.cuh` file.
2. **`at::Half` vs `__half` reinterpret_cast** — this pattern is
   standard in torch extensions but depends on ABI details that vary
   by torch version; if it doesn't compile, switch to
   `q.data_ptr<c10::Half>()` and check torch's own examples in
   `torch/extension.h`.
3. **`CUtensorMap` type** not being visible — `paged_attention_kernel.cuh`
   includes `<cuda.h>` for it; make sure your CUDA toolkit version
   actually defines `CUtensorMap` (added in CUDA 12.0+ for Hopper TMA).

## Smoke test (write this once it builds)

There is no `test_torch_ext.py` yet — writing one against fabricated
tensors was not useful without being able to run it and see whether
the output is *correct* (not just "didn't crash"), which needs a real
comparison against a reference (naive/unpaged) attention implementation
on the same GPU. Recommended first test once you can build:

1. Allocate a tiny KV arena (1 layer, 1 kv head, block_size=16,
   FP16 — the simplest path, skips quantization entirely).
2. Fill it with a known K/V pattern (e.g. via `hexcore.host`'s
   allocator for block bookkeeping + a manual `cudaMemcpy`/torch
   tensor write for the actual K/V values).
3. Run `hexcore.cuda.paged_attention_decode` and compare its output
   against `torch.nn.functional.scaled_dot_product_attention` computed
   on the same (unpaged) K/V tensors for a single query.
4. Only after FP16 matches bit-for-bit-ish (within fp16 tolerance),
   move on to INT4/INT2 and check the cross-check test
   (`ctest -R cuda_host_layout_cross_check`) passes first — an
   INT4 mismatch there will look like an attention bug here otherwise.
