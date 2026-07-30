"""hexcore -- Python bindings for HexCore's paged, quantized KV-cache.

Two sub-packages, split deliberately along the CUDA-dependency line:

  hexcore.host  -- the CPU-side block allocator (KVCacheConfig,
                    PagedKVCache). No GPU or CUDA toolkit required.
                    This is what a scheduler / control-plane process
                    uses to decide which physical blocks belong to
                    which sequence.

  hexcore.cuda  -- torch.Tensor-based bindings for the actual attention
                    kernels (launch_paged_attention_decode /
                    launch_paged_attention_prefill_chunk). Requires
                    libtorch + the CUDA toolkit + a GPU. NOT buildable
                    or testable in the sandbox this package was written
                    in (no nvcc, no GPU, no libtorch present) -- see
                    hexcore/cuda/torch_ext.cpp and
                    hexcore/cuda/BUILD_AND_TEST.md for the source and
                    exact instructions to build/verify it on a real
                    CUDA machine.

Typical usage (host side only, works anywhere):

    from hexcore.host import KVCacheConfig, KVPrecision, PagedKVCache

    cfg = KVCacheConfig()
    cfg.precision = KVPrecision.INT4
    cfg.head_dim = 128
    cfg.group_size = 32
    cfg.num_layers = 32
    cfg.num_kv_heads = 8
    cfg.block_size = 16
    cfg.validate()

    cache = PagedKVCache(cfg, num_phys_blocks=4096)
    cache.begin_sequence(seq_id=1)
    cache.grow_sequence(seq_id=1, new_num_tokens=17)
    table = cache.export_block_table([1])
"""

from hexcore import host  # noqa: F401

__all__ = ["host"]

try:
    from hexcore import cuda  # noqa: F401
    __all__.append("cuda")
except ImportError:
    # Expected on any machine without the compiled torch extension
    # (see hexcore/cuda/__init__.py for the explanatory error raised
    # if someone tries to actually USE hexcore.cuda without it built).
    pass
