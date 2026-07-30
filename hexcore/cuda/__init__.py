"""hexcore.cuda -- torch bindings for HexCore's paged attention kernels.

Requires: a CUDA-capable GPU, the CUDA toolkit, and `torch` built with
CUDA support. Build with:

    pip install torch  # CUDA build appropriate for your GPU
    pip install -e .[cuda]

This submodule's compiled extension (`_hexcore_cuda`, built from
hexcore/cuda/torch_ext.cpp) was NOT built or tested as part of this
change -- the environment used to write this code had no CUDA
toolkit and no GPU. See BUILD_AND_TEST.md in this directory for the
steps to build and smoke-test it for real.
"""

try:
    from hexcore.cuda._hexcore_cuda import paged_attention_decode  # noqa: F401
    __all__ = ["paged_attention_decode"]
except ImportError as e:  # pragma: no cover - exercised whenever CUDA isn't built
    _import_error = e

    def paged_attention_decode(*_args, **_kwargs):
        raise ImportError(
            "hexcore.cuda's compiled extension isn't built. This requires "
            "the CUDA toolkit + a CUDA-enabled torch install. Build it with "
            "`pip install -e .[cuda]` on a machine with a GPU. "
            f"(underlying import error: {_import_error})"
        )

    __all__ = ["paged_attention_decode"]
