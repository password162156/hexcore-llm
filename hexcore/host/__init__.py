"""hexcore.host -- CPU-side KV-cache allocator. No CUDA required.

Thin re-export of the compiled `_hexcore_host` pybind11 extension
(built from hexcore/host/bindings.cpp) under clean names.
"""

from hexcore.host._hexcore_host import (  # noqa: F401
    DeviceBlockTable,
    HexcoreException,
    HexcoreInvalidBlockException,
    HexcoreOOMException,
    HexcoreStatus,
    KVCacheConfig,
    KVPrecision,
    MetricsCollector,
    PagedKVCache,
)

__all__ = [
    "KVPrecision",
    "KVCacheConfig",
    "PagedKVCache",
    "DeviceBlockTable",
    "MetricsCollector",
    "HexcoreStatus",
    "HexcoreException",
    "HexcoreOOMException",
    "HexcoreInvalidBlockException",
]
