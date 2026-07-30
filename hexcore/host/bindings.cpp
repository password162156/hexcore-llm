// hexcore/host/bindings.cpp
//
// pybind11 module exposing hexcore::host::KVCacheConfig and
// hexcore::host::PagedKVCache to Python. Deliberately has ZERO CUDA
// dependency (same reasoning as kv_cache_config.hpp itself): the
// scheduler/allocator logic in a real serving engine runs on the CPU,
// often in a Python control-plane thread, and shouldn't need a GPU
// present to import, unit-test, or fuzz.
//
// This is the piece that actually lets someone `pip install` HexCore
// and call `hexcore.host.PagedKVCache(...)` from Python instead of
// hand-writing C++ against the allocator. The GPU kernel launch
// bindings (torch extension) are a separate module -- see
// hexcore/cuda/torch_ext.cpp -- because they need CUDA/libtorch
// and could not be built or tested in this sandbox (no nvcc, no GPU,
// no libtorch installed). This host module WAS built and tested here;
// see tests/python/test_host_bindings.py.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "hexcore/host/exceptions.hpp"
#include "hexcore/host/kv_cache_config.hpp"
#include "hexcore/host/metrics.hpp"
#include "hexcore/host/paged_kv_cache.hpp"

namespace py = pybind11;
using namespace hexcore::host;

PYBIND11_MODULE(_hexcore_host, m) {
    m.doc() = "HexCore CPU-side KV-cache allocator bindings (no CUDA required)";

    py::enum_<HexcoreStatus>(m, "HexcoreStatus")
        .value("OK", HexcoreStatus::kOk)
        .value("OUT_OF_MEMORY", HexcoreStatus::kOutOfMemory)
        .value("INVALID_BLOCK_ID", HexcoreStatus::kInvalidBlockId)
        .value("UNKNOWN_SEQUENCE", HexcoreStatus::kUnknownSequence)
        .value("SEQUENCE_ALREADY_EXISTS", HexcoreStatus::kSequenceAlreadyExists)
        .value("INVALID_ARGUMENT", HexcoreStatus::kInvalidArgument)
        .value("UNKNOWN_ERROR", HexcoreStatus::kUnknownError);

    // Register the custom exception types so Python sees
    // hexcore.host.HexcoreOOMException / HexcoreInvalidBlockException
    // instead of a generic RuntimeError -- lets Python callers write
    // `except hexcore.host.HexcoreOOMException:` for the OOM-specific
    // retry/preempt path, same as the C++ side can catch by type.
    static py::exception<HexcoreException> py_hexcore_exc(m, "HexcoreException");
    static py::exception<HexcoreOOMException> py_oom_exc(m, "HexcoreOOMException", py_hexcore_exc.ptr());
    static py::exception<HexcoreInvalidBlockException> py_invalid_block_exc(
        m, "HexcoreInvalidBlockException", py_hexcore_exc.ptr());
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const HexcoreOOMException& e) {
            py::set_error(py_oom_exc, e.what());
        } catch (const HexcoreInvalidBlockException& e) {
            py::set_error(py_invalid_block_exc, e.what());
        } catch (const HexcoreException& e) {
            py::set_error(py_hexcore_exc, e.what());
        }
    });

    py::class_<MetricsCollector>(m, "MetricsCollector")
        .def(py::init<>())
        .def("record_cache_hit", &MetricsCollector::record_cache_hit)
        .def("record_cache_miss", &MetricsCollector::record_cache_miss)
        .def("cache_hits", &MetricsCollector::cache_hits)
        .def("cache_misses", &MetricsCollector::cache_misses)
        .def("hit_rate", &MetricsCollector::hit_rate)
        .def("set_active_block_count", &MetricsCollector::set_active_block_count)
        .def("active_block_count", &MetricsCollector::active_block_count)
        .def("allocation_count", &MetricsCollector::allocation_count)
        .def("avg_allocation_latency_us", &MetricsCollector::avg_allocation_latency_us)
        .def("min_allocation_latency_us", &MetricsCollector::min_allocation_latency_us)
        .def("max_allocation_latency_us", &MetricsCollector::max_allocation_latency_us)
        .def("reset", &MetricsCollector::reset)
        .def("__repr__", &MetricsCollector::to_string);

    py::enum_<KVPrecision>(m, "KVPrecision")
        .value("FP16", KVPrecision::FP16)
        .value("INT4", KVPrecision::INT4)
        .value("INT2", KVPrecision::INT2);

    py::class_<KVCacheConfig>(m, "KVCacheConfig")
        .def(py::init<>())
        .def_readwrite("precision", &KVCacheConfig::precision)
        .def_readwrite("head_dim", &KVCacheConfig::head_dim)
        .def_readwrite("group_size", &KVCacheConfig::group_size)
        .def_readwrite("num_layers", &KVCacheConfig::num_layers)
        .def_readwrite("num_kv_heads", &KVCacheConfig::num_kv_heads)
        .def_readwrite("block_size", &KVCacheConfig::block_size)
        .def("validate", &KVCacheConfig::validate)
        .def("bytes_per_token_vector", &KVCacheConfig::bytes_per_token_vector)
        .def("layer_head_stride", &KVCacheConfig::layer_head_stride)
        .def("bytes_per_block", &KVCacheConfig::bytes_per_block)
        .def("__repr__", [](const KVCacheConfig& c) {
            return "<KVCacheConfig head_dim=" + std::to_string(c.head_dim) +
                   " num_layers=" + std::to_string(c.num_layers) +
                   " num_kv_heads=" + std::to_string(c.num_kv_heads) +
                   " block_size=" + std::to_string(c.block_size) +
                   " bytes_per_block=" + std::to_string(c.bytes_per_block()) + ">";
        });

    py::class_<DeviceBlockTable>(m, "DeviceBlockTable")
        .def_readonly("block_ids", &DeviceBlockTable::block_ids)
        .def_readonly("seq_num_tokens", &DeviceBlockTable::seq_num_tokens)
        .def_readonly("max_logical_blocks_per_seq", &DeviceBlockTable::max_logical_blocks_per_seq)
        .def_readonly("num_seqs", &DeviceBlockTable::num_seqs);

    py::class_<PagedKVCache>(m, "PagedKVCache")
        .def(py::init<KVCacheConfig, int32_t>(), py::arg("config"), py::arg("num_phys_blocks"))
        .def(py::init([](KVCacheConfig cfg, int32_t n, MetricsCollector* metrics) {
                 return new PagedKVCache(std::move(cfg), n, metrics);
             }),
             py::arg("config"), py::arg("num_phys_blocks"), py::arg("metrics"),
             // metrics is not owned by PagedKVCache; keep the Python-side
             // MetricsCollector object alive at least as long as this
             // PagedKVCache (arg index 4 = metrics, since self is 1).
             py::keep_alive<1, 4>())
        .def("config", &PagedKVCache::config, py::return_value_policy::reference_internal)
        .def("metrics", &PagedKVCache::metrics, py::return_value_policy::reference_internal)
        .def("num_phys_blocks", &PagedKVCache::num_phys_blocks)
        .def("num_free_blocks", &PagedKVCache::num_free_blocks)
        .def("begin_sequence", &PagedKVCache::begin_sequence, py::arg("seq_id"))
        .def("try_begin_sequence", &PagedKVCache::try_begin_sequence, py::arg("seq_id"))
        .def("has_sequence", &PagedKVCache::has_sequence, py::arg("seq_id"))
        .def("grow_sequence", &PagedKVCache::grow_sequence,
             py::arg("seq_id"), py::arg("new_num_tokens"),
             "Returns False (allocates nothing) if not enough free physical blocks.")
        .def("grow_sequence_or_throw", &PagedKVCache::grow_sequence_or_throw,
             py::arg("seq_id"), py::arg("new_num_tokens"),
             "Like grow_sequence, but raises HexcoreOOMException instead of returning False.")
        .def("try_grow_sequence", &PagedKVCache::try_grow_sequence,
             py::arg("seq_id"), py::arg("new_num_tokens"))
        .def("truncate_sequence", &PagedKVCache::truncate_sequence,
             py::arg("seq_id"), py::arg("new_num_tokens"))
        .def("try_truncate_sequence", &PagedKVCache::try_truncate_sequence,
             py::arg("seq_id"), py::arg("new_num_tokens"))
        .def("end_sequence", &PagedKVCache::end_sequence, py::arg("seq_id"))
        .def("try_end_sequence", &PagedKVCache::try_end_sequence, py::arg("seq_id"))
        .def("share_block", &PagedKVCache::share_block, py::arg("seq_id"), py::arg("block_id"))
        .def("try_share_block", &PagedKVCache::try_share_block, py::arg("seq_id"), py::arg("block_id"))
        .def("refcount", &PagedKVCache::refcount, py::arg("block_id"))
        .def("blocks_for", &PagedKVCache::blocks_for, py::arg("seq_id"),
             py::return_value_policy::reference_internal)
        .def("num_tokens", &PagedKVCache::num_tokens, py::arg("seq_id"))
        .def("export_block_table", &PagedKVCache::export_block_table, py::arg("seq_ids"));
}
