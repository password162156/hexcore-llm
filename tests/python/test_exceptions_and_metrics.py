"""python/tests/test_exceptions_and_metrics.py

Exercises the new custom exceptions, noexcept try_* status-code API,
and MetricsCollector bindings against the real compiled extension.
"""
import pytest

from hexcore.host import (
    HexcoreException,
    HexcoreInvalidBlockException,
    HexcoreOOMException,
    HexcoreStatus,
    KVCacheConfig,
    KVPrecision,
    MetricsCollector,
    PagedKVCache,
)


def make_config():
    cfg = KVCacheConfig()
    cfg.precision = KVPrecision.INT4
    cfg.head_dim = 128
    cfg.group_size = 32
    cfg.num_layers = 2
    cfg.num_kv_heads = 4
    cfg.block_size = 16
    return cfg


def test_oom_exception_type_and_hierarchy():
    cache = PagedKVCache(make_config(), num_phys_blocks=1)
    cache.begin_sequence(1)
    with pytest.raises(HexcoreOOMException):
        cache.grow_sequence_or_throw(1, 9999)
    # Also catchable via the common base, like the C++ side.
    with pytest.raises(HexcoreException):
        cache.grow_sequence_or_throw(1, 9999)


def test_invalid_block_exception_type_and_hierarchy():
    cache = PagedKVCache(make_config(), num_phys_blocks=4)
    cache.begin_sequence(1)
    with pytest.raises(HexcoreInvalidBlockException):
        cache.refcount(999)
    with pytest.raises(HexcoreException):
        cache.share_block(1, 999)


def test_try_api_never_raises():
    cache = PagedKVCache(make_config(), num_phys_blocks=1)

    assert cache.try_begin_sequence(1) == HexcoreStatus.OK
    assert cache.try_begin_sequence(1) == HexcoreStatus.SEQUENCE_ALREADY_EXISTS
    assert cache.try_grow_sequence(999, 1) == HexcoreStatus.UNKNOWN_SEQUENCE
    assert cache.try_grow_sequence(1, 1) == HexcoreStatus.OK
    assert cache.try_grow_sequence(1, 9999) == HexcoreStatus.OUT_OF_MEMORY
    assert cache.try_share_block(1, 999) == HexcoreStatus.INVALID_BLOCK_ID
    assert cache.try_end_sequence(1) == HexcoreStatus.OK
    assert cache.try_end_sequence(1) == HexcoreStatus.UNKNOWN_SEQUENCE


def test_metrics_wired_into_cache():
    metrics = MetricsCollector()
    cache = PagedKVCache(make_config(), num_phys_blocks=8, metrics=metrics)

    assert metrics.active_block_count() == 0
    cache.begin_sequence(1)
    cache.grow_sequence(1, 16)  # fresh block -> miss
    assert metrics.active_block_count() == 1
    assert metrics.cache_misses() == 1
    assert metrics.cache_hits() == 0

    shared = cache.blocks_for(1)[0]
    cache.begin_sequence(2)
    cache.share_block(2, shared)  # reuse -> hit
    assert metrics.cache_hits() == 1
    assert 0.49 < metrics.hit_rate() < 0.51

    cache.end_sequence(1)
    assert metrics.active_block_count() == 1  # seq 2 still holds it
    cache.end_sequence(2)
    assert metrics.active_block_count() == 0


def test_metrics_standalone_object_works_independently():
    m = MetricsCollector()
    m.record_cache_hit()
    m.record_cache_hit()
    m.record_cache_miss()
    assert m.cache_hits() == 2
    assert m.cache_misses() == 1
    assert abs(m.hit_rate() - 2 / 3) < 1e-9
    m.reset()
    assert m.cache_hits() == 0
    assert m.hit_rate() == 0.0


def test_cache_without_metrics_still_works():
    cache = PagedKVCache(make_config(), num_phys_blocks=4)  # no metrics arg
    cache.begin_sequence(1)
    assert cache.grow_sequence(1, 16) is True
    assert cache.metrics() is None
