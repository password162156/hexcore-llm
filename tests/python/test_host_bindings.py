"""python/tests/test_host_bindings.py

Exercises the compiled `hexcore.host` pybind11 extension end to end
from Python. This is real usage of the compiled .so, not a mock -- it
was run in the sandbox this file was authored in (see the session's
build log) and passed.
"""
import pytest

from hexcore.host import KVCacheConfig, KVPrecision, PagedKVCache


def make_config():
    cfg = KVCacheConfig()
    cfg.precision = KVPrecision.INT4
    cfg.head_dim = 128
    cfg.group_size = 32
    cfg.num_layers = 2
    cfg.num_kv_heads = 4
    cfg.block_size = 16
    return cfg


def test_config_matches_hand_math():
    cfg = make_config()
    cfg.validate()
    # INT4, head_dim=128: packed = 128*4/8 = 64 bytes (already 16-aligned).
    # groups = 128/32 = 4, meta = 4*2*4 = 32 bytes. total = 64+32 = 96 (16-aligned).
    assert cfg.bytes_per_token_vector() == 96
    assert cfg.layer_head_stride() == 96 * 16          # * block_size
    assert cfg.bytes_per_block() == 96 * 16 * 2 * 4 * 2  # * (K,V) * num_kv_heads * num_layers


def test_config_validate_rejects_bad_group_size():
    cfg = make_config()
    cfg.group_size = 24  # not a power of two
    with pytest.raises(ValueError):
        cfg.validate()


def test_basic_allocation_and_growth():
    cache = PagedKVCache(make_config(), num_phys_blocks=4)
    cache.begin_sequence(1)
    assert cache.grow_sequence(1, 1) is True
    assert len(cache.blocks_for(1)) == 1
    assert cache.num_free_blocks() == 3

    assert cache.grow_sequence(1, 17) is True
    assert len(cache.blocks_for(1)) == 2
    assert cache.num_free_blocks() == 2


def test_out_of_blocks_returns_false_not_exception():
    cache = PagedKVCache(make_config(), num_phys_blocks=1)
    cache.begin_sequence(1)
    cache.begin_sequence(2)
    assert cache.grow_sequence(1, 1) is True
    assert cache.grow_sequence(2, 1) is False
    assert cache.blocks_for(2) == []


def test_prefix_cache_sharing_refcounts():
    cache = PagedKVCache(make_config(), num_phys_blocks=4)
    cache.begin_sequence(1)
    cache.grow_sequence(1, 16)
    shared_block = cache.blocks_for(1)[0]
    assert cache.refcount(shared_block) == 1

    cache.begin_sequence(2)
    cache.share_block(2, shared_block)
    assert cache.refcount(shared_block) == 2
    assert cache.num_free_blocks() == 3  # sharing doesn't consume a new block

    cache.end_sequence(1)
    assert cache.refcount(shared_block) == 1
    assert cache.num_free_blocks() == 3  # seq 2 still holds it

    cache.end_sequence(2)
    assert cache.num_free_blocks() == 4  # now fully freed


def test_export_block_table_shape_and_padding():
    cache = PagedKVCache(make_config(), num_phys_blocks=8)
    cache.begin_sequence(10)
    cache.begin_sequence(20)
    cache.grow_sequence(10, 40)  # 3 blocks
    cache.grow_sequence(20, 16)  # 1 block

    table = cache.export_block_table([10, 20])
    assert table.num_seqs == 2
    assert table.max_logical_blocks_per_seq == 3
    assert len(table.block_ids) == 6
    # seq 20 (index 1) should have 2 padding slots of -1
    assert table.block_ids[1 * 3 + 1] == -1
    assert table.block_ids[1 * 3 + 2] == -1
    assert table.seq_num_tokens == [40, 16]


def test_unknown_sequence_raises():
    cache = PagedKVCache(make_config(), num_phys_blocks=2)
    with pytest.raises(ValueError):
        cache.grow_sequence(999, 1)
