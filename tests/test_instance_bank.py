import numpy as np
import pytest
from farm_runtime.instance_bank import filter_instance_bank, validate_instance_bank


def test_final_allowlist_removes_rejected_ids_and_preserves_native_row_attributes():
    bank = dict(
        object_ids=np.array([2, 37, 185]),
        indptr=np.array([0, 2, 3, 5]),
        indices=np.array([0, 9, 2, 4, 7]),
        confidence=np.array([0.7, 0.8, 0.9, 0.6, 0.5]),
        timestamp_support=np.array([2, 3, 4, 3, 2], np.uint16),
    )
    filtered = filter_instance_bank(bank, [2, 37], source_count=10)
    assert filtered["object_ids"].tolist() == [2, 37]
    assert filtered["indices"].tolist() == [0, 9, 2]
    assert filtered["indptr"].tolist() == [0, 2, 3]
    assert filtered["timestamp_support"].tolist() == [2, 3, 4]
    empty = filter_instance_bank(bank, [], source_count=10)
    assert empty["indptr"].tolist() == [0] and len(empty["indices"]) == 0
    with pytest.raises(ValueError, match="missing"):
        filter_instance_bank(bank, [27], source_count=10)
    bank["indices"][4] = bank["indices"][0]
    with pytest.raises(ValueError, match="exclusive"):
        filter_instance_bank(bank, [2], source_count=10)


@pytest.mark.parametrize("id_dtype", [np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("ptr_dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_filter_preserves_owner_rows_empty_slots_dtypes_and_independent_arrays(id_dtype, ptr_dtype):
    rng = np.random.default_rng(481)
    for _ in range(15):
        count = int(rng.integers(0, 30))
        ids = np.sort(rng.choice(np.arange(500), count, replace=False)).astype(id_dtype)
        sizes = rng.integers(0, 25, count)
        rows = int(sizes.sum())
        bank = dict(object_ids=ids, indptr=np.r_[0, np.cumsum(sizes)].astype(ptr_dtype),
                    indices=rng.permutation(rows).astype(np.int32),
                    confidence=rng.random(rows).astype(np.float32),
                    timestamp_support=rng.integers(0, 8, rows, dtype=np.uint16))
        before = {key: values.tobytes() for key, values in bank.items()}
        validate_instance_bank(bank, source_count=max(1, rows))
        for allowed in (ids, [], ids[::2], np.repeat(ids[1::3], 2)):
            result = filter_instance_bank(bank, allowed, source_count=max(1, rows))
            assert result["object_ids"].tolist() == sorted(set(map(int, allowed)))
            assert result["object_ids"].dtype == np.int32
            assert result["indptr"].dtype == np.int64
            for slot, oid in enumerate(result["object_ids"]):
                original_slot = int(np.flatnonzero(ids == oid)[0])
                old_slice = slice(int(bank["indptr"][original_slot]), int(bank["indptr"][original_slot+1]))
                new_slice = slice(int(result["indptr"][slot]), int(result["indptr"][slot+1]))
                for key in ("indices", "confidence", "timestamp_support"):
                    assert result[key][new_slice].tobytes() == bank[key][old_slice].tobytes()
            for key in bank:
                assert result[key].flags.writeable
                assert not np.shares_memory(result[key], bank[key])
                if key not in ("object_ids", "indptr"):
                    assert result[key].dtype == bank[key].dtype
                assert bank[key].tobytes() == before[key]


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_descending_object_ids_cannot_swap_owners_even_with_unsigned_storage(dtype):
    bank = dict(object_ids=np.array([2, 1], dtype), indptr=np.array([0, 1, 2]),
                indices=np.array([100, 200]), confidence=np.array([.2, .8]),
                timestamp_support=np.array([2, 3], np.uint16))
    for check in (lambda: validate_instance_bank(bank, source_count=1000),
                  lambda: filter_instance_bank(bank, [1, 2], source_count=1000)):
        with pytest.raises(ValueError, match="offsets or object order"):
            check()


@pytest.mark.parametrize("middle", [2, 2**63, np.iinfo(np.uint64).max])
def test_unsigned_oversized_offset_is_rejected_before_any_row_materialization(middle):
    bank = dict(object_ids=np.array([1, 2]), indptr=np.array([0, middle, 1], np.uint64),
                indices=np.array([0]), confidence=np.array([.5]),
                timestamp_support=np.array([2], np.uint16))
    with pytest.raises(ValueError, match="offsets or object order"):
        filter_instance_bank(bank, [1], source_count=1)


def test_validation_checks_attributes_even_when_the_filter_selects_no_rows():
    bank = dict(object_ids=np.array([1]), indptr=np.array([0, 1]), indices=np.array([0]),
                confidence=np.array([], np.float32), timestamp_support=np.array([2], np.uint16))
    for check in (lambda: validate_instance_bank(bank, source_count=1),
                  lambda: filter_instance_bank(bank, [], source_count=1)):
        with pytest.raises(ValueError, match="row aligned"):
            check()


def test_strided_readonly_big_endian_attributes_are_copied_without_normalization():
    bank = dict(object_ids=np.array([0, 1, 2]), indptr=np.array([0, 2, 4, 6], np.uint64),
                indices=np.arange(12, dtype='>i4')[::2],
                confidence=np.arange(12, dtype='>f4')[::2],
                timestamp_support=np.arange(12, dtype='>u2')[::2])
    for value in bank.values():
        value.flags.writeable = False
    for allowed, locations in [([0, 1, 2], [0, 1, 2, 3, 4, 5]), ([0, 2], [0, 1, 4, 5]), ([], [])]:
        result = filter_instance_bank(bank, allowed, source_count=12)
        for key in ('indices', 'confidence', 'timestamp_support'):
            assert result[key].dtype == bank[key].dtype
            assert result[key].tobytes() == bank[key][locations].tobytes()
            assert result[key].flags.writeable and not np.shares_memory(result[key], bank[key])


@pytest.mark.parametrize('dtype, ids', [
    (np.int32, [-2147483648, 0, 2147483647]),
    (np.int64, [-2147483648, 0, 2147483647]),
    (np.uint32, [0, 2147483647]),
    (np.uint64, [0, 2147483647]),
])
def test_int32_object_id_boundaries_preserve_valid_signed_and_unsigned_banks(dtype, ids):
    count = len(ids)
    bank = dict(object_ids=np.array(ids, dtype), indptr=np.arange(count+1, dtype=np.uint64),
                indices=np.arange(count-1, -1, -1, dtype=np.int64),
                confidence=np.arange(count, dtype=np.float32),
                timestamp_support=np.arange(count, dtype=np.uint16))
    before = {key: value.tobytes() for key, value in bank.items()}
    validate_instance_bank(bank, source_count=count)
    for allowed, locations in [(ids, list(range(count))), (ids[::2], list(range(0, count, 2))), ([], [])]:
        result = filter_instance_bank(bank, allowed, source_count=count)
        assert result['object_ids'].dtype == np.int32
        assert result['object_ids'].tolist() == allowed
        assert result['indptr'].dtype == np.int64
        assert result['indptr'].tolist() == list(range(len(allowed)+1))
        for key in ('indices', 'confidence', 'timestamp_support'):
            assert result[key].dtype == bank[key].dtype
            assert result[key].tobytes() == bank[key][locations].tobytes()
        assert all(value.tobytes() == before[key] for key, value in bank.items())


@pytest.mark.parametrize('dtype, oid', [
    (np.int64, -2147483649),
    (np.int64, 2147483648),
    (np.int64, np.iinfo(np.int64).min),
    (np.int64, np.iinfo(np.int64).max),
    (np.uint32, 2147483648),
    (np.uint64, 2147483648),
    (np.uint64, np.iinfo(np.uint64).max),
])
def test_validation_and_filter_reject_object_ids_outside_int32_schema(dtype, oid):
    bank = dict(object_ids=np.array([oid], dtype), indptr=np.array([0, 1]),
                indices=np.array([0]), confidence=np.array([.5], np.float32),
                timestamp_support=np.array([1], np.uint16))
    for check in (lambda: validate_instance_bank(bank, source_count=1),
                  lambda: filter_instance_bank(bank, [int(oid)], source_count=1),
                  lambda: filter_instance_bank(bank, [], source_count=1)):
        with pytest.raises(ValueError, match='object IDs must fit the int32'):
            check()
