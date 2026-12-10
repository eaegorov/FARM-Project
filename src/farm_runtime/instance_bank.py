"""Validate/filter native Gaussian CSR banks with signed int32 object IDs.

Storage arrays may use wider or unsigned integer dtypes when their values fit
the int32 output schema. Negative representable object IDs remain supported.
"""

from __future__ import annotations

import numpy as np


def _validated_structure(bank, source_count):
    ids = np.asarray(bank["object_ids"])
    ptr = np.asarray(bank["indptr"])
    indices = np.asarray(bank["indices"])
    if ids.ndim != 1 or ptr.shape != (len(ids) + 1,) or indices.ndim != 1:
        raise ValueError("invalid CSR shapes")
    if not all(np.issubdtype(x.dtype, np.integer) for x in (ids, ptr, indices)):
        raise ValueError("CSR IDs and offsets must be integers")
    # Check the schema before selection so validation and empty filters agree.
    id_range = np.iinfo(np.int32)
    if np.any(ids > id_range.max) or (
        np.issubdtype(ids.dtype, np.signedinteger) and np.any(ids < id_range.min)
    ):
        raise ValueError("object IDs must fit the int32 instance-bank schema")
    if (
        ptr[0] != 0
        or ptr[-1] != len(indices)
        or np.any(ptr[1:] < ptr[:-1])
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("CSR offsets or object order are invalid")
    if (
        np.any(indices < 0)
        or np.any(indices >= source_count)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError(
            "Gaussian ownership must be exclusive and within the source PLY"
        )
    return ids, ptr, indices


def _row_attributes(bank, indices):
    attributes = {}
    for key in ("confidence", "timestamp_support"):
        values = np.asarray(bank[key])
        if values.shape != indices.shape:
            raise ValueError("CSR attributes must be row aligned")
        attributes[key] = values
    return attributes


def validate_instance_bank(bank, *, source_count):
    """Validate ownership and row attributes without materializing a filtered copy."""
    _, _, indices = _validated_structure(bank, source_count)
    _row_attributes(bank, indices)


def filter_instance_bank(bank, allowed_ids, *, source_count):
    allowed = sorted(set(int(i) for i in allowed_ids))
    ids, ptr, indices = _validated_structure(bank, source_count)
    allowed_set = set(allowed)
    if allowed_set - set(ids.tolist()):
        raise ValueError("allowlist references an object missing from the source bank")
    attributes = _row_attributes(bank, indices)
    slots = np.fromiter((int(oid) in allowed_set for oid in ids), dtype=bool, count=len(ids))
    # Structure validation proves every offset lies in [0, len(indices)], so
    # these counts fit np.intp even when the producer stored unsigned offsets.
    counts = np.diff(ptr).astype(np.intp, copy=False)
    result = {
        "object_ids": np.asarray(allowed, np.int32),
        "indptr": np.r_[0, np.cumsum(counts[slots])].astype(np.int64),
    }
    columns = {"indices": indices, **attributes}
    if slots.all():
        result.update((key, values.copy()) for key, values in columns.items())
    elif not slots.any():
        result.update((key, values[:0].copy()) for key, values in columns.items())
    else:
        # Boolean advanced indexing already returns an independent array. One
        # byte per source row replaces a Python int list and int64 gather index.
        keep = np.repeat(slots, counts)
        result.update((key, values[keep]) for key, values in columns.items())
    return result
