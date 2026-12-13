"""Packed PLY extraction preserves fields, row order and independent storage."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_colmap_3dgs_rgbd import vertex_float_columns  # noqa: E402


@pytest.mark.parametrize("byte_order", ["<", ">"])
@pytest.mark.parametrize("step", [1, 2, -1])
@pytest.mark.parametrize("gap", [0, 4])
def test_columns_preserve_endianness_padding_and_strided_rows(byte_order, step, gap):
    dtype = np.dtype(dict(names=["prefix", "a", "b", "c", "suffix"],
        formats=["u1", byte_order + "f4", byte_order + "f4", byte_order + "f4", "u1"],
        offsets=[0, 4, 8 + gap, 12 + gap, 20 + gap], itemsize=24 + gap))
    vertex = np.zeros(9, dtype=dtype)
    for i, name in enumerate(("a", "b", "c")):
        vertex[name] = np.arange(9) + 10 * i + .125
    selected = vertex[::step]
    result = vertex_float_columns(selected, ["a", "b", "c"])
    expected = np.arange(9)[::step, None] + np.array([.125, 10.125, 20.125])
    np.testing.assert_array_equal(result, expected.astype(np.float32))
    assert result.dtype == np.float32 and result.flags.c_contiguous
    assert result.flags.owndata and result.flags.writeable
    result[:] = -1
    np.testing.assert_array_equal(vertex["a"], np.arange(9) + .125)


def test_mixed_fields_reordering_duplicates_and_empty_vertices():
    vertex = np.array([(1, 2.5, 3.25)], dtype=[("a", "i4"), ("b", "f8"), ("c", "f4")])
    np.testing.assert_array_equal(vertex_float_columns(vertex, ["c", "a", "c"]),
                                  np.array([[3.25, 1, 3.25]], dtype=np.float32))
    assert vertex_float_columns(vertex[:0], ["a", "b"]).shape == (0, 2)


def test_contiguous_float_empty_vertices_and_special_values():
    vertex = np.array([(np.inf, np.nan), (-0., -np.inf)], dtype=[("a", "f4"), ("b", "f4")])
    result = vertex_float_columns(vertex, ["a", "b"])
    assert result.tobytes() == np.column_stack([vertex["a"], vertex["b"]]).tobytes()
    empty = vertex_float_columns(vertex[:0], ["a", "b"])
    assert empty.shape == (0, 2) and empty.flags.owndata


def test_invalid_vertex_domain_is_rejected():
    with pytest.raises(ValueError):
        vertex_float_columns(np.zeros(3), ["a"])
    with pytest.raises(ValueError):
        vertex_float_columns(np.zeros(3, dtype=[("a", "f4")]), [])
