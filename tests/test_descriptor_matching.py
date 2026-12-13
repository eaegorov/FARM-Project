"""Preserve reciprocal matches, including float32 Lowe-boundary rounding."""
import cv2
import numpy as np
import pytest

from farm_runtime.quality import descriptor_matching as matching


def boundary_pair(dimensions):
    a = np.zeros((2, 128), np.float32)
    a[1] = 100
    b = np.zeros((3, 128), np.float32)
    b[0, :dimensions] = 3
    b[1, :dimensions] = 4
    b[2] = a[1]
    return a, b


def pairs(values):
    return [(v.queryIdx, v.trainIdx, v.distance) for v in values]


def test_strict_lowe_boundary_keeps_the_original_float32_distance_rounding():
    # sqrt(27), sqrt(48) round separately in OpenCV. Comparing squared
    # distances instead would reject this accepted pair at the real .75 ratio.
    a, b = boundary_pair(3)
    assert [(m.queryIdx, m.trainIdx) for m in matching.mutual_descriptor_matches(a, b)] == [(0, 0), (1, 2)]
    a, b = boundary_pair(1)
    assert [(m.queryIdx, m.trainIdx) for m in matching.mutual_descriptor_matches(a, b)] == [(1, 2)]


def test_empty_underresolved_and_duplicate_descriptors_do_not_create_matches():
    for n, m in [(0, 3), (3, 1), (2, 2)]:
        assert matching.mutual_descriptor_matches(
            np.zeros((n, 128), np.float32), np.zeros((m, 128), np.float32)) == []


def cuda_runtime():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('actual CUDA descriptor arithmetic required')
    return torch


def test_cuda_distances_match_independent_cpu_reference_on_boundary_and_paired_histograms(monkeypatch):
    torch = cuda_runtime()
    rng = np.random.default_rng(20261212)
    a = rng.integers(0, 256, (73, 128)).astype(np.float32)
    b = rng.integers(0, 256, (81, 128)).astype(np.float32)
    b[:60] = a[:60]
    cases = [boundary_pair(1), boundary_pair(3), (a, b)]
    expected = [pairs(matching.mutual_descriptor_matches(x, y)) for x, y in cases]
    assert len(expected[-1]) >= 60
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    monkeypatch.setattr(matching, '_cpu_matches', lambda *a: pytest.fail('eligible CUDA path fell back'))
    try:
        for (x, y), reference in zip(cases, expected):
            assert pairs(matching.mutual_descriptor_matches(x, y, use_cuda=True)) == reference
    finally:
        torch.set_float32_matmul_precision(old_precision)


def test_cuda_outside_the_exact_integer_domain_preserves_cpu_fallback(monkeypatch):
    cuda_runtime()
    a, b = boundary_pair(3)
    original = matching._cpu_matches
    calls = []
    def reference(x, y):
        calls.append(True)
        return original(x, y)
    monkeypatch.setattr(matching, '_cpu_matches', reference)
    for x, y in [(a / 7, b / 7), (a * 3, b * 3),
                 (np.tile(a[:1], (6001, 1)), b)]:
        assert pairs(matching.mutual_descriptor_matches(x, y, use_cuda=True)) == pairs(original(x, y))
    assert len(calls) == 3
