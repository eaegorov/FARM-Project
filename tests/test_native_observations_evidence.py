"""Lossless CPU replay of contributor evidence; no CUDA or source PLY reads."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.quality import confirmation_views as views
from farm_runtime.quality.native_observations import save_evidence, load_evidence
from farm_runtime.quality_baseline import describe_file
from tools.farm_shaper_bridge import gaussian_lift as lift
from tools.farm_shaper_bridge.common import build_verified_csr


def fixture(tmp_path):
    config_path = Path(__file__).resolve().parents[1] / "configs/quality/native_rendered_v1.json"
    config, _ = lift.load_config(config_path)
    obj = SimpleNamespace(object_id=1, category="object", observations=())
    run = SimpleNamespace(objects=(obj,))
    n = 300
    item = lift.ObjectEvidence(
        obj, np.arange(n, dtype=np.int64), np.full(n, .01, np.float32), 2,
        np.full(n, 2, np.float32), np.zeros(n, np.float32),
        np.full(n, 2, np.float32), np.r_[np.full(64, 2), np.ones(n - 64)].astype(np.uint16),
        np.zeros(n, np.uint16), np.arange(n, dtype=np.uint32) % 3,
    )
    split = dict(build_timestamps=["100", "200"], heldout_timestamps=[],
                 objects=[dict(object_id=1, build_timestamps=["100", "200"], heldout_timestamps=[])])
    manifest = dict(source_ply=dict(sha256="immutable-source"), split=split)
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(manifest))
    source_input = describe_file(input_path)
    means = np.random.default_rng(42).normal(size=(n, 3)).astype(np.float32)
    evidence = {1: item}
    _, _, _, rows, _, _ = lift.make_claims(evidence, n * 100, config)
    record = save_evidence(
        tmp_path / "evidence.npz", evidence, means,
        source_input=source_input, source_ply=manifest["source_ply"],
        config=config, split=split, mode="exclusions_on", object_rows=rows,
    )
    return config_path, config, run, manifest, source_input, evidence, means, record


def test_evidence_roundtrip_preserves_every_array_and_csr(tmp_path):
    _, config, run, manifest, inp, before, means, record = fixture(tmp_path)
    after, ids, points = load_evidence(record, run, manifest, config, source_input=inp)
    assert np.array_equal(points, means[ids])
    for field in ("indices", "radius_m", "positive_weight", "negative_weight", "visible_weight",
                  "positive_timestamps", "negative_timestamps", "depth_gate_rejected_views"):
        a, b = getattr(before[1], field), getattr(after[1], field)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    banks = [build_verified_csr(*lift.make_claims(e, len(means) * 100, config)[:3])
             for e in (before, after)]
    for key in banks[0]:
        assert banks[0][key].tobytes() == banks[1][key].tobytes()


def test_virtual_evidence_is_separately_bound_and_never_used_for_confirmation(tmp_path):
    _, config, run, manifest, inp, evidence, means, _ = fixture(tmp_path)
    _, _, _, rows, _, _ = lift.make_claims(evidence, len(means) * 100, config)
    record = save_evidence(tmp_path / 'peeling.npz', evidence, means,
        source_input=inp, source_ply=manifest['source_ply'], config=config,
        split=manifest['split'], mode='exclusions_on', object_rows=rows,
        evidence_origin='bounded_virtual_peeling')
    with pytest.raises(ValueError, match='binding changed'):
        load_evidence(record, run, manifest, config, source_input=inp)
    after, _, _ = load_evidence(record, run, manifest, config, source_input=inp,
        expected_origin='bounded_virtual_peeling')
    np.testing.assert_array_equal(after[1].positive_weight, evidence[1].positive_weight)
    with pytest.raises(ValueError, match='binding changed'):
        load_evidence(record, run, manifest, config, source_input=inp,
            expected_origin='bounded_virtual_peeling', for_confirmation=True)


def test_owned_coordinates_outside_source_candidates_do_not_fabricate_measurements(tmp_path):
    _, config, run, manifest, inp, before, means, _ = fixture(tmp_path)
    means = np.r_[means, np.array([[10., 20., 30.]], np.float32)]
    _, _, _, rows, _, _ = lift.make_claims(before, len(means) * 100, config)
    record = save_evidence(tmp_path / 'owned-coordinates.npz', before, means,
        source_input=inp, source_ply=manifest['source_ply'], config=config,
        split=manifest['split'], mode='exclusions_on', object_rows=rows,
        coordinate_indices=np.array([5, 300, 300], np.int64))
    after, ids, points = load_evidence(record, run, manifest, config,
        source_input=inp, for_confirmation=True)
    assert ids[-1] == 300
    np.testing.assert_array_equal(points, means[ids])
    for key in ('indices', 'positive_weight', 'negative_weight', 'positive_timestamps', 'negative_timestamps'):
        np.testing.assert_array_equal(getattr(before[1], key), getattr(after[1], key))
    assert 300 not in after[1].indices


@pytest.mark.parametrize("field", ["config", "input", "ply", "split", "mode", "sha"])
def test_mismatched_evidence_is_rejected(tmp_path, field):
    _, config, run, manifest, inp, _, _, record = fixture(tmp_path)
    kwargs = dict(source_input=inp)
    if field == "config":
        config = copy.deepcopy(config)
        config["mask"]["raw_interior_weight"] += .1
    elif field == "input":
        kwargs["source_input"] = dict(inp, sha256="different")
    elif field == "ply":
        manifest["source_ply"]["sha256"] = "different"
    elif field == "split":
        manifest["split"]["heldout_timestamps"] = ["300"]
    elif field == "mode":
        kwargs["mode"] = "exclusions_off"
    else:
        record["sha256"] = "different"
    with pytest.raises(ValueError):
        load_evidence(record, run, manifest, config, **kwargs)


@pytest.mark.parametrize("field", ["indices", "positive_weight", "positive_timestamps", "points_m", "indptr"])
def test_malformed_evidence_is_rejected_even_with_updated_file_descriptor(tmp_path, field):
    _, config, run, manifest, inp, _, _, record = fixture(tmp_path)
    path = Path(record["path"])
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if field == "indices":
        arrays[field][1] = arrays[field][0]
    elif field == "positive_weight":
        arrays[field][0] = np.nan
    elif field == "positive_timestamps":
        arrays[field][0] = 3
    elif field == "points_m":
        arrays[field] = arrays[field][:-1]
    else:
        arrays[field][-1] += 1
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError):
        load_evidence(describe_file(path), run, manifest, config, source_input=inp)


def test_confirmation_measure_uses_saved_cpu_evidence_and_identical_coordinates(tmp_path, monkeypatch):
    cfg, config, run, manifest, inp, evidence, means, record = fixture(tmp_path)
    bank = dict(object_ids=np.array([1]), indptr=np.array([0, 64]), indices=np.arange(64))
    native = dict(input=inp, config=describe_file(cfg), alignment=[dict(passed=True)])
    catalog = dict(scene_id="synthetic", objects=[dict(object_id=1)])
    monkeypatch.setattr(views, "source", lambda args: (
        native, run, manifest, dict(evidence=record), bank, catalog))
    monkeypatch.setattr(views, "settings_for", lambda args, manifest: dict(excluded_timestamps=[]))

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU measurement must not load a PLY or execute a GPU lift")

    monkeypatch.setattr(lift, "load_gaussians", forbidden)
    monkeypatch.setattr(lift, "accumulate_build_evidence", forbidden)
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text("{}")
    output = tmp_path / "measure"
    views.measure(SimpleNamespace(output=output, native=tmp_path / "native.json", catalog=catalog_path))
    document = json.loads((output / "candidates.json").read_text())
    assert len(document["candidates"]) == 1
    core, weak = np.arange(64), np.arange(64, 300)
    with np.load(output / "weak_surface.npz", allow_pickle=False) as archive:
        for prefix, selected in (("core", core), ("weak", weak)):
            points = means[selected]
            all_samples = views.sample_voxels(points, None)
            samples = all_samples[np.linspace(0, len(all_samples) - 1, min(2048, len(all_samples)), dtype=int)]
            assert archive[f"{prefix}_1"].tobytes() == points[samples].astype(np.float32).tobytes()
        assert np.array_equal(archive["weak_indices_1"], weak)
    assert document["candidates"][0]["weak_unowned_gaussians"] == len(weak)


def test_legacy_cache_never_silently_triggers_gpu_recomputation(tmp_path):
    _, config, run, manifest, inp, _, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="saved ObjectEvidence required"):
        load_evidence(None, run, manifest, config, source_input=inp)


def test_recovery_replacements_keep_original_measurement_and_effective_evidence_separate(tmp_path):
    from dataclasses import replace
    _, config, run, manifest, inp, before, means, _ = fixture(tmp_path)
    # Recovery changes both the candidate domain and votes. The former measure
    # stage rebuilt the original domain; cleanup needs the effective domain.
    old = before[1]
    selected = np.arange(20, 280)
    recovered = replace(old, indices=selected, radius_m=old.radius_m[selected],
        positive_weight=np.full(len(selected), 3, np.float32),
        negative_weight=np.zeros(len(selected), np.float32),
        visible_weight=np.full(len(selected), 3, np.float32),
        positive_timestamps=np.full(len(selected), 2, np.uint16),
        negative_timestamps=np.zeros(len(selected), np.uint16),
        depth_gate_rejected_views=np.zeros(len(selected), np.uint32))
    effective = {1: recovered}
    rows = lift.make_claims(effective, len(means) * 100, config)[3]
    original_rows = lift.make_claims(before, len(means) * 100, config)[3]
    record = save_evidence(tmp_path / 'recovered.npz', effective, means,
        source_input=inp, source_ply=manifest['source_ply'], config=config,
        split=manifest['split'], mode='exclusions_on', object_rows=rows,
        measurement_evidence=before, measurement_rows=original_rows)
    current, _, _ = load_evidence(record, run, manifest, config, source_input=inp)
    measurement, _, _ = load_evidence(record, run, manifest, config, source_input=inp,
                                     for_confirmation=True)
    np.testing.assert_array_equal(current[1].indices, selected)
    np.testing.assert_array_equal(current[1].positive_weight, recovered.positive_weight)
    for field in ('indices', 'positive_weight', 'positive_timestamps', 'depth_gate_rejected_views'):
        assert getattr(measurement[1], field).tobytes() == getattr(old, field).tobytes()
