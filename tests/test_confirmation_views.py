"""Integration contracts: current masks, no-op paths and isolated execution stages."""

from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np
import pytest
from farm_runtime.quality import confirmation_views as views
from farm_runtime.quality.surface_confirmation import preserve_current_evidence
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality_baseline import describe_file
from test_label_refinement import bank, profile_args


def test_grouped_query_decode_is_explicit_HF_only_and_fingerprinted(tmp_path):
    args = profile_args(tmp_path)
    baseline = compile_plan(args)
    args.grouped_query_decode = True
    enabled = compile_plan(args)
    assert len(baseline['pipeline']['stages']) == len(enabled['pipeline']['stages'])
    for before, after in zip(baseline['pipeline']['stages'], enabled['pipeline']['stages']):
        assert before['command'] == after['command']
        assert after['env']['FARM_HF_GROUPED_QUERY_DECODE'] == '1'
        assert any(p.endswith('/grouped_query_attention.py') for p in after['fingerprint_inputs'])
    assert enabled['quality_profile']['vlm']['grouped_query_decode'] is True
    args.vlm_backend = 'vllm'
    with pytest.raises(ValueError, match='HF backend'):
        compile_plan(args)


def test_preserved_float32_evidence_is_used_without_importing_rerender_noise():
    current = bank({1: [3, 4], 2: [7]})
    native = deepcopy(current)
    native["confidence"][0] += np.finfo(np.float32).eps
    assert preserve_current_evidence(native, current) is current


@pytest.mark.parametrize("field", ["indices", "timestamp_support", "confidence"])
def test_prior_bank_cannot_change_ownership_or_meaningful_evidence(field):
    a = bank({1: [3, 4], 2: [7]})
    b = deepcopy(a)
    b[field][0] += 1
    with pytest.raises(ValueError):
        preserve_current_evidence(a, b)


def test_reused_confirmation_view_preserves_original_registration_cohort():
    old = {
        "left": {"frame_id": "01"}, "right": {"frame_id": "01"},
        "anchor": {"frame_id": "02"}, "other": {"frame_id": "03"},
    }
    cameras = {
        "left": dict(timestamp="01", family="left"),
        "right": dict(timestamp="01", family="right"),
        "new": dict(timestamp="04", family="forward"),
        "paired": dict(timestamp="04", family="forward"),
        "rear": dict(timestamp="04", family="back"),
    }
    reused = dict(name="left", **cameras["left"])
    fresh = dict(name="new", **cameras["new"])
    assert views.registration_cohort(reused, cameras, old) == ["left", "right"]
    assert views.registration_cohort(fresh, cameras, old) == ["new", "paired"]


def test_profile_preserves_prefix_and_confirmation_uses_refined_native(tmp_path):
    args = profile_args(tmp_path)
    args.label_refinement = True
    before = compile_plan(args)
    args.confirmation_settings = tmp_path / "scene.json"
    after = compile_plan(args)
    assert (
        after["pipeline"]["stages"][: len(before["pipeline"]["stages"])]
        == before["pipeline"]["stages"]
    )
    extra = after["pipeline"]["stages"][len(before["pipeline"]["stages"]) :]
    assert len(extra) == 8
    for stage in extra:
        c = stage["command"]
        assert c[c.index("--native") + 1].endswith(
            "/label_refinement/catalog/effective_native.json"
        )
        assert c[c.index("--catalog") + 1].endswith(
            "/label_refinement/catalog/catalog.json"
        )
        assert str(args.confirmation_settings) in stage["fingerprint_inputs"]
    assert extra[4]["command"][0] == "detector-python"
    assert extra[2]["command"][0] == "geometry-python"
    assert after["artifacts"]["catalog"].endswith(
        "/surface_confirmation/catalog/catalog.json"
    )


@pytest.mark.parametrize("budget", [0, 17, True])
def test_confirmation_budget_is_bounded(tmp_path, budget):
    args = profile_args(tmp_path)
    args.confirmation_settings = tmp_path / "scene.json"
    args.confirmation_views = budget
    with pytest.raises(ValueError, match="budget"):
        compile_plan(args)


def test_empty_registered_selection_skips_inference_and_records_why(tmp_path):
    (tmp_path / "registration_status.json").write_text(
        json.dumps(dict(status="not_needed", reason="no_additional_views"))
    )
    views.segment(SimpleNamespace(output=tmp_path))
    d = json.loads((tmp_path / "segmentation_status.json").read_text())
    assert d == dict(status="not_needed", reason="no_additional_views")
    assert not (tmp_path / "segmentation").exists()


def test_source_prefers_current_native_provenance_over_legacy_field(
    tmp_path, monkeypatch
):
    native = tmp_path / "native.json"
    native.write_text("{}")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            dict(
                source_native_output=describe_file(native),
                native_output=dict(sha256="old"),
                closed_test_opened=False,
                source_ply=dict(sha256="scene"),
            )
        )
    )
    empty = bank({1: []})
    monkeypatch.setattr(
        views,
        "_native",
        lambda p: (
            {},
            None,
            dict(source_ply=dict(sha256="scene"), objects=[dict(object_id=1)]),
            {},
            empty,
        ),
    )
    result = views.source(SimpleNamespace(native=native, catalog=catalog))
    assert (
        result[-1]["source_native_output"]["sha256"] == describe_file(native)["sha256"]
    )
    d = json.loads(catalog.read_text())
    d["source_native_output"]["sha256"] = "different"
    catalog.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="current native"):
        views.source(SimpleNamespace(native=native, catalog=catalog))


def test_zero_surface_deferred_id_may_remain_in_canonical_bank():
    native = bank({1: [3, 4]})
    current = bank({1: [3, 4], 2: []})
    assert preserve_current_evidence(native, current) is current
    with pytest.raises(ValueError):
        preserve_current_evidence(native, bank({1: [3, 4], 2: [7]}))


def test_image_root_is_inferred_from_verified_colmap_relative_names(tmp_path):
    image = tmp_path / "images/sub/frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"input image")
    frames = [dict(name="sub/frame.jpg", source=describe_file(image))]
    assert views.infer_image_root(frames) == tmp_path / "images"
    frames[0]["name"] = "another.jpg"
    with pytest.raises(ValueError, match="COLMAP name"):
        views.infer_image_root(frames)


def test_mixed_source_roots_and_traversing_names_are_rejected(tmp_path):
    frames = []
    for name in ["a", "b"]:
        image = tmp_path / name / "frame.jpg"
        image.parent.mkdir()
        image.write_bytes(b"image")
        frames.append(dict(name="frame.jpg", source=describe_file(image)))
    with pytest.raises(ValueError, match="one source image root"):
        views.infer_image_root(frames)
    frames[0]["name"] = "../frame.jpg"
    with pytest.raises(ValueError, match="relative COLMAP"):
        views.infer_image_root(frames)


def test_automatic_scene_settings_are_a_regular_dag_stage(tmp_path):
    args = profile_args(tmp_path)
    args.surface_confirmation = True
    args.label_refinement = True
    plan = compile_plan(args)
    extra = plan["pipeline"]["stages"][-9:]
    assert extra[0]["id"] == "confirmation_settings"
    generated = extra[0]["outputs"][0]
    for stage in extra[1:]:
        cmd = stage["command"]
        assert cmd[cmd.index("--settings") + 1] == generated
        assert generated in stage["inputs"]


def test_extended_candidate_pool_only_changes_confirmation_finish(tmp_path):
    args = profile_args(tmp_path)
    args.surface_candidate_pool = "extended-native"
    with pytest.raises(ValueError, match="require surface confirmation"):
        compile_plan(args)
    args.surface_confirmation = True
    args.surface_candidate_pool = "weak"
    baseline = compile_plan(args)
    args.surface_candidate_pool = "extended-native"
    changed = compile_plan(args)
    for before, after in zip(baseline["pipeline"]["stages"], changed["pipeline"]["stages"], strict=True):
        if before["id"] == "confirmation_finish":
            assert after["command"] == before["command"] + ["--candidate-pool", "extended-native"]
        else:
            assert before == after
    assert changed["quality_profile"]["surface_confirmation"]["candidate_pool"] == "extended-native"
    args.surface_candidate_pool = "unknown"
    with pytest.raises(ValueError, match="unknown surface candidate"):
        compile_plan(args)


def test_prefetch_requires_explicit_settings_and_only_extends_native_stage(tmp_path):
    args = profile_args(tmp_path)
    args.prefetch_confirmation = True
    with pytest.raises(ValueError, match='explicit confirmation settings'):
        compile_plan(args)
    args.confirmation_settings = tmp_path / 'scene.json'
    enabled = compile_plan(args)
    args.prefetch_confirmation = False
    disabled = compile_plan(args)
    for before, after in zip(disabled['pipeline']['stages'],
                             enabled['pipeline']['stages'], strict=True):
        if before['id'] == 'native':
            assert '--prefetch-confirmation-settings' in after['command']
            assert str(args.confirmation_settings) in after['inputs']
            assert str(args.confirmation_settings) in after['fingerprint_inputs']
        else:
            assert before == after
    assert enabled['quality_profile']['surface_confirmation']['cpu_prefetch'] is True


def test_native_prefetch_refuses_a_one_shot_process_before_work(tmp_path, monkeypatch):
    from farm_runtime.quality.scene_profile import native
    monkeypatch.delenv('FARM_PROCESS_MODEL_CACHE', raising=False)
    with pytest.raises(ValueError, match='persistent process'):
        native(SimpleNamespace(prefetch_confirmation_settings=tmp_path / 'scene.json'))


def test_source_conflicts_only_schedule_unowned_positive_evidence():
    item = SimpleNamespace(
        indices=np.array([2, 4, 5, 7, 11, 19, 23, 29]),
        positive_weight=np.array([.9, .9, .2, 0, .4, .005, .9, .2]),
        negative_weight=np.array([.1, 0, .8, 1, .6, .9, .1, .8]),
        visible_weight=np.array([1., 1, 1, 1, 1, 1, 20, 1]),
        positive_timestamps=np.array([1, 3, 1, 0, 2, 1, 1, 0]),
        negative_timestamps=np.array([0, 0, 2, 2, 1, 1, 0, 2]))
    for array in vars(item).values():
        array.setflags(write=False)
    before = {k: v.copy() for k, v in vars(item).items()}
    config = dict(refinement=dict(minimum_global_purity=.72, minimum_visible_share=.1),
                  build=dict(minimum_positive_weight=.012))
    np.testing.assert_array_equal(views.candidate_rows(item, np.array([11]), config), [2])
    np.testing.assert_array_equal(views.candidate_rows(
        item, np.array([11]), config, evidence_pool='source-conflicts'), [2, 5, 29])
    for name, value in vars(item).items():
        np.testing.assert_array_equal(value, before[name])


def test_confirmation_compiler_preserves_resolution_refiner_and_asset_fingerprints(tmp_path):
    args = profile_args(tmp_path)
    args.confirmation_settings = tmp_path / 'scene.json'
    args.detector_resolution = 1024
    args.mask_refiner = 'sam3'
    args.sam3_checkpoint = tmp_path / 'sam3'
    plan = compile_plan(args)
    stage = next(s for s in plan['pipeline']['stages'] if s['id'] == 'confirmation_segment')
    command = stage['command']
    assert command[command.index('--detector-resolution') + 1] == '1024'
    assert command[command.index('--mask-refiner') + 1] == 'sam3'
    assert command[command.index('--sam3-checkpoint') + 1] == str(args.sam3_checkpoint)
    for name in ('model.safetensors', 'config.json', 'processor_config.json'):
        assert str(args.sam3_checkpoint / name) in stage['fingerprint_inputs']


def test_segment_forwards_quality_contract_without_changing_view_budget(tmp_path, monkeypatch):
    from farm_runtime.quality import discovery
    (tmp_path / 'registration_status.json').write_text(json.dumps(dict(status='success')))
    (tmp_path / 'segmentation_plan.json').write_text(json.dumps(dict(sources=['a', 'b'])))
    calls = []

    def infer(argv):
        calls.append(argv)
        dest = tmp_path / 'segmentation'
        dest.mkdir()
        (dest / 'manifest.json').write_text('{}')

    monkeypatch.setattr(discovery, 'main', infer)
    views.segment(SimpleNamespace(output=tmp_path, model_root=tmp_path, checkpoint=tmp_path / 'yolo.pt',
        vocabulary=tmp_path / 'vocab.txt', confidence=.25, world_up=[0, -1, 0],
        detector_resolution=1024, mask_refiner='sam3', sam3_checkpoint=tmp_path / 'sam3'))
    command = calls[0]
    assert command[command.index('--views') + 1] == '2'
    assert command[command.index('--detector-resolution') + 1] == '1024'
    assert command[command.index('--mask-refiner') + 1] == 'sam3'


def test_source_conflicts_pool_changes_only_measurement_candidate_selection(tmp_path):
    args = profile_args(tmp_path)
    args.surface_evidence_pool = 'source-conflicts'
    with pytest.raises(ValueError, match='requires surface confirmation'):
        compile_plan(args)
    args.confirmation_settings = tmp_path / 'scene.json'
    changed = compile_plan(args)
    args.surface_evidence_pool = 'weak'
    reference = compile_plan(args)
    for a, b in zip(reference['pipeline']['stages'], changed['pipeline']['stages'], strict=True):
        if a['id'] == 'confirmation_measure':
            assert b['command'] == a['command'] + ['--evidence-pool', 'source-conflicts']
        else:
            assert a == b


def test_source_reobservation_requires_angular_independence_in_any_metric_scale():
    points = np.array([[0., 0, 2], [.1, 0, 2]])
    previous = np.array([[0., 0, 0]])
    assert not views.independent_source_view(points, [0, 0, 0], previous)
    assert not views.independent_source_view(points, [.01, 0, 0], previous)
    assert views.independent_source_view(points, [.4, 0, 0], previous)
    assert views.independent_source_view(points * 100, np.array([.4, 0, 0]) * 100, previous * 100)
    assert not views.independent_source_view(points, [.4, 0, 0], np.empty((0, 3)))
    with pytest.raises(ValueError, match='finite source core'):
        views.independent_source_view(points, [float('nan'), 0, 0], previous)


def test_independent_reobservation_can_collect_negative_evidence_but_never_override_matching():
    # A validated source mask can reject the weak hypothesis. Retaining that
    # negative witness needs independent parallax and unchanged source guards.
    preserved = [dict(source_foreground_contradicted=False)]
    assert views.confirmation_decision(3, 'matched_static_surface', preserved, 0, 0.) == (
        None, 'insufficient_weak_surface_confirmation')
    assert views.confirmation_decision(3, 'matched_static_surface', preserved, 0, 0.,
        reobservation=True, parallax=False) == (None, 'insufficient_source_parallax')
    assert views.confirmation_decision(3, 'matched_static_surface', preserved, 0, 0.,
        reobservation=True, parallax=True) == (3, 'matched_independent_source_reobservation')
    assert views.confirmation_decision(None, 'no_match', preserved, 100, 1.,
        reobservation=True, parallax=True) == (None, 'no_match')
    assert views.confirmation_decision(3, 'matched_static_surface',
        [dict(source_foreground_contradicted=True)], 100, 1., reobservation=True,
        parallax=True) == (None, 'contradicts_existing_observation')


def test_reobservation_mode_is_explicit_and_fingerprinted(tmp_path):
    args = profile_args(tmp_path)
    args.surface_reobservation = True
    with pytest.raises(ValueError, match='requires surface confirmation'):
        compile_plan(args)
    args.confirmation_settings = tmp_path / 'scene.json'
    plan = compile_plan(args)
    for stage in plan['pipeline']['stages']:
        if stage['id'].startswith('confirmation_'):
            assert '--independent-reobservation' in stage['command']
    assert plan['quality_profile']['surface_confirmation']['independent_reobservation']


def test_source_core_mode_requires_source_reobservation_and_only_changes_finish(tmp_path):
    args = profile_args(tmp_path)
    args.source_core_confirmation = True
    with pytest.raises(ValueError, match='source-core confirmation requires'):
        compile_plan(args)
    args.confirmation_settings = tmp_path / 'scene.json'
    args.surface_candidate_pool = 'extended-native'
    with pytest.raises(ValueError, match='source-core confirmation requires'):
        compile_plan(args)
    args.surface_reobservation = True
    args.source_core_confirmation = False
    before = compile_plan(args)
    args.source_core_confirmation = True
    after = compile_plan(args)
    for old, new in zip(before['pipeline']['stages'], after['pipeline']['stages'], strict=True):
        if old['id'] == 'confirmation_finish':
            assert new['command'] == old['command'] + ['--source-core']
        else:
            assert old == new
    assert after['quality_profile']['surface_confirmation']['source_core_corroboration']


def test_gpu_descriptor_mode_is_explicit_and_registration_code_is_fingerprinted(tmp_path):
    args = profile_args(tmp_path)
    args.gpu_descriptor_matching = True
    with pytest.raises(ValueError, match='requires surface confirmation'):
        compile_plan(args)
    args.confirmation_settings = tmp_path / 'scene.json'
    args.gpu_descriptor_matching = False
    before = compile_plan(args)
    args.gpu_descriptor_matching = True
    after = compile_plan(args)
    for old, new in zip(before['pipeline']['stages'], after['pipeline']['stages'], strict=True):
        assert old['command'] == new['command']
        assert new['env']['FARM_GPU_DESCRIPTOR_MATCH'] == '1'
        if new['id'] == 'confirmation_prepare':
            assert any(x.endswith('/camera_alignment.py') for x in new['fingerprint_inputs'])
            assert any(x.endswith('/input_registration.py') for x in new['fingerprint_inputs'])
    assert after['quality_profile']['surface_confirmation']['gpu_descriptor_matching']
