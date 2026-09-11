from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from farm_runtime.quality.label_refinement import (
    decode_proposal,
    mask_metrics,
    scope_decision,
)
from farm_runtime.quality.label_refinement_catalog import rebase_banks
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.config import load_plan, plan_to_public_dict


def evidence(frame, time, inside=0.98, fraction=0.6):
    return dict(
        frame_id=frame,
        physical_timestamp=time,
        metrics=dict(containment=inside, old_fraction=fraction),
    )


def test_same_physical_time_cannot_authorize_cutting_an_object():
    assert not scope_decision([8], [evidence(1, "t1"), evidence(2, "t1")])["candidate"]
    assert scope_decision([8], [evidence(1, "t1"), evidence(2, "t2")])["candidate"]


def test_confirmed_family_is_never_replaced_by_one_named_part():
    result = scope_decision([8, 12], [evidence(1, "t1"), evidence(2, "t2")])
    assert result["reason"] == "preserve_reviewed_family"
    assert not result["candidate"]


def test_minor_boundary_change_and_expansion_are_not_scope_evidence():
    assert not scope_decision(
        [8], [evidence(1, "a", fraction=0.96), evidence(2, "b", fraction=0.97)]
    )["candidate"]
    assert not scope_decision([8], [evidence(1, "a", inside=0.3), evidence(2, "b")])[
        "candidate"
    ]


def test_unknown_view_is_not_negative_and_does_not_count_as_confirmation():
    result = scope_decision(
        [8], [evidence(1, "a"), dict(frame_id=2, physical_timestamp="b", metrics=None)]
    )
    assert not result["candidate"]
    result = scope_decision(
        [8],
        [
            evidence(1, "a"),
            evidence(3, "c"),
            dict(frame_id=2, physical_timestamp="b", metrics=None),
        ],
    )
    assert result["candidate"] and result["usable_frames"] == [1, 3]


def test_source_aligned_non_square_soft_tile_is_not_a_filled_bounding_box():
    record = dict(shape_hw=[3, 5], grid_window_xyxy=[1, 0, 4, 2], logit_key="tile")
    archive = {"tile": np.array([[-2, 2, -1], [3, -4, 1]], np.float16)}
    mask = decode_proposal(record, archive, (6, 10))
    assert mask.shape == (6, 10) and mask.sum() == 12
    assert not mask[:, 0].any() and not mask[-2:].any()
    assert not mask[:2, 2:4].any()


@pytest.mark.parametrize(
    "change",
    [
        {"grid_window_xyxy": [-1, 0, 4, 2]},
        {"shape_hw": [3, 700]},
        {"grid_window_xyxy": [1, 0, 4, 3]},
    ],
)
def test_invalid_logit_window_is_rejected(change):
    row = dict(shape_hw=[3, 5], grid_window_xyxy=[1, 0, 4, 2], logit_key="tile")
    row.update(change)
    with pytest.raises(ValueError):
        decode_proposal(row, {"tile": np.ones((2, 3))}, (6, 10))


def test_nonfinite_logits_are_rejected():
    with pytest.raises(ValueError, match="logits"):
        decode_proposal(
            dict(shape_hw=[2, 2], grid_window_xyxy=[0, 0, 2, 2], logit_key="x"),
            {"x": np.full((2, 2), np.nan)},
            (2, 2),
        )


def test_scope_statistics_are_not_claimed_as_ground_truth():
    old = np.ones((2, 3), bool)
    new = np.zeros_like(old)
    new[:, 0] = True
    result = mask_metrics(old, new)
    assert result["containment"] == 1 and result["old_fraction"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        mask_metrics(old, new.astype("uint8"))


def bank(values):
    ids = sorted(values)
    flat = np.concatenate([np.array(values[g], np.int64) for g in ids])
    return dict(
        object_ids=np.asarray(ids, np.int32),
        indptr=np.array([0, *np.cumsum([len(values[g]) for g in ids])]),
        indices=flat,
        confidence=np.full(len(flat), 0.8, np.float32),
        timestamp_support=np.full(len(flat), 2, np.uint16),
    )


def test_rebase_preserves_earlier_other_object_additions_and_exact_confidence():
    original = bank({1: [1, 2, 3], 2: [8, 9]})
    current = bank({1: [1, 2, 3], 2: [8, 9, 10]})
    proposed = bank({1: [1, 2], 2: [8, 9]})
    proposed["confidence"][-1] += np.finfo(np.float32).eps
    result = rebase_banks(original, current, proposed, [1])
    np.testing.assert_array_equal(result["indices"], [1, 2, 8, 9, 10])
    np.testing.assert_array_equal(result["confidence"][2:], current["confidence"][3:])


def test_rebase_keeps_empty_scope_id_for_auditable_deferral():
    original = bank({1: [1, 2], 2: [8]})
    proposed = bank({1: [1, 2]})
    result = rebase_banks(original, original, proposed, [2])
    assert list(result["object_ids"]) == [1, 2] and list(result["indptr"]) == [0, 2, 2]


@pytest.mark.parametrize("field", ["indices", "timestamp_support", "confidence"])
def test_unrelated_native_changes_abort_export(field):
    original = bank({1: [1, 2], 2: [8, 9]})
    proposed = deepcopy(original)
    proposed[field][-1] += 1 if field != "confidence" else 0.01
    with pytest.raises(ValueError, match="unrelated"):
        rebase_banks(original, original, proposed, [1])


def test_new_scope_cannot_steal_previously_confirmed_neighbor_surface():
    original = bank({1: [1, 2], 2: [8]})
    current = bank({1: [1, 2], 2: [8, 10]})
    proposed = bank({1: [1, 2, 10], 2: [8]})
    with pytest.raises(ValueError, match="another accepted owner"):
        rebase_banks(original, current, proposed, [1])


def test_affected_object_with_separate_changes_requires_reconciliation():
    original = bank({1: [1, 2], 2: [8]})
    current = bank({1: [1, 2, 3], 2: [8]})
    with pytest.raises(ValueError, match="separately accepted"):
        rebase_banks(original, current, original, [1])


def test_new_or_duplicate_scope_ids_are_rejected():
    original = bank({1: [1, 2], 2: [8]})
    for changed in [[999], [1, 1]]:
        with pytest.raises(ValueError, match="unique existing"):
            rebase_banks(original, original, original, changed)


def profile_args(tmp_path):
    runtimes = tmp_path / "runtimes.json"
    runtimes.write_text(
        json.dumps(
            dict(
                main=["main-python"],
                geometry=["geometry-python"],
                detector=["detector-python"],
            )
        )
    )
    return SimpleNamespace(
        initial_views=12,
        adaptive_views=8,
        vocabulary_views=8,
        native_groups=128,
        semantic_groups=64,
        alternatives=16,
        world_up=[0, -1, 0],
        runtimes=runtimes,
        rgbd=tmp_path / "rgbd",
        ply=tmp_path / "scene.ply",
        vlm_model=tmp_path / "vlm",
        sam_model=None,
        project_root=tmp_path,
        scene_id="unseen_scene",
        output_root=tmp_path / "output",
        detector="yoloe",
        yoloe_model_root=tmp_path / "models",
        yoloe_checkpoint=tmp_path / "yoloe-26x-seg.pt",
        crossview_identities=True,
    )


def test_profile_runs_queries_after_identity_and_uses_isolated_detector(tmp_path):
    args = profile_args(tmp_path)
    baseline = compile_plan(args)
    args.label_refinement = True
    enabled = compile_plan(args)
    assert baseline["pipeline"]["stages"] == enabled["pipeline"]["stages"][:-5]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(enabled))
    resolved = plan_to_public_dict(load_plan(path), tmp_path / "run")
    stages = {s["id"]: s for s in resolved["stages"]}
    assert stages["label_queries"]["needs"] == ["object_assembly"]
    assert stages["label_proposals"]["command"][0] == "detector-python"
    assert stages["label_native"]["command"][0] == "geometry-python"
    assert enabled["artifacts"]["catalog"].endswith(
        "/label_refinement/catalog/catalog.json"
    )
    assert enabled["quality_profile"]["detector"]["labels_are_hypotheses"]


def test_profile_rejects_recomputed_whole_object_scope_and_legacy_pf(tmp_path):
    args = profile_args(tmp_path)
    args.label_refinement = True
    args.yoloe_checkpoint = None
    with pytest.raises(ValueError, match="explicit text"):
        compile_plan(args)
    args.yoloe_checkpoint = tmp_path / "model.pt"
    args.crossview_identities = False
    args.whole_objects = True
    with pytest.raises(ValueError, match="preserved scope"):
        compile_plan(args)
