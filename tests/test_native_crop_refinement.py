"""Selection must reject parts, contradicted cargo and unknowable scope ties."""

import numpy as np
import pytest

from farm_runtime.quality.native_refinement import (
    choose_proposal,
    other_timestamp_memberships,
    proposal_metrics,
)


def test_other_timestamp_votes_exclude_all_siblings_and_keep_conflict_unknown():
    votes = {
        "100": (np.array([1, 1, 1, 0], np.uint16), np.array([0, 0, 0, 1], np.uint16)),
        "200": (np.array([0, 1, 1, 0], np.uint16), np.array([1, 0, 0, 0], np.uint16)),
        "300": (np.array([0, 1, 0, 0], np.uint16), np.array([1, 0, 1, 0], np.uint16)),
    }
    foreground, background = other_timestamp_memberships(votes, "100")
    np.testing.assert_array_equal(foreground, [False, True, False, False])
    np.testing.assert_array_equal(background, [True, False, False, False])
    assert not (foreground & background).any()
    with pytest.raises(ValueError, match="absent"):
        other_timestamp_memberships(votes, "missing")


def evidence():
    fg = np.zeros((20, 20), np.float32)
    bg = np.zeros_like(fg)
    fg[5:15, 5:15] = 1
    bg[15:20, 5:15] = 1
    return fg, bg


def test_clean_frame_beats_attached_cargo_but_single_door_is_not_eligible():
    fg, bg = evidence()
    source = (fg + bg) > 0
    part = fg > 0
    part[:, 10:] = False
    result = choose_proposal(dict(source=source, frame=fg > 0, door=part), fg, bg)
    assert result["selected"] == "frame"
    assert not result["metrics"]["door"]["eligible"]
    assert result["metrics"]["frame"]["foreground_recall"] == 1
    assert result["metrics"]["source"]["background_mass_in_mask"] == 50


def test_unobserved_region_cannot_resolve_whole_object_scope():
    fg, bg = evidence()
    compact = fg > 0
    extended = compact.copy()
    extended[:5, :] = True
    result = choose_proposal(
        dict(source=(fg + bg) > 0, compact=compact, extended=extended), fg, bg
    )
    assert result["decision"] == "ambiguous_scope"
    assert result["selected"] is None


def test_no_other_view_mass_is_unknown_and_tiny_gain_does_not_replace():
    fg, bg = evidence()
    result = choose_proposal(dict(source=fg > 0, clean=fg > 0), fg, bg)
    assert result["decision"] == "no_material_gain"
    result = choose_proposal(dict(source=fg > 0, clean=fg > 0), fg * 0.001, bg)
    assert result["decision"] == "insufficient_other_view_evidence"
    assert result["selected"] is None
    result = choose_proposal(dict(source=fg > 0, clean=fg > 0), fg * 0, bg)
    assert result["metrics"]["clean"]["foreground_recall"] is None


def test_all_contaminated_candidates_abstain_and_invalid_evidence_fails():
    fg, bg = evidence()
    result = choose_proposal(
        dict(source=(fg + bg) > 0, contaminated=(fg + bg) > 0), fg, bg
    )
    assert result["decision"] == "no_consistent_candidate"
    with pytest.raises(ValueError, match="finite"):
        proposal_metrics(fg > 0, fg + np.nan, bg)
    with pytest.raises(ValueError, match="non-negative"):
        proposal_metrics(fg > 0, fg, -bg)
    with pytest.raises(ValueError, match="boolean"):
        proposal_metrics(fg, fg, bg)


def test_partial_source_can_improve_without_losing_existing_foreground():
    fg, bg = evidence()
    source = (fg + bg) > 0
    source[5, 5:15] = False
    source[6, 5:10] = False  # source covers only 85% of other-view native mass
    clean = source & (fg > 0)
    result = choose_proposal(dict(source=source, clean=clean), fg, bg)
    assert result["selected"] == "clean"
    smaller = clean.copy()
    smaller[6, 10] = False
    result = choose_proposal(dict(source=source, smaller=smaller), fg, bg)
    assert result["selected"] is None
    source[7:10] = False
    result = choose_proposal(dict(source=source, tiny=source & (fg > 0)), fg, bg)
    assert result["selected"] is None


def test_quarantine_is_object_specific_unknown_and_preserves_two_timestamps():
    from farm_runtime.quality.native_refinement import (
        quarantine_inconsistent_observations,
    )

    masks = [
        dict(image_id=i, physical_timestamp_ns=i * 100, mask={"original": i})
        for i in range(4)
    ]
    manifest = dict(
        objects=[dict(object_id=7, masks=masks[:]), dict(object_id=8, masks=masks[:])],
        split=dict(objects=[dict(object_id=7), dict(object_id=8)], build_timestamps=[]),
    )
    decisions = [
        dict(
            object_id=7,
            image_id=i,
            decision="no_consistent_candidate",
            metrics=dict(
                source=dict(
                    foreground_mass=100, foreground_recall=0.7, background_fraction=0.6
                )
            ),
        )
        for i in range(3)
    ]
    rejected = quarantine_inconsistent_observations(manifest, decisions)
    assert len(rejected) == 2
    assert [m["image_id"] for m in manifest["objects"][0]["masks"]] == [2, 3]
    assert manifest["objects"][1]["masks"] == masks
    assert decisions[2]["quarantine"] == "insufficient_remaining_timestamps"
    assert manifest["split"]["objects"][0]["build_timestamps"] == ["200", "300"]
    assert rejected[0]["observation"]["mask"] == {"original": 0}


def test_single_high_score_candidate_cannot_expand_into_unobserved_wall():
    fg = np.zeros((40, 40), np.float32)
    fg[8:14, 5:35] = 1
    bg = np.zeros_like(fg)
    source = np.zeros_like(fg, bool)
    source[8:13, 5:35] = True
    expanded = fg > 0
    expanded[14:30, 5:35] = True
    result = choose_proposal(dict(source=source, expanded=expanded), fg, bg)
    assert result["decision"] == "unsupported_expansion"
    assert result["selected"] is None
    assert result["metrics"]["expanded"]["foreground_recall"] == 1
    assert result["metrics"]["expanded"]["expansion"]["unexplained_fraction"] == 1


def test_supported_missing_body_can_grow_beyond_source_boundary():
    fg = np.zeros((40, 40), np.float32)
    fg[5:25, 5:25] = 1
    source = fg > 0
    source[5:8] = False
    result = choose_proposal(
        dict(source=source, complete=fg > 0), fg, np.zeros_like(fg)
    )
    assert result["selected"] == "complete"
    assert (
        result["metrics"]["complete"]["expansion"]["beyond_source_boundary_pixels"] > 0
    )
    assert result["metrics"]["complete"]["expansion"]["unexplained_fraction"] == 0


def test_background_gain_cannot_justify_deleting_an_unobserved_object_part():
    fg = np.zeros((40, 40), np.float32)
    bg = np.zeros_like(fg)
    fg[10:20, 10:25] = 1
    bg[20:24, 10:25] = 1
    source = (fg + bg) > 0
    source[2:10, 10:25] = True  # No other-view evidence about this part.
    clean_core = fg > 0
    before = source.copy()
    result = choose_proposal(dict(source=source, core=clean_core), fg, bg)
    assert result["decision"] == "unsupported_contraction"
    assert result["selected"] is None
    assert result["metrics"]["core"]["foreground_recall"] == 1
    assert result["metrics"]["core"]["background_fraction"] == 0
    assert result["metrics"]["core"]["contraction"]["unexplained_fraction"] > .5
    np.testing.assert_array_equal(source, before)
    np.testing.assert_array_equal(clean_core, fg > 0)


def test_negative_evidence_allows_the_same_contraction_without_source_restoration():
    fg = np.zeros((40, 40), np.float32)
    bg = np.zeros_like(fg)
    fg[10:20, 10:25] = 1
    bg[2:10, 10:25] = 1
    bg[20:24, 10:25] = 1
    source = (fg + bg) > 0
    result = choose_proposal(dict(source=source, core=fg > 0), fg, bg)
    assert result["selected"] == "core"
    assert result["metrics"]["core"]["contraction"]["unexplained_fraction"] == 0


def test_growth_does_not_license_unsupported_deletion_elsewhere():
    fg = np.zeros((40, 40), np.float32)
    fg[10:30, 10:30] = 1
    source = fg > 0
    source[25:30] = False
    source[2:10, 10:30] = True
    result = choose_proposal(dict(source=source, replacement=fg > 0), fg, np.zeros_like(fg))
    assert result["metrics"]["replacement"]["expansion"]["supported"]
    assert result["decision"] == "unsupported_contraction"
    assert result["selected"] is None


def test_small_boundary_change_is_not_misrepresented_as_unknown_interior_removal():
    from farm_runtime.quality.native_refinement import contraction_evidence

    proposed = np.zeros((20, 20), bool)
    proposed[5:15, 5:15] = True
    source = proposed.copy()
    source[4, 5:15] = True
    result = contraction_evidence(proposed, source, np.zeros(source.shape, np.float32))
    assert result["supported"]
    assert result["beyond_candidate_boundary_pixels"] == 0
