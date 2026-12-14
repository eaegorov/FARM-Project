import json

import pytest

from farm_runtime.quality.region_semantics import confirmed_surface, suspicious_region
from farm_runtime.semantic_refinement import appearance_prompt, validate_appearance


@pytest.mark.parametrize("label,surface", [
    ("concrete pillar", "pillar"), ("column", "pillar"), ("road", "ground"),
    ("sidewalk", "ground"), ("green bush", "vegetation"), ("window", "wall")])
def test_context_requires_consensus_even_when_triggered(label, surface):
    assert suspicious_region({"candidate_labels": [label]})
    views = [dict(image_id=i, physical_timestamp=str(i), mask_fraction=.02,
                  size_or_label_review=True) for i in (0, 1)]
    role = "scene_context" if surface == "vegetation" else "building_surface"
    rows = [dict(image_id=i, role=role, label=label, surface=surface, confidence="high",
                 reason="visible region") for i in (0, 1)]
    answer = dict(parsed=dict(views=rows))
    assert confirmed_surface(views, answer)
    rows[0]["role"] = "object"
    assert confirmed_surface(views, answer) is None
    rows[0]["role"] = role
    views[0]["physical_timestamp"] = "1"
    assert confirmed_surface(views, answer) is None


def test_context_guard_and_scale():
    for label in ("wall cabinet", "floor scrubber", "ceiling fan", "road sign", "lamp post"):
        assert not suspicious_region(dict(label=label))
    extent = dict(dimensions_m=[1, 2, 5])
    assert suspicious_region(dict(label="truck", observed_obb=extent))
    assert "unverified" in appearance_prompt("prompt", extent)
    assert "5 metres" in appearance_prompt("prompt", extent, scale_verified=True)


def test_overlay_mentions_rejected():
    for cue in ("Yellow rectangle", "bounding box", "MASK", "sheet", "highlighted"):
        with pytest.raises(ValueError, match="annotation"):
            validate_appearance(json.dumps(dict(label="vehicle", caption=cue,
                                                uncertainty="", observed_image_ids=[1])), [1])


def test_v2_filters_structures_from_both_sources(tmp_path):
    from farm_runtime.quality.scene_profile import union_vocabulary

    core = tmp_path / "core"
    core.write_text("person\nconcrete pillar\nroad sign\nlamp post\nstorage shed\n")
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(dict(reserved_test_opened=False, categories=dict(
        objects={"hedge": 2, "pallet": 1, "storage shed": 3},
        structures={"storage shed": 1}))))
    union_vocabulary(scene, core, tmp_path / "out", vocabulary_profile="v2")
    assert (tmp_path / "out/vocabulary.txt").read_text().splitlines() == [
        "lamp post", "pallet", "person", "road sign"]
