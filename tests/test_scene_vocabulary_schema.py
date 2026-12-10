"""Schema recovery must retain valid observations without relaxing evidence IDs."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from farm_runtime.quality import scene_vocabulary
from farm_runtime.quality_baseline import describe_file


REPLIES = json.loads(
    (Path(__file__).parent / "fixtures/scene_vocabulary_replies.json").read_text()
)["cases"]


@pytest.mark.parametrize("case", REPLIES, ids=lambda case: case["case"])
def test_saved_replies_retain_categories_and_strict_invalid_outputs(case):
    raw_before = case["raw"]
    if not case["expected_accepted"]:
        with pytest.raises(ValueError):
            scene_vocabulary.validate_vocabulary(case["raw"], case["image_ids"])
        return
    parsed = scene_vocabulary.validate_vocabulary(case["raw"], case["image_ids"])
    defaults = parsed.pop("defaulted_fields")
    assert parsed == case["expected_normalized"]
    assert defaults == [
        {"image_id": image_id, "field": "transient", "value": []}
        for image_id in case["expected_missing_transient_ids"]
    ]
    if case["original_parsed"] is not None:
        assert parsed == case["original_parsed"]
    assert case["raw"] == raw_before


def complete_reply():
    return {"views": [{"image_id": 7, "objects": ["Cabinet"], "structures": ["wall"], "transient": []}]}


@pytest.mark.parametrize("field", ["objects", "structures", "transient"])
@pytest.mark.parametrize("bad_value", [None, "person", 3, {}, [" "] , ["x"] * 26])
def test_explicit_invalid_fields_remain_rejected(field, bad_value):
    reply = complete_reply()
    reply["views"][0][field] = bad_value
    with pytest.raises(ValueError, match="invalid category list"):
        scene_vocabulary.validate_vocabulary(json.dumps(reply), [7])


@pytest.mark.parametrize("field", ["objects", "structures"])
def test_category_bearing_fields_are_still_required(field):
    reply = complete_reply()
    del reply["views"][0][field]
    with pytest.raises(ValueError, match="invalid category list"):
        scene_vocabulary.validate_vocabulary(json.dumps(reply), [7])


def test_missing_transient_does_not_relax_ids_or_accept_forged_provenance():
    reply = complete_reply()
    del reply["views"][0]["transient"]
    reply["defaulted_fields"] = [{"image_id": 88, "field": "objects", "value": ["car"]}]
    with pytest.raises(ValueError, match="image IDs"):
        scene_vocabulary.validate_vocabulary(json.dumps(reply), [8])
    result = scene_vocabulary.validate_vocabulary(json.dumps(reply), [7])
    assert result["defaulted_fields"] == [{"image_id": 7, "field": "transient", "value": []}]
    assert result["views"][0]["objects"] == ["cabinet"]


def test_manifest_keeps_raw_reply_and_default_provenance(tmp_path, monkeypatch):
    # Exercise the ordinary serializer and counts, substituting only model I/O;
    # no inference or accelerator is needed to verify the schema boundary.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    sources = {}
    for i in range(2):
        image = tmp_path / f"view_{i}.jpg"
        Image.new("RGB", (20, 20), "white").save(image)
        sources[image.name] = {"source_image": describe_file(image), "camera_from_world_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"test_opened": False, "sources": sources, "variants": [{"name": "balanced_upright", "views": list(sources)}]}))
    raw = json.dumps({"views": [{"image_id": i, "objects": ["cabinet"], "structures": ["wall"]} for i in range(2)]})

    class SavedReviewer:
        def __init__(self, model_path):
            assert model_path == model

        def ask(self, prompt, images, image_ids, validator, *, max_new_tokens):
            assert len(images) == 2 and max_new_tokens == 700
            return {"raw": raw, "parsed": validator(raw, image_ids), "validation_error": None, "seconds": 0.0, "input_tokens": 1, "output_tokens": 1}

    monkeypatch.setattr(scene_vocabulary, "LocalObjectReviewer", SavedReviewer)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda: 0)))
    output = tmp_path / "output"
    scene_vocabulary.main(["--plan", str(plan), "--model", str(model), "--output", str(output), "--views", "2", "--world-up", "0", "-1", "0"])
    batch = json.loads((output / "batch_00.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert batch["raw"] == raw
    assert batch["parsed"]["defaulted_fields"] == [{"image_id": i, "field": "transient", "value": []} for i in range(2)]
    assert manifest["batches"][0] == batch
    assert manifest["categories"] == {"objects": {"cabinet": 2}, "structures": {"wall": 2}, "transient": {}}
    assert manifest["failed_batches"] == 0
    assert (output / "object_vocabulary.txt").read_text() == "cabinet\n"
