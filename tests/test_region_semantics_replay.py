"""Generic saved-response replay: no native execution or model inference."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from farm_runtime.quality import region_semantics as regions
from farm_runtime.quality import region_semantics_replay as replay
from farm_runtime.quality_baseline import describe_file, write_json


@pytest.fixture
def saved(tmp_path, monkeypatch):
    source = tmp_path / "old"
    source.mkdir()
    bank = dict(object_ids=np.array([3, 9, 40], np.int32),
                indptr=np.array([0, 2, 4, 4], np.int64),
                indices=np.array([1, 4, 2, 8], np.int64),
                confidence=np.array([.3, .8, .4, .9], np.float32),
                timestamp_support=np.array([1, 3, 2, 5], np.int32))
    np.savez_compressed(source / "object_masks.npz", **bank)
    native = source / "native_input.json"
    write_json(native, {"synthetic_fixture": True})
    context = [{"object_id": 99, "role": "scene_surface_hypothesis"}]
    catalog = dict(schema="farm.quality-object-assembly.v1", scene_id="synthetic-any-scene",
                   objects=[dict(object_id=oid, native_gaussians=n, label="retained label")
                            for oid, n in [(3, 2), (9, 2), (40, 0)]],
                   native_mask_bank={**describe_file(source / "object_masks.npz"), "path": "object_masks.npz"},
                   source_gaussian_count=64, closed_test_opened=False, release_eligible=False,
                   source_memberships_preserved_exactly=True, scene_context=context)
    catalog_path = source / "catalog.json"
    write_json(catalog_path, catalog)
    saved_rows, actual = [], []
    for obj in catalog["objects"]:
        oid = obj["object_id"]
        eligible = oid == 9
        views = []
        for j in (0, 1):
            fid = oid * 2 + j
            photo, mask = source / f"photo-{fid}.jpg", source / f"mask-{fid}.npz"
            photo.write_bytes(b"synthetic source photograph " + str(fid).encode())
            mask.write_bytes(b"synthetic source mask " + str(fid).encode())
            views.append(dict(image_id=fid, physical_timestamp=str(fid), mask_fraction=.25 if eligible else .01,
                              source_name=photo.name, source=describe_file(photo), masks=[describe_file(mask)]))
        actual.append((obj, deepcopy(views), [object(), object()] if eligible else [], describe_file(native)))
        row = dict(object_id=oid, views=deepcopy(views), source_native_input=describe_file(native),
                   selected_for_review=eligible, routed_to_context=False)
        if eligible:
            parsed = {"views": [dict(image_id=v["image_id"], label="wooden floor", role="building_surface",
                                     surface="floor", confidence="high", reason="Visible floor pixels") for v in views]}
            row["response"] = dict(raw=json.dumps(parsed), parsed=parsed, validation_error=None)
            for v in row["views"]:
                selected = source / f"selected-{v['image_id']}.jpg"
                selected.write_bytes(b"synthetic selected crop")
                v["selected_photo"] = describe_file(selected)
        saved_rows.append(row)
    report = dict(schema="farm.region-semantics-audit.v1", source_catalog=describe_file(catalog_path),
                  source_bank=describe_file(source / "object_masks.npz"), prompt=regions.PROMPT,
                  minimum_image_fraction=regions.MINIMUM_IMAGE_FRACTION, scene_specific_rules=False,
                  ids_used_for_binding_only=True, missing_objects_recovered=False,
                  original_memberships_preserved_across_banks=True, reviewed_count=1,
                  routed_object_ids=[], objects=saved_rows, context_records=[])
    report_path = source / "region_review.json"
    write_json(report_path, report)
    request_path = tmp_path / "request.json"

    def pin():
        write_json(report_path, report)
        write_json(request_path, dict(schema=replay.REQUEST_SCHEMA, catalog=describe_file(catalog_path),
                                     native_bank=describe_file(source / "object_masks.npz"),
                                     saved_review=describe_file(report_path)))
    pin()
    monkeypatch.setattr(regions, "observations", lambda *args: iter(deepcopy(actual)))
    return dict(root=tmp_path, source=source, request=request_path, catalog=catalog,
                bank=bank, report=report, pin=pin, actual=actual)


def test_replay_routes_complete_membership_and_preserves_all_attributes(saved):
    before = {p: p.read_bytes() for p in saved["source"].iterdir()}
    out = saved["root"] / "new-region"
    result = replay.export(saved["request"], out)
    assert result["routed_object_ids"] == [9]
    assert result["replay"]["changed_route_ids"] == [9]
    assert result["replay"]["model_inference_performed"] is False
    catalog = json.loads((out / "catalog.json").read_text())
    assert [o["object_id"] for o in catalog["objects"]] == [3, 40]
    assert catalog["objects"][0] == saved["catalog"]["objects"][0]
    assert catalog["scene_context"][0] == saved["catalog"]["scene_context"][0]
    assert catalog["scene_context"][-1]["prior_object_record"] == saved["catalog"]["objects"][1]
    with np.load(out / "object_masks.npz") as a, np.load(out / "context_masks.npz") as b:
        for key in ("indices", "confidence", "timestamp_support"):
            np.testing.assert_array_equal(np.r_[a[key], b[key]], saved["bank"][key])
        np.testing.assert_array_equal(a["object_ids"], saved["bank"]["object_ids"])
        np.testing.assert_array_equal(b["object_ids"], saved["bank"]["object_ids"])
    for p, raw in before.items():
        assert p.read_bytes() == raw
    with pytest.raises(ValueError, match="new region replay output"):
        replay.export(saved["request"], out)


@pytest.mark.parametrize('surface', ['wall', 'ceiling'])
def test_replay_records_the_confirmed_surface_instead_of_hardcoded_floor(saved, surface):
    response = saved['report']['objects'][1]['response']
    for row in response['parsed']['views']:
        row.update(surface=surface, label='concrete ' + surface)
    response['raw'] = json.dumps(response['parsed'])
    saved['pin']()
    out = saved['root'] / 'new-surface'
    result = replay.export(saved['request'], out)
    assert result['routed_object_ids'] == [9]
    catalog = json.loads((out / 'catalog.json').read_text())
    assert catalog['scene_context'][-1]['label'] == surface + ' region'


@pytest.mark.parametrize("field", ["physical_timestamp", "mask_fraction", "image_id"])
def test_replay_rejects_answers_paired_with_different_observations(saved, field):
    saved["report"]["objects"][1]["views"][0][field] = "changed" if field == "physical_timestamp" else 0
    saved["pin"]()
    with pytest.raises(ValueError, match="view/mask/timestamp"):
        replay.export(saved["request"], saved["root"] / "no-output")
    assert not (saved["root"] / "no-output").exists()


def test_replay_rejects_raw_parsed_disagreement(saved):
    saved["report"]["objects"][1]["response"]["parsed"]["views"][0]["label"] = "floor scrubber"
    saved["pin"]()
    with pytest.raises(ValueError, match="differs from its raw response"):
        replay.export(saved["request"], saved["root"] / "no-output")


def test_invalid_saved_model_answer_is_retained_without_cherry_picking(saved):
    answer = saved["report"]["objects"][1]["response"]
    answer.update(raw="invalid JSON", parsed=None, validation_error="parse error")
    saved["pin"]()
    result = replay.export(saved["request"], saved["root"] / "retained")
    assert result["routed_object_ids"] == []
    assert result["objects"][1]["response"] == answer


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "extra"])
def test_replay_requires_exact_catalog_coverage(saved, mutation):
    records = saved["report"]["objects"]
    if mutation == "duplicate": records[0] = deepcopy(records[1])
    elif mutation == "missing": records.pop()
    else: records.append({**deepcopy(records[0]), "object_id": 123})
    saved["pin"]()
    with pytest.raises(ValueError, match="each exact catalog object"):
        replay.export(saved["request"], saved["root"] / "no-output")


@pytest.mark.parametrize("field,value", [("minimum_image_fraction", .05), ("prompt", "different"),
                                         ("scene_specific_rules", True)])
def test_replay_does_not_reuse_answers_from_different_protocol(saved, field, value):
    saved["report"][field] = value
    saved["pin"]()
    with pytest.raises(ValueError, match="different protocol"):
        replay.export(saved["request"], saved["root"] / "no-output")


def test_source_dependency_change_is_not_silently_accepted(saved):
    photo = Path(saved["report"]["objects"][1]["views"][0]["source"]["path"])
    photo.write_bytes(b"changed")
    with pytest.raises(ValueError, match="saved replay input changed"):
        replay.export(saved["request"], saved["root"] / "no-output")


def test_foreign_pre_region_bank_is_rejected(saved):
    request = json.loads(saved["request"].read_text())
    other = saved["root"] / "other-bank.npz"
    other.write_bytes(Path(request["native_bank"]["path"]).read_bytes())
    request["native_bank"] = describe_file(other)
    write_json(saved["request"], request)
    with pytest.raises(ValueError, match="different inputs"):
        replay.export(saved["request"], saved["root"] / "no-output")


def test_bank_headers_cannot_claim_huge_array_before_numpy_allocation(tmp_path):
    import io
    import zipfile
    path = tmp_path / "bomb.npz"
    with zipfile.ZipFile(path, "w") as archive:
        for key in replay.BANK_COLUMNS:
            content = io.BytesIO()
            np.lib.format.write_array_header_1_0(content, dict(descr="<f8" if key == "confidence" else "<i8",
                fortran_order=False, shape=(10**12,)))
            archive.writestr(key + ".npy", content.getvalue())
    with pytest.raises(ValueError, match="oversized region bank array declaration"):
        replay._load_bank(path, 64)


def test_cli_replays_without_calling_original_model_export(saved, monkeypatch, capsys):
    from farm_runtime.quality.cli import main
    monkeypatch.setattr(regions, "export", lambda *a, **k: pytest.fail("model export must not run"))
    assert main(["replay-region-semantics", "--request", str(saved["request"]),
                 "--output", str(saved["root"] / "cli")]) == 0
    assert json.loads(capsys.readouterr().out)["model_inference_performed"] is False
