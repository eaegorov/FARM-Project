import json
from pathlib import Path

import numpy as np
import pytest

from farm_runtime.quality.scene_graph import build, validate, basis, surface_contacts
from farm_runtime.quality.query_scene import search
from farm_runtime.quality_baseline import describe_file, write_json


def item(i, label, center):
    return dict(object_id=i, label=label, caption="red", native_gaussians=2,
                observed_obb=dict(center_m=center, dimensions_m=[1, 1, 1],
                                  rotation_world_from_box=np.eye(3).tolist()))


def test_graph_and_search_preserve_identity_across_empty_slots(tmp_path: Path):
    bank = tmp_path / "object_masks.npz"
    np.savez(bank, object_ids=[1, 2, 4, 9], indptr=[0, 0, 2, 4, 6],
             indices=[2, 7, 0, 4, 8, 9], confidence=np.ones(6), timestamp_support=np.full(6, 2))
    catalog = tmp_path / "catalog.json"
    rows = [item(9, "cone", [10, 0, 0]), item(4, "cone", [0, -1, 0]),
            item(2, "pallet", [0, 0, 0])]
    doc = dict(scene_id="demo", source_ply={"path": "demo.ply"}, objects=rows,
               source_gaussian_count=10, closed_test_opened=False, native_mask_bank=describe_file(bank))
    write_json(catalog, doc)
    graph = build(catalog, [0, -1, 0], sample_depth=False)
    assert graph == build(catalog, [0, -1, 0], sample_depth=False)
    path = tmp_path / "scene_graph.json"
    write_json(path, graph)
    for query in ("red cone on top of pallet", "cone next to pallet #2"):
        hits = search(path, query)["hits"]
        assert [(hit["object_id"], hit["ply_indices"]) for hit in hits] == [(4, [0, 4])]
    assert not search(path, "pallet on top of cone")["hits"]
    assert not search(path, "cone inside pallet")["hits"]
    graph["nodes"][1]["mask_bank_slot"] = 0
    write_json(path, graph)
    with pytest.raises(ValueError, match="slot"):
        search(path, "cone #4")
    graph["edges"][0]["target"] = "object:999"
    with pytest.raises(ValueError, match="edge"):
        validate(graph)
    rows[0]["native_gaussians"] = 1
    write_json(catalog, doc)
    with pytest.raises(ValueError, match="count"):
        build(catalog, [0, -1, 0], sample_depth=False)


def test_depth_plane_requires_independent_captures():
    node = dict(item(2, "anything", [0, 0, .5]), id="object:2", kind="object")
    pts = np.array([[.6, .6, 0], [.6, -.6, 0], [-.6, .6, 0], [-.6, -.6, 0]])
    normals = np.tile([0, 0, 1], (4, 1))
    axes = basis([0, 0, 1])
    def edges(ids):
        return list(surface_contacts([node], axes, (pts, normals, np.array(ids), np.array([0, 0, 2]))))
    assert not edges([1, 1, 1, 1])
    assert edges([1, 1, 2, 2])[0][1]["relation"] == "supported_by"
    node["observed_obb"]["center_m"][2] = 1.5
    assert not edges([1, 1, 2, 2])
