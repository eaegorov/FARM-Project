"""Deterministic spatial index over final Gaussian masks and BUILD depth."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality.final_mask_audit import load_bank, native_bindings
from farm_runtime.quality_baseline import describe_file, write_json

SCHEMA = "farm.scene-graph.v1"
RELATIONS = {"supported_by", "on_top_of", "mounted_on", "next_to", "inside", "part_of"}
CONTACT = .20  # scaled reconstruction units, not a physical calibration
_CORNERS = np.array(list(product((-.5, .5), repeat=3)))


def basis(world_up):
    up = np.asarray(world_up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("finite nonzero world-up required")
    up = up / np.linalg.norm(up)
    x = np.cross(np.eye(3)[np.argmin(abs(up))], up)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(up, x), up))


def box_points(box):
    c = np.asarray(box["center_m"], float)
    dims = np.asarray(box["dimensions_m"], float)
    r = np.asarray(box["rotation_world_from_box"], float)
    if (c.shape != (3,) or dims.shape != (3,) or r.shape != (3, 3)
            or not np.isfinite([c, dims]).all() or np.any(dims <= 0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)):
        raise ValueError("invalid observed OBB")
    return c + (_CORNERS * dims) @ r.T


def footprint_distance(a, b):
    """Convex projected OBBs. Return true polygon distance and strict overlap."""
    pa, pb = np.vstack((a, b)), np.vstack((b, a))
    ab = np.vstack((np.roll(a, -1, axis=0) - a, np.roll(b, -1, axis=0) - b))
    normals = ab[:, ::-1] * [-1, 1]
    aa, bb = normals @ a.T, normals @ b.T
    gap = np.maximum(aa.min(1) - bb.max(1), bb.min(1) - aa.max(1))
    if gap.max() <= 0:
        return 0., bool(gap.max() < 0)
    # Minimum distance of either polygon's vertices to the other polygon's edges.
    delta = pb[None] - pa[:, None]
    t = np.clip((delta * ab[:, None]).sum(2) / (ab * ab).sum(1)[:, None], 0, 1)
    d = np.linalg.norm(delta - t[:, :, None] * ab[:, None], axis=2)
    return float(min(d[:len(a), :len(b)].min(), d[len(a):, len(b):].min())), False


def object_edges(nodes, axes, hierarchy):
    data = {}
    for node in nodes:
        if not node.get("observed_obb"):
            continue
        corners = box_points(node["observed_obb"]) @ axes
        polygon = corners[ConvexHull(corners[:, :2]).vertices, :2]
        data[node["id"]] = (corners.mean(0), polygon, corners[:, 2].min(), corners[:, 2].max())
    nearby = {}
    for src, (c, a, lo, hi) in data.items():
        neighbors = []
        for dst, (other, b, low, high) in data.items():
            if src == dst:
                continue
            delta = other - c
            distance = np.linalg.norm(delta)
            direction = axes @ delta / max(distance, 1e-12)
            if np.any(np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)) > 3):
                continue
            horizontal, overlap = footprint_distance(a, b)
            separation = float(np.hypot(horizontal, max(0, lo - high, low - hi)))
            evidence = dict(source=src, target=dst, distance=separation,
                            direction_world=direction.tolist(), method="observed_obb")
            if overlap and abs(lo - high) <= CONTACT and c[2] > other[2]:
                yield dict(evidence, relation="on_top_of", vertical_gap=float(lo - high))
            if separation <= 3:
                neighbors.append((separation, distance, dst, evidence))
        for _, _, dst, evidence in sorted(neighbors)[:4]:
            nearby[src, dst] = evidence
    for (src, dst), evidence in nearby.items():
        yield dict(evidence, relation="next_to")
    for row in hierarchy:
        src, dst = "object:" + str(row["inner_group"]), "object:" + str(row["outer_group"])
        if src in data and dst in data and row.get("status") == "confirmed" and row.get(
                "relation") in ("inside", "part_of"):
            yield dict(source=src, target=dst, relation=row["relation"], method="confirmed_hierarchy")


def depth_samples(path, axes):
    """Subsample verified BUILD depth only. Reject invalid finite differences."""
    from farm_runtime.quality.native_observations import load_prepared
    run, split, _ = load_prepared(path)
    samples, normals, stamps, cameras = [], [], [], []
    for frame in run.frames:
        if frame.physical_timestamp not in split["build_timestamps"]:
            continue
        depth = np.load(frame.depth_path, allow_pickle=False, mmap_mode="r")
        if tuple(depth.shape) != tuple(frame.depth_size):
            raise ValueError("registered depth resolution mismatch")
        y, x = np.mgrid[0:depth.shape[0]:10, 0:depth.shape[1]:10]
        d = depth[::10, ::10]
        rays = np.stack((x + .5, y + .5, np.ones_like(d)), axis=-1) @ np.linalg.inv(frame.K).T
        pose = frame.T_world_cam
        camera = pose[:3, 3] @ axes
        with np.errstate(invalid="ignore"):
            points = (rays * d[..., None]) @ (pose[:3, :3].T @ axes) + camera
            p = points[:-1, :-1]
            n = np.cross(points[1:, :-1] - p, points[:-1, 1:] - p)
            length = np.linalg.norm(n, axis=2)
        valid = np.isfinite(d) & (d > 0)
        ok = (valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & (length > 0)
              & np.isfinite(length))
        samples.append(p[ok])
        normals.append(n[ok] / length[ok, None])
        stamps.append(np.full(ok.sum(), frame.timestamp_ns, dtype=np.int64))
        cameras.append(camera)
    if not samples:
        raise ValueError("no BUILD depths")
    return np.vstack(samples), np.vstack(normals), np.concatenate(stamps), np.median(cameras, axis=0)


def surface_contacts(nodes, axes, samples):
    """Find local planar support outside each box in independent captures."""
    points, normals, stamps, camera = samples
    tree = cKDTree(points)
    below = points[(abs(normals[:, 2]) > .9) & (points[:, 2] < camera[2]), 2]
    floor = None
    if len(below):
        levels, counts = np.unique(np.rint(below / CONTACT), return_counts=True)
        floor = levels[counts.argmax()] * CONTACT
    for node in nodes:
        if node["kind"] != "object":
            continue
        box = node["observed_obb"]
        center = np.asarray(box["center_m"]) @ axes
        rotation = axes.T @ np.asarray(box["rotation_world_from_box"])
        half = np.asarray(box["dimensions_m"]) / 2
        # A surrounding patch must extend beyond the object itself.
        margin = max(2 * CONTACT, min(half))
        selected = tree.query_ball_point(center, np.linalg.norm(half) + 2 * margin)
        local = (points[selected] - center) @ rotation
        normal = normals[selected] @ rotation
        ids = stamps[selected]
        outside = np.any(np.abs(local) > half, axis=1)
        candidates = []
        up_axis = int(abs(rotation[2]).argmax())
        base = center[2] - abs(rotation[2]) @ half
        for axis in range(3):
            vertical = axis == up_axis
            tangent = [i for i in range(3) if i != axis]
            patch = outside & (abs(normal[:, axis]) > .9)
            patch &= (abs(local[:, tangent]) <= half[tangent] + margin).all(axis=1)
            patch &= (abs(local[:, tangent]) > half[tangent]).any(axis=1)
            for sign in (-1, 1):
                n = sign * rotation[:, axis]
                face = center + half[axis] * n
                if vertical:
                    label = "floor" if n[2] < 0 else "ceiling"
                    if (face[2] - camera[2]) * n[2] <= 0:
                        continue
                else:
                    label = "wall"
                if label != "floor" and (floor is None or base <= floor + CONTACT):
                    continue
                gap = sign * local[:, axis] - half[axis]
                mask = patch & (abs(gap) <= CONTACT)
                if mask.sum() < 3 or len(np.unique(ids[mask])) < 2:
                    continue
                if label != "floor":
                    # A mounting plane must continue beyond opposite sides of the
                    # footprint. An edge of the observed object is insufficient.
                    extent = local[mask][:, tangent]
                    if not np.all((extent.min(0) < -half[tangent]) & (extent.max(0) > half[tangent])):
                        continue
                offset = float(np.median(gap[mask]))
                plane = face + offset * n
                key = f"context:{label}:{node['object_id']}:{axis}:{sign}"
                target = dict(id=key, kind="context", label=label, caption="",
                              plane_point=(axes @ plane).tolist(), normal=(axes @ -n).tolist(),
                              evidence="BUILD depth", samples=int(mask.sum()),
                              captures=int(len(np.unique(ids[mask]))))
                relation = "supported_by" if label == "floor" else "mounted_on"
                edge = dict(source=node["id"], target=key, relation=relation, distance=abs(offset),
                            direction_world=(axes @ n).tolist(), method="local_depth_plane")
                candidates.append((target, edge))
        if candidates:
            yield max(candidates, key=lambda pair: (pair[0]["label"] == "floor", pair[0]["samples"]))


def validate(graph):
    if graph.get("schema") != SCHEMA or graph.get("closed_test_opened") is not False:
        raise ValueError("invalid scene graph schema or split")
    basis(graph["world_up"])
    nodes, slots = {}, set()
    for node in graph["nodes"]:
        key = node["id"]
        if key in nodes or node["kind"] not in ("context", "object"):
            raise ValueError("invalid node identity")
        nodes[key] = node
        if node["kind"] == "object":
            slot = node["mask_bank_slot"]
            if (type(slot) is not int or slot < 0 or slot in slots or node["native_gaussians"] <= 0
                    or key != f"object:{node['object_id']}"):
                raise ValueError("invalid object slot")
            slots.add(slot)
            box_points(node["observed_obb"])
    seen = set()
    for edge in graph["edges"]:
        a, b, r = edge["source"], edge["target"], edge["relation"]
        if (a == b or a not in nodes or b not in nodes or r not in RELATIONS
                or (a, b, r) in seen or not np.isfinite(edge.get("distance", 0))
                or edge.get("distance", 0) < 0):
            raise ValueError("invalid graph edge")
        seen.add((a, b, r))


def build(catalog_path, world_up, *, sample_depth=True):
    catalog_path = Path(catalog_path).resolve()
    doc = json.loads(catalog_path.read_text())
    if doc.get("closed_test_opened") is not False:
        raise ValueError("BUILD catalog required")
    axes = basis(world_up)
    bank_path = resolve_catalog_file(doc["native_mask_bank"], catalog_path)
    bank = load_bank(bank_path, doc["source_gaussian_count"])
    slots = {int(i): j for j, i in enumerate(bank["object_ids"])}
    counts = np.diff(bank["indptr"])
    nodes = []
    for row in sorted(doc["objects"], key=lambda r: r["object_id"]):
        oid = row["object_id"]
        slot = slots.get(oid)
        count = int(counts[slot]) if slot is not None else 0
        if count != row["native_gaussians"]:
            raise ValueError("stale mask count")
        if count:
            nodes.append(dict(id=f"object:{oid}", kind="object", mask_bank_slot=slot,
                              **{k: row[k] for k in ("object_id", "label", "caption",
                                                     "observed_obb", "native_gaussians")}))
    if len(nodes) != np.count_nonzero(counts):
        raise ValueError("unbound nonempty mask slot")
    for row in doc.get("scene_context", []):
        obj = row.get("prior_object_record", row)
        nodes.append(dict(id=f"context:catalog:{row['object_id']}", kind="context",
                          label=row.get("label") or " ".join(row.get("category_hypotheses", [])),
                          caption=row.get("caption", ""), observed_obb=obj.get("observed_obb")))
    edges = list(object_edges(nodes, axes, doc.get("scope_relations", [])))
    if sample_depth:
        path = native_bindings(doc, catalog_path)[0]
        for target, edge in surface_contacts(tuple(nodes), axes, depth_samples(path, axes)):
            nodes.append(target)
            edges.append(edge)
    graph = dict(schema=SCHEMA, scene_id=doc["scene_id"], world_up=axes[:, 2].tolist(),
                 source_gaussian_count=doc["source_gaussian_count"], source_ply=doc["source_ply"],
                 source_catalog=describe_file(catalog_path), native_mask_bank=describe_file(bank_path),
                 units="scaled reconstruction coordinates", closed_test_opened=False,
                 physical_relations_verified=False, contact_tolerance=CONTACT,
                 nodes=nodes, edges=sorted(edges, key=lambda e: (e["source"], e["relation"], e["target"])))
    validate(graph)
    return graph


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--world-up", nargs=3, type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    started = time.monotonic()
    graph = build(args.catalog, args.world_up)
    args.output.mkdir(parents=True)
    write_json(args.output / "scene_graph.json", graph)
    print(json.dumps(dict(nodes=len(graph["nodes"]), edges=len(graph["edges"]),
                          seconds=time.monotonic() - started)))
    return 0
