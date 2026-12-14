"""Offline lexical and spatial lookup with exact CSR-to-PLY row resolution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality.final_mask_audit import load_bank
from farm_runtime.quality.scene_graph import validate

PHRASES = {
    "next to": {"next_to"}, "near": {"next_to"}, "adjacent to": {"next_to"},
    "on top of": {"on_top_of", "supported_by"}, "supported by": {"supported_by", "on_top_of"},
    "mounted on": {"mounted_on"}, "on": {"mounted_on", "on_top_of", "supported_by"},
    "inside": {"inside"}, "part of": {"part_of"},
}
_PATTERN = re.compile(r"\s+(" + "|".join(map(re.escape, PHRASES)) + r")\s+")
ALIASES = {"automobile": "car", "suv": "car", "vehicle": "car", "ground": "floor",
           "column": "pillar", "stepladder": "ladder", "streetlight": "lamp",
           "grey": "gray"}


def _terms(text):
    text = re.sub(r"\bair[ _-]condition(?:er|ing)\b", "ac", (text or "").casefold())
    return {ALIASES.get(w, w) for w in re.findall(r"[a-z0-9]+", text)
            if w not in {"a", "an", "the", "of", "with", "and", "in"}}


def _match(text, node):
    match = re.fullmatch(r"(.*?)(?:\s*#(-?\d+))?", text)
    if match[2] and node.get("object_id") != int(match[2]):
        return 0.
    words = _terms(match[1])
    if not words:
        return float(bool(match[2]))
    label, caption = _terms(node["label"]), _terms(node["caption"])
    if not words <= label | caption:
        return 0.
    return .5 + .5 * len(words & label) / len(words)


def search(graph_path, query, top_k=3):
    graph_path = Path(graph_path)
    graph = json.loads(graph_path.read_text())
    validate(graph)
    parts = _PATTERN.split(" ".join(query.casefold().split()), maxsplit=1)
    if not parts[0] or not 1 <= top_k <= 100:
        raise ValueError("nonempty query and top-k in 1..100 required")
    nodes = {n["id"]: n for n in graph["nodes"]}
    outgoing = {}
    if len(parts) == 3:
        for edge in graph["edges"]:
            if edge["relation"] not in PHRASES[parts[1]]:
                continue
            score = _match(parts[2], nodes[edge["target"]])
            if score:
                score /= 1 + edge.get("distance", 0)
                outgoing.setdefault(edge["source"], []).append((score, edge))
    ranked = []
    for key, node in nodes.items():
        if node["kind"] != "object":
            continue
        score = _match(parts[0], node)
        if not score:
            continue
        edge = None
        if len(parts) == 3:
            if key not in outgoing:
                continue
            anchor_score, edge = max(outgoing[key], key=lambda item: item[0])
            score *= anchor_score
        ranked.append(dict(node, score=score, edge=edge))
    ranked.sort(key=lambda hit: (-hit["score"], hit["object_id"]))
    hits = ranked[:top_k]
    bank = load_bank(resolve_catalog_file(graph["native_mask_bank"], graph_path),
                     graph["source_gaussian_count"])
    for row in hits:
        i = row["mask_bank_slot"]
        if i >= len(bank["object_ids"]) or bank["object_ids"][i] != row["object_id"]:
            raise ValueError("graph slot does not identify this object")
        a, b = map(int, bank["indptr"][i:i+2])
        if b - a != row["native_gaussians"]:
            raise ValueError("mask count differs from graph")
        row["ply_indices"] = bank["indices"][a:b].tolist()
    return dict(scene_id=graph["scene_id"], source_ply=graph["source_ply"],
                query=query, hits=hits)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene-graph", type=Path, required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--output", type=Path, help="Write full PLY index lists to a new JSON file")
    args = p.parse_args(argv)
    result = search(args.scene_graph, args.query, args.top_k)
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream, allow_nan=False)
        print(json.dumps(dict(output=str(args.output), ids=[r["object_id"] for r in result["hits"]])))
    else:
        print(json.dumps(result, allow_nan=False))
    return 0
