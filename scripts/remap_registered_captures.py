"""Materialize just one capture partition of a sparse KB4 conversion."""

import argparse
import json
from pathlib import Path
import tempfile

from scripts import convert_colmap_kb4_to_pinhole as kb4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-model", "input-images", "conversion", "capture-ids", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((args.conversion / "conversion_manifest.json").read_text())["config"]
    if not cfg["sparse_only"]:
        raise ValueError("use a sparse-only conversion with original camera calibration")
    model = kb4.read_colmap_model(args.input_model)
    for path in model.source_files:
        if kb4._sha256_file(path) != cfg["source_model_files"][path.name]["sha256"]:
            raise ValueError("source COLMAP model changed")
    views = [kb4.ViewSpec(**v) for v in cfg["views"]]
    labels = {int(k): v for k, v in cfg["camera_labels"].items()}
    names, _ = kb4.build_output_names(model.images, views, labels, cfg["image_format"])
    captures = set(args.capture_ids.read_text().split())
    selected = {i: row for i, row in model.images.items() if Path(row.name).stem in captures}
    if not selected or {Path(r.name).stem for r in selected.values()} != captures:
        raise ValueError("nonempty list of registered source capture stems required")
    w, h = cfg["width"], cfg["height"]
    intrinsics = kb4.pinhole_intrinsics(w, h, cfg["fov_x_deg"], cfg["fov_y_deg"])
    maps = {(i, v.name): kb4.build_kb4_remap(cam, intrinsics, w, h, v)[:2]
            for i, cam in model.cameras.items() for v in views}
    if args.output.exists():
        raise ValueError("fresh image root required")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        images = Path(temp) / "images"
        images.mkdir()
        stats = kb4.remap_source_images(args.input_images, images, Path(temp), selected,
                                        model.cameras, views, names, maps, cfg["interpolation"],
                                        cfg["image_format"], 3, 95, 4)
        images.rename(args.output)
    print(json.dumps({"captures": len(captures), "images": stats["images_written"]}))


if __name__ == "__main__":
    main()
