"""Read-only inspection of completed quality catalogs and exact source masks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from farm_runtime import unified_viewer as ui
from farm_runtime.instance_bank import filter_instance_bank
from farm_runtime.quality.final_geometry import resolve_catalog_file
from farm_runtime.quality.viewer_geometry import (
    CatalogPhotographs, SELECTED_COLOR, box_segments, pick_box_edge, gaussian_display_buffer,
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class QualityScene:
    def __init__(self, catalog_path, world_up):
        self.path = Path(catalog_path).resolve(strict=True)
        self.sha256 = digest(self.path)
        self.catalog = json.loads(self.path.read_text())
        cat = self.catalog
        if cat.get("schema") not in (
            "farm.quality-object-assembly.v1", "farm.quality-scene-catalog.v1"
        ):
            raise ValueError("Unsupported quality catalog")
        self.scene_id = str(cat["scene_id"])
        self.label = self.scene_id.title()
        self.up = np.asarray(world_up, dtype=float)
        if self.up.shape != (3,) or not np.isfinite(self.up).all() or np.linalg.norm(self.up) < 1e-8:
            raise ValueError("A finite nonzero world-up vector is required")
        self.up /= np.linalg.norm(self.up)
        self.scale = float(cat["meters_per_scene_unit"])
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid scene scale")
        self.ply_path = resolve_catalog_file(cat["source_ply"], self.path)
        self.table = ui.open_binary_ply(self.ply_path)
        if self.table.count != int(cat["source_gaussian_count"]):
            raise ValueError("Source Gaussian count mismatch")
        self.bank_path = resolve_catalog_file(cat["native_mask_bank"], self.path)
        self.bank_sha256 = digest(self.bank_path)
        with np.load(self.bank_path, allow_pickle=False) as archive:
            self.bank = {k: archive[k] for k in archive.files}
        filter_instance_bank(self.bank, self.bank["object_ids"], source_count=self.table.count)
        self.positions = {int(v): i for i, v in enumerate(self.bank["object_ids"])}
        self.objects = {}
        for row in cat["objects"]:
            oid = int(row["object_id"])
            if oid in self.objects:
                raise ValueError("Duplicate catalog object")
            self.objects[oid] = row
            if len(self.indices(oid)) != int(row["native_gaussians"]):
                raise ValueError("Catalog and mask membership counts differ")
            box = row.get("observed_obb")
            if box:
                rotation = np.asarray(box["rotation_world_from_box"], dtype=float)
                dims = np.asarray(box["dimensions_m"], dtype=float)
                center = np.asarray(box["center_m"], dtype=float)
                if (rotation.shape != (3, 3) or dims.shape != (3,) or center.shape != (3,)
                        or not np.isfinite(rotation).all() or not np.isfinite(dims).all()
                        or not np.isfinite(center).all() or np.any(dims <= 0)
                        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)):
                    raise ValueError("Invalid observed OBB")
        for oid in self.positions:
            if oid not in self.objects and len(self.indices(oid)):
                raise ValueError("Mask bank contains an unlisted nonempty object")
        self._preview = None
        self._splats = {}
        self._instance_colors = {}
        self.photographs = CatalogPhotographs(cat, self.path)

    def indices(self, oid):
        pos = self.positions.get(int(oid))
        if pos is None:
            return np.empty(0, dtype=np.int64)
        ptr = self.bank["indptr"]
        return self.bank["indices"][int(ptr[pos]):int(ptr[pos + 1])]

    def verify(self):
        if digest(self.path) != self.sha256 or digest(self.bank_path) != self.bank_sha256:
            raise ValueError("Accepted catalog or mask bank changed during inspection")

    def preview(self, limit=250000):
        if self._preview is None:
            step = max(1, math.ceil(self.table.count / limit))
            data = self.table.memmap()[::step]
            xyz = np.column_stack([data[k] for k in ("x", "y", "z")]).astype(np.float32) * self.scale
            rgb = np.clip(0.5 + ui.SH_DC_C0 * np.column_stack(
                [data[k] for k in ("f_dc_0", "f_dc_1", "f_dc_2")]), 0, 1)
            good = np.isfinite(xyz).all(axis=1) & np.isfinite(rgb).all(axis=1)
            self._preview = xyz[good], (rgb[good] * 255).astype(np.uint8)
        return self._preview

    def splats(self, oid):
        self.verify()
        key = int(oid) if oid is not None else None
        if key not in self._splats:
            ids = self.indices(oid) if oid is not None else np.concatenate(
                [self.indices(i) for i in self.objects])
            if not len(ids):
                return None
            self._splats[key] = ui.load_gaussian_splat_arrays(
                self.table, meters_per_scene_unit=self.scale, source_indices=ids)
        return self._splats[key]

    def instance_colors(self, oid):
        key = int(oid) if oid is not None else None
        if key not in self._instance_colors:
            selected = [key] if key is not None else list(self.objects)
            self._instance_colors[key] = np.concatenate([
                np.tile(np.asarray(ui._instance_color(i), np.float32) / 255,
                        (len(self.indices(i)), 1)) for i in selected
            ])
        return self._instance_colors[key]

    def summary(self):
        return dict(scene=self.scene_id, catalog=str(self.path), catalog_sha256=self.sha256,
                    mask_bank=str(self.bank_path), mask_bank_sha256=self.bank_sha256,
                    source_ply=str(self.ply_path), source_gaussians=self.table.count,
                    records=len(self.objects),
                    nonempty_records=sum(bool(len(self.indices(i))) for i in self.objects),
                    selected_gaussians=sum(len(self.indices(i)) for i in self.objects),
                    physical_scale_verified=False, original_memberships_preserved=True)


class QualityViewer:
    def __init__(self, scenes, host, port, initial_scene=None):
        import viser
        self.server, self._neutral_resources = ui._create_neutral_server(viser, host=host, port=port)
        self.server.gui.configure_theme(control_layout="floating", control_width="large",
                                        show_logo=False, show_share_button=False)
        self.server.scene.set_background_image(np.zeros((2, 2, 3), np.uint8), format="png")
        self.scenes = {s.scene_id: s for s in scenes}
        self.scene_id = initial_scene or next(iter(self.scenes))
        if self.scene_id not in self.scenes:
            raise ValueError("Unknown initial scene")
        self.selected = None
        self.handles = []
        self.mask_handle = None
        self.point_handle = None
        self.lock = threading.RLock()
        self.updating = False
        with self.server.gui.add_folder("Scene", expand_by_default=True):
            self.scene_labels = {s.label: s.scene_id for s in scenes}
            self.scene_choice = self.server.gui.add_dropdown("Scene", options=tuple(self.scene_labels),
                                                             initial_value=self.scenes[self.scene_id].label)
            self.summary_text = self.server.gui.add_markdown("")
        with self.server.gui.add_folder("Objects", expand_by_default=True):
            self.object_choice = self.server.gui.add_dropdown("Object", options=("All objects",))
            self.heading = self.server.gui.add_markdown("## All objects")
            self.details = self.server.gui.add_markdown("Select an object or click its box.")
        with self.server.gui.add_folder("Layers", expand_by_default=True):
            self.context = self.server.gui.add_checkbox("Scene context", initial_value=True)
            self.boxes = self.server.gui.add_checkbox("3D OBB", initial_value=True)
            self.masks = self.server.gui.add_checkbox("3D lifting masks", initial_value=False)
            self.mode = self.server.gui.add_dropdown("Mask display", options=("Gaussians", "Points"),
                                                    initial_value="Gaussians")
            self.coloring = self.server.gui.add_dropdown(
                "Object colors", options=("Natural", "Instances"), initial_value="Natural")
            self.isolate = self.server.gui.add_checkbox("Isolate selected mask", initial_value=True)
            self.size = self.server.gui.add_slider("Point size", min=0.002, max=0.025, step=0.001,
                                                   initial_value=0.006)
        with self.server.gui.add_folder("Camera", expand_by_default=True):
            self.overview = self.server.gui.add_button("Scene overview")
            self.focus = self.server.gui.add_button("Focus selected object")
            self.angles = self.server.gui.add_button_group("Object view", options=("Front", "Side", "Back", "Top"))
            self.server.gui.add_markdown("Left drag: orbit · right drag: pan · wheel: zoom. Click a box edge to select.")
        with self.server.gui.add_folder("Source photographs", expand_by_default=False):
            self.photos = self.server.gui.add_image(np.zeros((32, 64, 3), dtype=np.uint8),
                                                    label="Source photographs and 2D masks", format="jpeg")
            self.photo_note = self.server.gui.add_markdown("")
        with self.server.gui.add_folder("3D box & viewpoints", expand_by_default=False):
            self.photo_choice = self.server.gui.add_dropdown("Photograph", options=("Select an object",))
            self.box_photo = self.server.gui.add_image(np.zeros((32, 64, 3), np.uint8),
                                                      label="Photo and projected 3D box", format="jpeg")
            self.photo_camera = self.server.gui.add_button("Use photo viewpoint")
            self.server.gui.add_markdown("The cyan box is projected from the current 3D bounds. Hidden edges remain visible.")
        with self.server.gui.add_folder("About this result", expand_by_default=False):
            self.server.gui.add_markdown(
                "Observed reconstruction bounds; physical dimensions are unverified. "
                "Masks contain original source Gaussians, with no surface completion. "
                "Gaussian colors use the source's view-independent component.")
        self.scene_choice.on_update(self._switch)
        self.object_choice.on_update(self._select)
        for control in (self.context, self.boxes):
            control.on_update(self._visibility)
        for control in (self.masks, self.mode, self.isolate, self.size, self.coloring):
            control.on_update(self._draw_masks)
        self.overview.on_click(lambda _: self._camera())
        self.focus.on_click(lambda _: self._camera(self.selected))
        self.angles.on_click(lambda event: self._camera(self.selected, angle=event.target.value))
        self.photo_choice.on_update(self._photo)
        self.photo_camera.on_click(self._photo_camera)
        self.server.scene.on_click()(self._click_edge)
        self.server.on_client_connect(lambda event: self._camera(client=event))
        self._switch()

    def _camera(self, oid=None, client=None, angle=None):
        scene = self.scenes[self.scene_id]
        rows = [scene.objects[oid]] if oid in scene.objects else scene.objects.values()
        boxes = [r["observed_obb"] for r in rows if r.get("observed_obb")]
        if not boxes:
            return
        centers = np.asarray([b["center_m"] for b in boxes])
        dims = np.asarray([b["dimensions_m"] for b in boxes])
        lo = np.min(centers - np.linalg.norm(dims, axis=1)[:, None] / 2, axis=0)
        hi = np.max(centers + np.linalg.norm(dims, axis=1)[:, None] / 2, axis=0)
        target = (lo + hi) / 2
        distance = max(float(np.linalg.norm(hi - lo)), 0.5) * (1.1 if oid is not None else 0.85)
        right = np.cross(scene.up, [0., 0., 1.])
        if np.linalg.norm(right) < 1e-5:
            right = np.cross(scene.up, [1., 0., 0.])
        right /= np.linalg.norm(right)
        front = np.cross(right, scene.up)
        direction = right * 0.8 + front + scene.up * 0.45
        if angle is not None:
            direction = {"Front": front, "Back": -front, "Side": right, "Top": scene.up}[angle].copy()
        direction /= np.linalg.norm(direction)
        position, camera_up = target + direction * distance, -front if angle == "Top" else scene.up
        if oid is None and angle is None:
            position, target, camera_up = ui.camera_presets(scene.preview()[0], scene.up)["overview"]
        clients = [client] if client is not None else self.server.get_clients().values()
        for current in clients:
            current.camera.up_direction = camera_up
            current.camera.position = position
            current.camera.look_at = target
            current.camera.fov = np.deg2rad(50)

    def _switch(self, _=None):
        with self.lock:
            if self.updating:
                return
            self.scene_id = self.scene_labels[self.scene_choice.value]
            scene = self.scenes[self.scene_id]
            scene.verify()
            self.selected = None
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            if self.mask_handle is not None:
                self.mask_handle.visible = False
            if self.point_handle is not None:
                self.point_handle.visible = False
            xyz, rgb = scene.preview()
            self.context_handle = self.server.scene.add_point_cloud(
                "/context", points=xyz, colors=rgb, point_size=0.003)
            self.handles.append(self.context_handle)
            self.box_handles = {}
            self.segments = {}
            for oid, row in scene.objects.items():
                box = row.get("observed_obb")
                if not box:
                    continue
                segments = box_segments(box)
                self.segments[oid] = segments
                handle = self.server.scene.add_line_segments(
                    f"/objects/{oid}/box", points=segments,
                    colors=ui._instance_color(oid), line_width=1.2)
                self.box_handles[oid] = handle
                self.handles.append(handle)
            self.options = {"All objects": None}
            for oid, row in scene.objects.items():
                suffix = " · no 3D mask" if not len(scene.indices(oid)) else ""
                self.options[f"{oid} · {row.get('label', 'object')}{suffix}"] = oid
            self.updating = True
            self.object_choice.options = tuple(self.options)
            self.object_choice.value = "All objects"
            self.updating = False
            stats = scene.summary()
            self.summary_text.content = (
                f"**{scene.label}** · {stats['records']} catalog entries · "
                f"{stats['nonempty_records']} with 3D masks")
            self.heading.content = "## All objects"
            self.details.content = "Select an object or click a box edge."
            self.photos.visible = False
            self.photo_note.content = ""
            self._set_photos(None)
            self._visibility()
            self._draw_masks()
            self._camera()

    def _pick(self, oid):
        self.object_choice.value = next(k for k, v in self.options.items() if v == oid)
        self._camera(oid)

    def _select(self, _=None):
        with self.lock:
            if self.updating:
                return
            self.selected = self.options.get(self.object_choice.value)
            scene = self.scenes[self.scene_id]
            if self.selected is None:
                self.heading.content = "## All objects"
                self.details.content = "Showing all catalog objects."
                self.photos.visible = False
                self.photo_note.content = ""
            else:
                row = scene.objects[self.selected]
                box = row.get("observed_obb")
                size = (" × ".join(f"{x:.3f}" for x in box["dimensions_m"])
                        + " reconstruction units" if box else "No supported 3D bounds")
                self.heading.content = f"## #{self.selected} · {ui._markdown_text(row.get('label', 'object'))}"
                self.details.content = (
                    f"{ui._markdown_text(row.get('caption', ''))}\n\n"
                    f"**Selected Gaussians:** {len(scene.indices(self.selected)):,}\n\n"
                    f"**Observed bounds:** {size}\n\n"
                    "Physical size and complete object coverage are unverified.")
                if "observed_extent_tail_sensitive" in row.get("quality", {}).get("flags", []):
                    self.details.content += "\n\n**Bounds need review:** sparse points strongly affect their extent."
                pictures = []
                for descriptor in row.get("appearance_evidence", {}).get("sheets", [])[:2]:
                    path = resolve_catalog_file(descriptor, scene.path)
                    with Image.open(path) as source:
                        im = source.convert("RGB")
                        im.thumbnail((700, 450))
                        pictures.append(im.copy())
                if pictures:
                    canvas = Image.new("RGB", (max(x.width for x in pictures),
                                              sum(x.height for x in pictures)), "white")
                    y = 0
                    for im in pictures:
                        canvas.paste(im, (0, y)); y += im.height
                    self.photos.image = np.asarray(canvas)
                    self.photos.visible = True
                    self.photo_note.content = (
                        "Saved source views used to describe this catalog entry. "
                        "The 3D layer shows the current final membership.")
                else:
                    self.photos.visible = False
                    self.photo_note.content = "No saved description views for this entry."
            self._set_photos(scene.objects.get(self.selected))
            self._visibility()
            self._draw_masks()

    def _click_edge(self, event):
        if not self.boxes.value:
            return
        with self.lock:
            oid = pick_box_edge(self.segments, event.ray_origin, event.ray_direction)
            if oid is not None:
                self._pick(oid)

    def _set_photos(self, row):
        self.photo_options = self.scenes[self.scene_id].photographs.choices(row) if row else {}
        self.updating = True
        self.photo_choice.options = tuple(self.photo_options) or ("Select an object",)
        self.photo_choice.value = self.photo_choice.options[0]
        self.photo_choice.disabled = not bool(self.photo_options)
        self.photo_camera.disabled = not bool(self.photo_options)
        self.updating = False
        self._photo()

    def _photo(self, _=None):
        with self.lock:
            if self.updating:
                return
            image_id = self.photo_options.get(self.photo_choice.value)
            self.box_photo.visible = image_id is not None
            if image_id is not None and self.selected is not None:
                scene = self.scenes[self.scene_id]
                self.box_photo.image = scene.photographs.render(
                    image_id, scene.objects[self.selected].get("observed_obb"))

    def _photo_camera(self, _=None):
        image_id = self.photo_options.get(self.photo_choice.value)
        if image_id is None:
            return
        position, target, up, fov = self.scenes[self.scene_id].photographs.camera(image_id)
        for client in self.server.get_clients().values():
            client.camera.up_direction = up
            client.camera.position = position
            client.camera.look_at = target
            client.camera.fov = float(fov)

    def _visibility(self, _=None):
        with self.lock:
            self.context_handle.visible = self.context.value
            for oid, handle in self.box_handles.items():
                handle.visible = self.boxes.value
                handle.colors = np.tile(np.asarray(SELECTED_COLOR if oid == self.selected else ui._instance_color(oid), np.uint8), (12, 2, 1))
                handle.line_width = 4.5 if oid == self.selected else 1.2

    def _draw_masks(self, _=None):
        with self.lock:
            if self.updating:
                return
            if self.mask_handle is not None:
                self.mask_handle.visible = False
            if self.point_handle is not None:
                self.point_handle.visible = False
            if not self.masks.value:
                return
            scene = self.scenes[self.scene_id]
            oid = self.selected if self.isolate.value else None
            arrays = scene.splats(oid)
            if arrays is None:
                return
            centers, covariances, rgb, opacity = arrays
            if self.coloring.value == "Instances":
                rgb = scene.instance_colors(oid)
            if self.mode.value == "Gaussians":
                with self.server.atomic():
                    if self.mask_handle is None:
                        self.mask_handle = self.server.scene.add_gaussian_splats(
                            "/object_masks/gaussians", centers=np.zeros((4, 3), np.float32),
                            covariances=np.tile(np.eye(3, dtype=np.float32)[None] * 1e-5, (4, 1, 1)),
                            rgbs=np.zeros((4, 3), np.float32), opacities=np.zeros((4, 1), np.float32))
                    self.mask_handle.buffer = gaussian_display_buffer(centers, covariances, rgb, opacity)
                    self.mask_handle.visible = True
            else:
                if self.point_handle is not None:
                    self.point_handle.remove()
                self.point_handle = self.server.scene.add_point_cloud(
                    "/object_masks/points", points=centers, colors=(rgb * 255).astype(np.uint8),
                    point_size=self.size.value)



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", action="append", type=Path, required=True)
    parser.add_argument("--world-up", type=float, nargs=3, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--scene")
    parser.add_argument("--title", help="Display title for a single-scene viewer")
    parser.add_argument("--scene-label", action="append", help="Display labels in catalog order")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args(argv)
    scenes = [QualityScene(p, args.world_up) for p in args.catalog]
    if args.scene_label:
        if len(args.scene_label) != len(scenes) or len(set(args.scene_label)) != len(scenes):
            raise ValueError("Provide one distinct display label per catalog")
        for scene, label in zip(scenes, args.scene_label):
            scene.label = label
    if args.title:
        if len(scenes) != 1:
            raise ValueError("--title requires exactly one catalog")
        scenes[0].label = args.title
    if len({s.scene_id for s in scenes}) != len(scenes):
        raise ValueError("Duplicate scene IDs")
    print(json.dumps(dict(status="validated", scenes=[s.summary() for s in scenes])), flush=True)
    if args.validate:
        return
    viewer = QualityViewer(scenes, args.host, args.port, args.scene)
    print(json.dumps(dict(status="ready", host=args.host, port=args.port)), flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
