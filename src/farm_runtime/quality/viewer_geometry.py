"""Display-only box edges, picking and verified camera evidence for quality catalogs."""
from __future__ import annotations

import json
import numpy as np
from PIL import Image, ImageDraw

from farm_runtime.angular_discovery import rotate_image
from farm_runtime.obb_proposals import metric_box_corners, rotate_pinhole_camera
from farm_runtime.quality.final_geometry import resolve_catalog_file

SELECTED_COLOR = (32, 220, 255)
EDGES = np.asarray([(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)])


def box_segments(box):
    corners = metric_box_corners(box['center_m'], box['rotation_world_from_box'], box['dimensions_m'])
    return np.asarray(corners[EDGES], dtype=np.float32)


def pick_box_edge(segments_by_id, origin, direction, angular_tolerance=0.006):
    """Pick a visible edge close to a ray, never an unrelated enclosing box face."""
    origin, direction = np.asarray(origin, float), np.asarray(direction, float)
    direction = direction / np.linalg.norm(direction)
    best, chosen = (float('inf'), float('inf')), None
    for oid, segments in segments_by_id.items():
        start, end = segments[:, 0] - origin, segments[:, 1] - origin
        edge = end - start
        normal_start = start - (start @ direction)[:, None] * direction
        normal_edge = edge - (edge @ direction)[:, None] * direction
        u = np.clip(-np.sum(normal_start * normal_edge, axis=1) /
                    np.maximum(np.sum(normal_edge * normal_edge, axis=1), 1e-15), 0, 1)
        near = start + u[:, None] * edge
        depth = near @ direction
        angular_distance = np.linalg.norm(near - depth[:, None] * direction, axis=1) / np.maximum(depth, 1e-12)
        valid = (depth > 0) & (angular_distance <= angular_tolerance)
        for error, z in zip(angular_distance[valid], depth[valid]):
            score = (float(error), float(z))
            if score < best:
                best, chosen = score, oid
    return chosen


def project_segments(segments, K, pose, near=0.01):
    """Project edges with near-plane clipping; never join vertices behind the camera."""
    camera = (np.asarray(segments) - pose[:3, 3]) @ pose[:3, :3]
    lines = []
    for ends in camera:
        a, b = ends.copy()
        if max(a[2], b[2]) < near:
            continue
        if a[2] < near:
            a += (b - a) * ((near - a[2]) / (b[2] - a[2]))
        if b[2] < near:
            b += (a - b) * ((near - b[2]) / (a[2] - b[2]))
        pixels = np.stack((a, b)) @ K.T
        lines.append(pixels[:, :2] / pixels[:, 2, None])
    return lines


class CatalogPhotographs:
    """Use the appearance stage's own frame namespace, not IDs from a later bank."""
    def __init__(self, catalog, catalog_path):
        self.catalog_path = catalog_path
        self.views = {}
        self.objects = {}
        self.appearance_views = {}
        descriptor = catalog.get('appearance_stage')
        if not descriptor:
            return
        stage_path = resolve_catalog_file(descriptor, catalog_path)
        stage = json.loads(stage_path.read_text())
        input_path = resolve_catalog_file(stage['source_native_input'], stage_path)
        inputs = json.loads(input_path.read_text())
        frames_path = resolve_catalog_file(inputs['source_frames'], input_path)
        frames = json.loads(frames_path.read_text())
        rows = {r['source_image']: r for r in frames['frames']}
        for item in inputs['frames']:
            if item['name'] in rows:
                self.views[int(item['image_id'])] = (item, rows[item['name']])
        self.objects = {int(o['object_id']): o for o in inputs['objects']}
        appearance_path = resolve_catalog_file(stage['appearance'], stage_path)
        appearance = json.loads(appearance_path.read_text())
        evidence_path = resolve_catalog_file(appearance['proposals'], appearance_path)
        evidence = json.loads(evidence_path.read_text())
        native_by_name = {item['name']: i for i, (item, _) in self.views.items()}
        for obs in evidence['observations']:
            if obs['source_name'] not in native_by_name:
                continue
            native_id = native_by_name[obs['source_name']]
            item, _ = self.views[native_id]
            if item['source']['sha256'] != obs['source_image']['sha256']:
                raise ValueError('Appearance photograph differs from registered source')
            self.appearance_views[(int(obs['object_id']), int(obs['image_id']))] = native_id


    def choices(self, row):
        evidence = row.get('appearance_evidence', {})
        original_id = int(evidence.get('object_id', row['object_id']))
        ids = [self.appearance_views[(original_id, int(i))]
               for i in (evidence.get('parsed') or {}).get('observed_image_ids', [])
               if (original_id, int(i)) in self.appearance_views]
        ids += [m['image_id'] for m in self.objects.get(original_id, {}).get('masks', [])]
        ids = list(dict.fromkeys(int(i) for i in ids if int(i) in self.views))
        return {self.views[i][0]['name']: i for i in ids}

    def render(self, image_id, box):
        item, frame = self.views[image_id]
        path = resolve_catalog_file(item['source'], self.catalog_path)
        with Image.open(path) as source:
            photo = source.convert('RGB')
            photo.thumbnail((900, 900))
        K = np.asarray(frame['K'], float).copy()
        h, w = frame['depth_size']
        K[0] *= photo.width / w
        K[1] *= photo.height / h
        overlay = photo.copy()
        if box:
            draw = ImageDraw.Draw(overlay)
            for segment in project_segments(box_segments(box), K, np.asarray(frame['T_world_cam'], float)):
                xy = tuple(float(x) for x in np.clip(segment.ravel(), -1e6, 1e6))
                draw.line(xy, fill=(5, 10, 18), width=7)
                draw.line(xy, fill=SELECTED_COLOR, width=3)
        turns = item.get('applied_quarter_turns', 0)
        images = [Image.fromarray(rotate_image(np.asarray(im), turns)) for im in (photo, overlay)]
        width, height = images[0].size
        canvas = Image.new('RGB', (width * 2, height + 32), (8, 14, 25))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 9), 'Source photograph', fill='white')
        draw.text((width + 12, 9), 'Current 3D bounding box', fill='white')
        for i, im in enumerate(images):
            canvas.paste(im, (i * width, 32))
        return np.asarray(canvas)

    def camera(self, image_id):
        item, frame = self.views[image_id]
        K, pose, shape = rotate_pinhole_camera(
            frame['K'], frame['T_world_cam'], frame['depth_size'], item.get('applied_quarter_turns', 0))
        return pose[:3, 3], pose[:3, 3] + pose[:3, 2], -pose[:3, 1], 2 * np.arctan(shape[0] / (2 * K[1, 1]))


def gaussian_display_buffer(centers, covariances, rgb, opacity):
    """Pack Viser data with transparent SIMD padding; original membership is untouched.

    The installed sorter reads groups of four without guarding the last lane.
    Padding duplicates the last center/covariance with zero alpha, never a visible point.
    """
    count = len(centers)
    if not count:
        raise ValueError("A visible Gaussian layer requires nonempty membership")
    cov = covariances.reshape((-1, 9))[:, [0, 1, 2, 4, 5, 8]]
    buffer = np.concatenate((
        np.asarray(centers, np.float32).view(np.uint8),
        np.zeros((count, 4), np.uint8),
        cov.astype(np.float16).copy().view(np.uint8),
        (np.clip(rgb, 0, 1) * 255).astype(np.uint8),
        (np.clip(opacity, 0, 1) * 255).astype(np.uint8),
    ), axis=1).view(np.uint32)
    padding = (-count) % 4
    if padding:
        extra = np.repeat(buffer[-1:], padding, axis=0)
        extra[:, 7] &= np.uint32(0x00ffffff)
        buffer = np.concatenate((buffer, extra))
    return buffer
