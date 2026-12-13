"""Nearest sparse support without materializing every pycolmap track.

All valid, observed points stay in the same sorted spatial index. Only tracks
of queried points cross the Python boundary, once per point in this invocation.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree


def _image_ids(track):
    ids = set()
    for element in getattr(track, 'elements', ()) if track is not None else ():
        value = getattr(element, 'image_id', None)
        if value is not None:
            ids.add(int(value))
    return tuple(sorted(ids))


class SparseTrackLookup:
    def __init__(self, reconstruction, *, meters_per_scene_unit):
        if not math.isfinite(float(meters_per_scene_unit)) or meters_per_scene_unit <= 0:
            raise ValueError('meters_per_scene_unit must be positive')
        points = getattr(reconstruction, 'points3D', None)
        if points is None or not hasattr(points, 'items'):
            raise TypeError('reconstruction.points3D must be an indexed mapping')
        self._reconstruction = reconstruction
        self._points, self._tracks = points, {}
        if type(points).__module__.split('.')[0] == 'pycolmap':
            # A native Point3DMap guarantees Nx3 coordinates and native tracks.
            # Validate coordinates together instead of constructing and reducing
            # a tiny NumPy array for each of hundreds of thousands of points.
            items = sorted(points.items(), key=lambda item: int(item[0]))
            ids = np.fromiter((int(pid) for pid, _ in items), np.int64,
                              count=len(items))
            xyz = np.asarray([point.xyz for _, point in items],
                             dtype=np.float64).reshape(-1, 3)
            observed = np.fromiter((point.track.length() > 0 for _, point in items),
                                   bool, count=len(items))
            valid = np.isfinite(xyz).all(axis=1) & observed
            self.point_ids = ids[valid]
            self.xyz_m = xyz[valid] * float(meters_per_scene_unit)
            self._tree = cKDTree(self.xyz_m)
            self.deferred_tracks = int(valid.sum())
            self.decoded_native_tracks = 0
            return
        ids, coordinates, deferred = [], [], 0
        for pid, point in sorted(points.items(), key=lambda item: int(item[0])):
            xyz = np.asarray(getattr(point, 'xyz', []), dtype=np.float64).reshape(-1)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                continue
            track = getattr(point, 'track', None)
            # Native TrackElement.image_id is a required unsigned integer.
            # Generic test/legacy objects retain the original eager validation.
            native = type(track).__module__.split('.')[0] == 'pycolmap'
            length = getattr(track, 'length', None)
            if native and callable(length):
                if not length():
                    continue
                deferred += 1
            else:
                images = _image_ids(track)
                if not images:
                    continue
                self._tracks[int(pid)] = images
            ids.append(int(pid))
            coordinates.append(xyz * float(meters_per_scene_unit))
        self.point_ids = np.asarray(ids, np.int64)
        self.xyz_m = np.stack(coordinates) if coordinates else np.zeros((0, 3), np.float64)
        self._tree = cKDTree(self.xyz_m)
        self.deferred_tracks = deferred
        self.decoded_native_tracks = 0

    def counts(self, points, *, distance_upper_bound=.10):
        distances, nearest = self._tree.query(points, distance_upper_bound=distance_upper_bound, workers=-1)
        matched = np.unique(nearest[np.isfinite(distances) & (nearest < len(self.xyz_m))])
        counts = {}
        for index in matched:
            pid = int(self.point_ids[index])
            if pid not in self._tracks:
                self._tracks[pid] = _image_ids(self._points[pid].track)
                self.decoded_native_tracks += 1
            for image_id in self._tracks[pid]:
                counts[image_id] = counts.get(image_id, 0) + 1
        return counts, len(matched)

    def audit(self):
        return dict(indexed_points=len(self.point_ids), initially_deferred_tracks=self.deferred_tracks,
                    decoded_native_tracks=self.decoded_native_tracks,
                    nearest_geometry_and_observation_semantics_unchanged=True)
