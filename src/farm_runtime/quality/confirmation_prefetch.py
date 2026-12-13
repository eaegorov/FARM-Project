"""One bounded, process-local COLMAP prefetch before camera planning.

Only camera poses and sparse geometry/tracks are read. No RGB, masks, camera
selection or ownership are inferred here. The consumer still validates its own
settings and records full source fingerprints. Samples below guard mutation of
the already loaded resource; they are not content provenance.
"""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
import math
import threading
import time

from farm_runtime.file_fingerprints import sampled_file_state

_PENDING = None
_LOCK = threading.Lock()


def _key(model, scale):
    model = Path(model).resolve(strict=True)
    if not math.isfinite(float(scale)) or scale <= 0:
        raise ValueError('positive COLMAP metric scale required')
    files = sorted(p for p in model.iterdir()
                   if p.is_file() and p.suffix in ('.bin', '.txt'))
    if not files:
        raise ValueError('local COLMAP model files required')
    return dict(model=str(model), scale=float(scale),
                assets=[sampled_file_state(p) for p in files])


def _load(model, scale):
    import pycolmap
    from farm_runtime.colmap_pose_reader import read_colmap_cameras_and_poses
    from farm_runtime.quality.sparse_track_lookup import SparseTrackLookup
    poses = read_colmap_cameras_and_poses(Path(model))
    reconstruction = pycolmap.Reconstruction(str(model))
    sparse = SparseTrackLookup(reconstruction, meters_per_scene_unit=scale)
    return poses, sparse


def _checked_load(key):
    started = time.monotonic()
    value = _load(key['model'], key['scale'])
    if _key(key['model'], key['scale']) != key:
        raise ValueError('COLMAP source changed during prefetch')
    return value, time.monotonic() - started


def start(model, scale):
    """Start at most one CPU reader; the task is counted inside the run wall."""
    global _PENDING
    key = _key(model, scale)
    with _LOCK:
        if _PENDING is not None:
            if _PENDING[0] != key:
                raise ValueError('different COLMAP prefetch already pending')
            return dict(started=False, already_pending=True)
        future = Future()
        _PENDING = key, future

        def work():
            try:
                future.set_result(_checked_load(key))
            except BaseException as exc:
                future.set_exception(exc)

        threading.Thread(target=work, name='farm-colmap-prefetch', daemon=True).start()
    return dict(started=True, already_pending=False)


def consume(model, scale):
    """Use the matching prefetch once, or load synchronously without caching."""
    global _PENDING
    key = _key(model, scale)
    with _LOCK:
        pending = _PENDING
        if pending is not None:
            if pending[0] != key:
                raise ValueError('COLMAP prefetch source or scale changed')
            _PENDING = None
    started = time.monotonic()
    value, load_seconds = (pending[1].result() if pending is not None
                           else _checked_load(key))
    if _key(model, scale) != key:
        raise ValueError('COLMAP source changed before prefetch consumption')
    return value, dict(prefetch_used=pending is not None,
                       consumer_wait_seconds=time.monotonic() - started,
                       load_seconds=load_seconds,
                       mutation_guard='stat and fresh samples, not content provenance')
