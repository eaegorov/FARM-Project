"""Lazy tracks must preserve nearest-point support and empty-track filtering."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial import cKDTree
from farm_runtime.full_colmap_view_planner import build_sparse_track_index
from farm_runtime.quality.sparse_track_lookup import SparseTrackLookup


def point(x,ids):
    return SimpleNamespace(xyz=x,track=SimpleNamespace(elements=[SimpleNamespace(image_id=i) for i in ids]))


def reference_counts(index,queries):
    d,i=cKDTree(index.xyz_m).query(queries,distance_upper_bound=.1,workers=1)
    matched=np.unique(i[np.isfinite(d)&(i<len(index.xyz_m))]);counts={}
    for row in matched:
        for iid in index.image_ids_by_point[row]:counts[iid]=counts.get(iid,0)+1
    return counts,len(matched)


def test_generic_legacy_tracks_keep_exact_original_filtering_and_counts():
    rec=SimpleNamespace(points3D={7:point([0,0,0],[2,1,1]),2:point([1,0,0],[]),
        8:point([1.02,0,0],[3,None,4]),9:point([np.nan,0,0],[1]),10:point([2,0],[1])})
    expected=build_sparse_track_index(rec,meters_per_scene_unit=1.)
    actual=SparseTrackLookup(rec,meters_per_scene_unit=1.)
    np.testing.assert_array_equal(actual.point_ids,expected.point_ids)
    np.testing.assert_array_equal(actual.xyz_m,expected.xyz_m)
    for queries in [np.array([[.01,0,0],[1,0,0]]),np.zeros((0,3)),np.array([[100,0,0]])]:
        assert actual.counts(queries)==reference_counts(expected,queries)


def test_typed_native_tracks_are_only_materialized_when_queried_and_once():
    class Track:
        __module__='pycolmap'
        def __init__(self,ids):self.ids,self.reads=ids,0
        def length(self):return len(self.ids)
        @property
        def elements(self):
            self.reads+=1
            return [SimpleNamespace(image_id=i) for i in self.ids]
    tracks=[Track([7,3,7]),Track([9]),Track([])]
    rec=SimpleNamespace(points3D={i:SimpleNamespace(xyz=[float(i),0,0],track=t) for i,t in enumerate(tracks)})
    lookup=SparseTrackLookup(rec,meters_per_scene_unit=.5)
    assert [t.reads for t in tracks]==[0,0,0] and lookup.audit()['indexed_points']==2
    assert lookup.counts(np.array([[0,0,0],[0,0,0]]))==({3:1,7:1},1)
    assert lookup.counts(np.array([[0,0,0]]))==({3:1,7:1},1)
    assert [t.reads for t in tracks]==[1,0,0] and lookup.decoded_native_tracks==1
    assert lookup.counts(np.array([[.5,0,0]]))==({9:1},1)


@pytest.mark.parametrize('scale',[0,-1,np.nan,np.inf])
def test_bad_scale_rejected(scale):
    with pytest.raises(ValueError):SparseTrackLookup(SimpleNamespace(points3D={}),meters_per_scene_unit=scale)


@pytest.mark.parametrize('empty', [False, True])
def test_native_map_bulk_coordinates_preserve_filtering_order_and_lazy_tracks(empty):
    class NativeMap(dict):
        __module__ = 'pycolmap'

    class Track:
        __module__ = 'pycolmap'

        def __init__(self, ids):
            self.ids, self.reads = ids, 0

        def length(self):
            return len(self.ids)

        @property
        def elements(self):
            self.reads += 1
            return [SimpleNamespace(image_id=i) for i in self.ids]

    tracks = [Track([9, 2, 9]), Track([]), Track([4]), Track([7])]
    points = NativeMap() if empty else NativeMap({
        19: SimpleNamespace(xyz=np.array([2., 0, 0]), track=tracks[3]),
        2: SimpleNamespace(xyz=np.array([0., 0, 0]), track=tracks[0]),
        3: SimpleNamespace(xyz=np.array([1., 0, 0]), track=tracks[1]),
        4: SimpleNamespace(xyz=np.array([np.nan, 0, 0]), track=tracks[2]),
    })
    reconstruction = SimpleNamespace(points3D=points)
    expected = build_sparse_track_index(reconstruction, meters_per_scene_unit=.5)
    for track in tracks:
        track.reads = 0
    actual = SparseTrackLookup(reconstruction, meters_per_scene_unit=.5)
    np.testing.assert_array_equal(actual.point_ids, expected.point_ids)
    np.testing.assert_array_equal(actual.xyz_m, expected.xyz_m)
    assert [t.reads for t in tracks] == [0, 0, 0, 0]
    for queries in [np.array([[0., 0, 0], [1., 0, 0], [10., 0, 0]]),
                    np.zeros((0, 3))]:
        assert actual.counts(queries) == reference_counts(expected, queries)
    assert actual.decoded_native_tracks == (0 if empty else 2)
    assert [t.reads for t in tracks] == ([0, 0, 0, 0] if empty else [1, 0, 0, 1])
