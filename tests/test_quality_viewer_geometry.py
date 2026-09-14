import numpy as np
from farm_runtime.quality.viewer_geometry import box_segments, pick_box_edge, project_segments
from farm_runtime.obb_proposals import rotate_pinhole_camera


def test_box_has_twelve_edges_without_face_diagonals():
    box = dict(center_m=[2, 3, 8], dimensions_m=[2, 4, 6],
               rotation_world_from_box=[[0,-1,0],[1,0,0],[0,0,1]])
    lines = box_segments(box)
    assert lines.shape == (12, 2, 3)
    assert sorted(np.linalg.norm(lines[:, 1]-lines[:, 0], axis=1)) == [2]*4+[4]*4+[6]*4
    assert np.allclose(lines.mean(axis=(0,1)), box['center_m'])


def test_pick_edge_does_not_select_an_enclosing_box_face():
    box = dict(center_m=[0, 0, 6], dimensions_m=[2, 2, 2], rotation_world_from_box=np.eye(3))
    lines = {3:box_segments(box)}
    assert pick_box_edge(lines, [0,0,0], [0,0,1]) is None
    assert pick_box_edge(lines, [0,0,0], [1,1,5]) == 3
    assert pick_box_edge(lines, [0,0,0], [-1,-1,-5]) is None


def test_projection_clips_camera_plane_without_mirroring_hidden_edges():
    lines = np.array([[[0,0,-2],[1,0,2]], [[1,1,-3],[2,2,-1]]], float)
    projected = project_segments(lines, np.eye(3), np.eye(4), near=0.1)
    assert len(projected) == 1
    assert np.isfinite(projected[0]).all()
    assert np.allclose(projected[0][1], [0.5,0])


def test_rotated_photo_camera_matches_rotated_pixel_coordinates():
    K=np.array([[80,0,50],[0,90,40],[0,0,1]],float)
    pose=np.eye(4);point=np.array([[[0.2,0.3,2],[0.4,0.3,2]]])
    original=project_segments(point,K,pose)[0]
    rotated_K,rotated_pose,shape=rotate_pinhole_camera(K,pose,(80,100),1)
    result=project_segments(point,rotated_K,rotated_pose)[0]
    assert shape==(100,80)
    assert np.allclose(result,np.column_stack((original[:,1],99-original[:,0])))


def test_photographs_resolve_distinct_stage_ids_by_source_name_and_hash(tmp_path):
    import json,hashlib
    from farm_runtime.quality.viewer_geometry import CatalogPhotographs
    def save(name,data):
        p=tmp_path/name;p.write_text(json.dumps(data))
        return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
    frames=save('frames.json',{'frames':[{'source_image':'a.jpg'},{'source_image':'b.jpg'}]})
    inputs=save('input.json',{'source_frames':frames,'frames':[
        {'image_id':3,'name':'a.jpg','source':{'sha256':'a'}},
        {'image_id':99,'name':'b.jpg','source':{'sha256':'b'}}],
        'objects':[{'object_id':4,'masks':[{'image_id':3}]}]})
    evidence=save('evidence.json',{'observations':[
        {'object_id':4,'image_id':99,'source_name':'a.jpg','source_image':{'sha256':'a'}}]})
    appearance=save('appearance.json',{'proposals':evidence})
    stage=save('stage.json',{'source_native_input':inputs,'appearance':appearance})
    photos=CatalogPhotographs({'appearance_stage':stage},tmp_path/'catalog.json')
    row={'object_id':4,'appearance_evidence':{'parsed':{'observed_image_ids':[99]}}}
    assert photos.choices(row)=={'a.jpg':3}


def test_gaussian_display_padding_preserves_every_real_row_and_has_zero_alpha():
    from farm_runtime.quality.viewer_geometry import gaussian_display_buffer
    for n in range(1,9):
        centers=np.arange(n*3,dtype=np.float32).reshape(n,3)
        covariance=np.tile(np.eye(3,dtype=np.float32)[None],(n,1,1))
        rgb=np.full((n,3),0.5,np.float32);opacity=np.ones((n,1),np.float32)
        packed=gaussian_display_buffer(centers,covariance,rgb,opacity)
        assert packed.shape==((n+3)//4*4,8)
        assert np.array_equal(packed[:n,:3].copy().view(np.float32),centers)
        rgba=packed[:,7:8].copy().view(np.uint8).reshape(-1,4)
        assert np.all(rgba[:n,3]==255)
        assert np.all(rgba[n:,3]==0)
        assert np.all(opacity==1)
