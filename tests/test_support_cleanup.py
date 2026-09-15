"""Native support cleanup must remove source rows, never just resize the box."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.support_cleanup import export
from farm_runtime.quality.scene_profile import compile_plan
from farm_runtime.quality_baseline import describe_file

@pytest.fixture
def source(tmp_path, monkeypatch):
    from tools.farm_shaper_bridge import common
    x,y=np.meshgrid(np.arange(10)*.01,np.arange(10)*.01)
    core=np.column_stack((x.ravel(),y.ravel(),np.zeros(100)))
    near=np.column_stack((.25+np.arange(5)*.005,np.zeros(5),np.zeros(5)))
    island=np.column_stack((2+np.arange(4)*.005,np.zeros(4),np.zeros(4)))
    large=np.column_stack((4+np.arange(10)*.005,np.zeros(10),np.zeros(10)))
    xyz=np.concatenate((core,near,island,large)).astype(np.float32)
    data=np.zeros(len(xyz),dtype=[(k,'f4') for k in ('x','y','z','opacity','scale_0','scale_1','scale_2')])
    for a,k in enumerate(('x','y','z')):data[k]=xyz[:,a]
    for k in ('scale_0','scale_1','scale_2'):data[k]=np.log(.012)
    ply=tmp_path/'scene.ply';ply.write_bytes(data.tobytes())
    monkeypatch.setattr(common,'open_graphdeco_ply',lambda _:SimpleNamespace(data=data,count=len(data)))
    bank=tmp_path/'object_masks.npz'
    np.savez_compressed(bank,object_ids=np.array([7,11]),indptr=np.array([0,len(data),len(data)]),indices=np.arange(len(data)),confidence=np.linspace(.8,1,len(data)).astype(np.float32),timestamp_support=np.full(len(data),2,np.uint16))
    with np.load(bank) as z:weights=.5*z['confidence']
    box=fit_native_obb(xyz,weights,np.eye(3))
    obj=dict(object_id=7,label='whole machine',caption='assembly with disconnected parts',native_gaussians=len(data),observed_obb=box)
    catalog=dict(schema='farm.quality-scene-catalog.v1',closed_test_opened=False,source_ply=describe_file(ply),source_gaussian_count=len(data),meters_per_scene_unit=1.,native_mask_bank=describe_file(bank),objects=[obj,dict(object_id=11,label='empty',native_gaussians=0,observed_obb=None)])
    cp=tmp_path/'catalog.json';cp.write_text(json.dumps(catalog))
    return cp,bank,catalog

def test_removal_preserves_parts_labels_confidence_source_and_recoverable_rows(source,tmp_path):
    cp,bp,catalog=source;old=cp.read_bytes();bankbytes=bp.read_bytes()
    out=tmp_path/'new';result=export(cp,out)
    assert result['removed_gaussians']==4
    c=json.loads((out/'catalog.json').read_text());row=c['objects'][0]
    assert row['native_gaussians']==115 and row['label']==catalog['objects'][0]['label']
    assert row['caption']==catalog['objects'][0]['caption']
    with np.load(bp) as before,np.load(out/'object_masks.npz') as after,np.load(out/'removed_masks.npz') as removed:
        assert removed['indices'].tolist()==[105,106,107,108]
        assert set(after['indices'])|set(removed['indices'])==set(before['indices'])
        assert not set(after['indices'])&set(removed['indices'])
        np.testing.assert_array_equal(after['confidence'],before['confidence'][after['indices']])
        np.testing.assert_array_equal(after['timestamp_support'],before['timestamp_support'][after['indices']])
        assert after['indptr'][-1]==after['indptr'][-2]==115
    assert c['objects'][1]==catalog['objects'][1]
    assert cp.read_bytes()==old and bp.read_bytes()==bankbytes
    assert not list(tmp_path.glob('.native-support-*'))
    with pytest.raises(ValueError,match='new support'):export(cp,out)

def test_stale_geometry_and_changed_source_fail_before_export(source,tmp_path):
    cp,bp,c=source;c['objects'][0]['observed_obb']['dimensions_m'][0]+=1;cp.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='exact native support'):export(cp,tmp_path/'stale')
    assert not (tmp_path/'stale').exists()
    bp.write_bytes(bp.read_bytes()+b'changed')
    with pytest.raises(ValueError):export(cp,tmp_path/'changed')

def test_cleanup_is_explicit_after_assembly_and_before_final_geometry(tmp_path):
    args=SimpleNamespace(initial_views=12,adaptive_views=8,vocabulary_views=8,native_groups=128,semantic_groups=64,alternatives=16,world_up=[0,-1,0],runtimes=None,rgbd=tmp_path/'rgbd',ply=tmp_path/'scene.ply',vlm_model=tmp_path/'vlm',sam_model=tmp_path/'sam',project_root=tmp_path,scene_id='unseen_scene',output_root=tmp_path/'output',catalog_identities=True,catalog_observations=True,final_geometry=True)
    baseline=compile_plan(args);args.clean_remote_support=True;trial=compile_plan(args)
    a={s['id']:s for s in baseline['pipeline']['stages']};b={s['id']:s for s in trial['pipeline']['stages']}
    for name in a.keys()-{'final_geometry'}:assert a[name]==b[name]
    assert b['support_cleanup']['needs']==['catalog_observations']
    assert b['final_geometry']['needs']==['support_cleanup']
    assert '${run_dir}/quality/support_cleanup/catalog.json' in b['final_geometry']['fingerprint_inputs']
    assert len(b)==len(a)+1
    args.region_semantics=True
    with_regions=compile_plan(args)
    stages={s['id']:s for s in with_regions['pipeline']['stages']}
    assert stages['region_semantics']['needs']==['catalog_observations']
    assert stages['support_cleanup']['needs']==['region_semantics']
    assert stages['final_geometry']['needs']==['support_cleanup']
    for name in b.keys()-{'support_cleanup'}:assert stages[name]==b[name]
    args.final_geometry=False
    with pytest.raises(ValueError,match='requires final'):compile_plan(args)
