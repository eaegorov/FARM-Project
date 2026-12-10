"""Final QA must bind actual post-cleanup IDs rather than old native reports."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from farm_runtime.native_object_geometry import fit_native_obb
from farm_runtime.quality.final_mask_audit import audit_arrays, export, family_members, load_bank, native_bindings, select_render_jobs
from farm_runtime.quality_baseline import describe_file


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from tools.farm_shaper_bridge import common

    rng = np.random.default_rng(309)
    data = np.zeros(64, dtype=[(key, '<f4') for key in ('x','y','z','opacity','scale_0','scale_1','scale_2')])
    for key in ('x','y','z'):data[key]=rng.uniform(-1,1,64)
    for key in ('scale_0','scale_1','scale_2'):data[key]=-4
    source=tmp_path/'source.ply';source.write_bytes(data.tobytes())
    table=SimpleNamespace(data=data,count=len(data))
    monkeypatch.setattr(common,'open_graphdeco_ply',lambda _:table)
    bank={'object_ids':np.array([5,7,11]),'indptr':np.array([0,16,32,32]),
          'indices':np.arange(32),'confidence':np.ones(32,np.float32),
          'timestamp_support':np.r_[np.ones(16,np.uint16),np.full(16,2,np.uint16)]}
    bankpath=tmp_path/'object_masks.npz';np.savez_compressed(bankpath,**bank)
    points=np.column_stack([data[k][:16] for k in ('x','y','z')])
    box=fit_native_obb(points,np.full(16,.5,np.float32),np.eye(3))
    points2=np.column_stack([data[k][16:32] for k in ('x','y','z')])
    box2=fit_native_obb(points2,np.full(16,.5,np.float32),np.eye(3))
    catalog={'schema':'farm.quality-object-assembly.v1','closed_test_opened':False,'release_eligible':False,
             'source_ply':describe_file(source),'source_gaussian_count':64,'meters_per_scene_unit':1.,
             'native_mask_bank':dict(describe_file(bankpath),path=bankpath.name),
             'objects':[{'object_id':5,'native_gaussians':16,'observed_obb':box,
                         'quality':{'flags':['unresolved_nested_scope']},'semantic_status':'unverified_model_proposal'},
                        {'object_id':7,'native_gaussians':16,'observed_obb':box2},
                        {'object_id':8,'native_gaussians':0,'observed_obb':None}]}
    path=tmp_path/'catalog.json';path.write_text(json.dumps(catalog))
    return path,catalog,bank,table


def test_audit_exact_current_bank_preserves_inputs_and_marks_uncertainty(inputs,tmp_path):
    path,catalog,bank,_=inputs;before=path.read_bytes();oldbank=(path.parent/'object_masks.npz').read_bytes()
    report=export(path,tmp_path/'audit')
    assert report['passed'] and report['records']==3 and report['nonempty']==2 and report['memberships']==32
    assert report['source_catalog']==describe_file(path)
    assert report['native_mask_bank']['sha256']==catalog['native_mask_bank']['sha256']
    assert report['objects'][0]['single_timestamp_fraction']==1
    assert report['objects'][1]['single_timestamp_fraction']==0
    assert report['objects'][0]['box_matches_final_membership']
    assert 'unresolved_nested_scope' in report['objects'][0]['flags']
    assert report['objects'][2]['structural_state']=='empty'
    assert all(report[k] is False for k in ['quality_accepted','release_eligible','semantic_accuracy_validated',
                                           'mask_completeness_validated','physical_size_validated','source_or_memberships_changed'])
    assert path.read_bytes()==before and (path.parent/'object_masks.npz').read_bytes()==oldbank
    with pytest.raises(ValueError,match='new final-mask'):export(path,tmp_path/'audit')


@pytest.mark.parametrize('fault',['stale_box','count','unknown_owner','duplicate_object','nonfinite_geometry'])
def test_bad_final_bindings_do_not_create_output(inputs,tmp_path,fault):
    path,catalog,bank,table=inputs
    if fault=='stale_box':catalog['objects'][0]['observed_obb']['dimensions_m'][0]+=1
    elif fault=='count':catalog['objects'][0]['native_gaussians']+=1
    elif fault=='unknown_owner':catalog['objects']=catalog['objects'][1:]
    elif fault=='duplicate_object':catalog['objects'].append(deepcopy(catalog['objects'][0]))
    else:table.data['x'][0]=np.nan
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError):export(path,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('fault',['confidence_nan','confidence_range','support_zero','support_float','unsorted','duplicate_ownership'])
def test_bank_audit_rejects_invalid_source_membership(inputs,tmp_path,fault):
    _,_,bank,_=inputs
    if fault=='confidence_nan':bank['confidence'][0]=np.nan
    elif fault=='confidence_range':bank['confidence'][0]=1.1
    elif fault=='support_zero':bank['timestamp_support'][0]=0
    elif fault=='support_float':bank['timestamp_support']=bank['timestamp_support'].astype(float)
    elif fault=='unsorted':bank['indices'][[0,1]]=bank['indices'][[1,0]]
    else:bank['indices'][16]=bank['indices'][0]
    path=tmp_path/'badbank.npz';np.savez_compressed(path,**bank)
    with pytest.raises(ValueError):load_bank(path,64)


def test_current_rows_change_membership_hash_and_cannot_use_old_box(inputs):
    _,catalog,bank,table=inputs
    first,_=audit_arrays(catalog,bank,table)
    bank['indices'][0]=63
    bank['indices'][:16].sort()
    with pytest.raises(ValueError,match='stale'):audit_arrays(catalog,bank,table)
    ids=bank['indices'][:16]
    points=np.column_stack([table.data[k][ids] for k in ('x','y','z')])
    catalog['objects'][0]['observed_obb']=fit_native_obb(points,np.full(16,.5,np.float32),np.eye(3))
    second,_=audit_arrays(catalog,bank,table)
    assert first[0]['membership_sha256']!=second[0]['membership_sha256']
    assert first[1]['membership_sha256']==second[1]['membership_sha256']


def test_family_observations_use_exact_original_members_and_reject_ambiguity():
    assert family_members({'object_id':5})==[5]
    assert family_members({'object_id':5,'object_family':{'member_ids':[5,12]}})==[5,12]
    for values in [[],[5,5],['5'],[True]]:
        with pytest.raises(ValueError):family_members({'object_id':5,'object_family':{'member_ids':values}})


def test_bounds_and_render_failure_leave_no_partial_result(inputs,tmp_path,monkeypatch):
    path,_,_,_=inputs
    with pytest.raises(ValueError,match='timestamps'):export(path,tmp_path/'bad',views_per_object=3)
    with pytest.raises(ValueError,match='config'):export(path,tmp_path/'bad',render=True)
    from farm_runtime.quality import final_mask_audit
    def fail(*args):raise RuntimeError('synthetic renderer failure')
    monkeypatch.setattr(final_mask_audit,'render_final',fail)
    with pytest.raises(RuntimeError):export(path,tmp_path/'bad',render=True,config_path=tmp_path/'cfg')
    assert not (tmp_path/'bad').exists()


def test_extra_npz_arrays_are_not_silently_admitted(inputs,tmp_path):
    _,_,bank,_=inputs
    path=tmp_path/'extra.npz';np.savez_compressed(path,**bank,unknown=np.array([1]))
    with pytest.raises(ValueError,match='exactly'):load_bank(path,64)


def test_confirmed_observation_input_takes_precedence_and_invalid_never_falls_back(inputs,tmp_path):
    path,catalog,_,_=inputs
    direct=tmp_path/'earlier-input.json';direct.write_text('{}')
    confirmed=tmp_path/'confirmed-input.json';confirmed.write_text('{"version":"later"}')
    config=tmp_path/'config.json';config.write_text('{}')
    output=tmp_path/'native-output.json'
    native={'schema':'farm.native-observation-pilot.v1','source_ply':catalog['source_ply'],
            'input':describe_file(confirmed),'config':describe_file(config),'closed_test_opened':False}
    output.write_text(json.dumps(native))
    catalog.update(source_native_input=describe_file(direct),confirmed_native_output=describe_file(output))
    selected,selected_config,producer=native_bindings(catalog,path)
    assert selected==confirmed and selected_config==config and producer==describe_file(output)
    output.write_text('{}')
    with pytest.raises(ValueError):native_bindings(catalog,path)
    catalog.pop('confirmed_native_output')
    assert native_bindings(catalog,path)==(direct,None,None)


def test_family_union_and_two_distinct_times_are_used_without_old_membership(tmp_path,monkeypatch):
    from tools.farm_shaper_bridge import common
    masks={}
    for member in [5,12]:
        for frame in [0,1,2]:
            value=np.zeros((4,4),bool)
            value[member%4,frame:frame+2]=True
            masks[member,frame]=value
    frames=[SimpleNamespace(physical_timestamp=stamp,depth_size=(4,4)) for stamp in ['same','same','other']]
    run=SimpleNamespace(objects=[SimpleNamespace(object_id=member,observations=[SimpleNamespace(image_id=i,object_id=member) for i in [0,1,2]]) for member in [5,12]],frame=lambda i:frames[i])
    monkeypatch.setattr(common,'resolve_mask_path',lambda run,obs:(obs.object_id,obs.image_id))
    monkeypatch.setattr(common,'load_mask_pair',lambda path,shape:(masks[path],masks[path],'a'*64))
    catalog={'objects':[{'object_id':5,'object_family':{'member_ids':[5,12]}},{'object_id':99}]}
    jobs,skipped=select_render_jobs(catalog,run,{5:np.array([13,15]),99:np.array([],int)})
    assert set(jobs)=={0,2} and skipped==[{'object_id':99,'reason':'empty_final_mask'}]
    for frame,items in jobs.items():
        assert len(items)==1 and items[0][0]==5
        assert np.array_equal(items[0][1]['mask'],masks[5,frame]|masks[12,frame])
        assert {row['object_id'] for row in items[0][1]['sources']}=={5,12}
    one,_=select_render_jobs(catalog,run,{5:np.array([13]),99:np.array([],int)},1)
    assert set(one)=={0}


def test_audit_refuses_symlink_sources(inputs,tmp_path):
    path,catalog,_,_=inputs
    link=tmp_path/'linked-source.ply';link.symlink_to(catalog['source_ply']['path'])
    catalog['source_ply']=dict(catalog['source_ply'],path=str(link))
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError,match='symlink'):export(path,tmp_path/'out')
