import json
from copy import deepcopy
import numpy as np
import pytest
from farm_runtime.quality.region_semantics import route_floor, validate_response, partition


def evidence():
    views=[dict(image_id=i,physical_timestamp=str(i),mask_fraction=.2) for i in (7,19)]
    response=dict(parsed={'views':[dict(image_id=i,label='concrete floor',role='building_surface',surface='floor',confidence='high',reason='Visible floor pixels') for i in (7,19)]},validation_error=None)
    return views,response


def test_requires_consistent_selected_region_name_not_just_surface_role():
    v,r=evidence();assert route_floor(v,r)
    for label in ('fire extinguisher','floor scrubber','cart floor','tabletop','sheet','walkway assembly'):
        q=deepcopy(r);q['parsed']['views'][0]['label']=label
        assert not route_floor(v,q)
    q=deepcopy(r);q['parsed']['views'][0]['role']='object';assert not route_floor(v,q)
    q=deepcopy(r);q['parsed']['views'][0]['confidence']='medium';assert not route_floor(v,q)


def test_independent_views_and_broad_masks_are_required():
    v,r=evidence();v[1]['physical_timestamp']=v[0]['physical_timestamp'];assert not route_floor(v,r)
    v,r=evidence();v[1]['mask_fraction']=.05;assert not route_floor(v,r)
    v,r=evidence();r['validation_error']='bad JSON';assert not route_floor(v,r)
    v,r=evidence();r['parsed']['views'][1]['image_id']=7;assert not route_floor(v,r)
    with pytest.raises(ValueError):validate_response('{"views":[],"views":[]}',[])


def test_context_partition_preserves_each_gaussian_and_attribute():
    bank=dict(object_ids=np.array([3,9,40]),indptr=np.array([0,2,5,5]),indices=np.array([1,4,2,7,8]),confidence=np.array([.2,.4,.7,.8,.9]),timestamp_support=np.array([2,4,5,2,3]))
    cat=dict(objects=[dict(object_id=i,native_gaussians=n) for i,n in [(3,2),(9,3),(40,0)]])
    retained,context=partition(cat,bank,{9})
    assert retained['indices'].tolist()==[1,4]
    assert context['indices'].tolist()==[2,7,8]
    assert retained['indptr'].tolist()==[0,2,2,2]
    for key in ('indices','confidence','timestamp_support'):
        np.testing.assert_array_equal(np.r_[retained[key],context[key]],bank[key])
    np.testing.assert_array_equal(retained['object_ids'],bank['object_ids'])
    with pytest.raises(ValueError):partition(cat,bank,{77})
    q=deepcopy(cat);q['objects'][0]['native_gaussians']=1
    with pytest.raises(ValueError):partition(q,bank,{9})
