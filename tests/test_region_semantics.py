import json
from copy import deepcopy
import numpy as np
import pytest
from farm_runtime.quality.region_semantics import (
    FLOOR_NAMES, is_floor_name, route_floor, validate_response, partition,
)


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


@pytest.mark.parametrize('label', [
    'wooden floor', 'wood floor', 'tile floor', 'tiled floor surface',
    'stone floor', 'vinyl floor', 'carpet floor', 'carpeted floor',
    'asphalt ground', 'asphalt road surface', 'polished marble floor',
    'rough concrete ground', 'textured laminate floor region',
    'WOODEN_FLOOR', 'stone-tiled floor',
])
def test_floor_material_does_not_change_region_routing(label):
    views, response = evidence()
    for row in response['parsed']['views']:
        row['label'] = label
    assert is_floor_name(label)
    assert route_floor(views, response)


@pytest.mark.parametrize('label', sorted(FLOOR_NAMES))
def test_historical_floor_names_still_route(label):
    views, response = evidence()
    for row in response['parsed']['views']:
        row['label'] = label
    assert route_floor(views, response)


@pytest.mark.parametrize('label', [
    'wooden floor scrubber', 'tile floor cleaner', 'vinyl floor mat',
    'cart floor', 'cabinet floor', 'walkway floor', 'walkway assembly',
    'concrete floor panel', 'floor of a cart', 'wooden platform',
    'wooden floor or table', 'floor beside machine', 'unknown floor',
    'polished textured worn wooden floor', 'wooden floor,', '',
])
def test_material_grammar_does_not_admit_equipment_or_ambiguous_regions(label):
    views, response = evidence()
    response['parsed']['views'][0]['label'] = label
    assert not is_floor_name(label)
    assert not route_floor(views, response)


@pytest.mark.parametrize('field,value', [
    ('role', 'object'), ('role', 'unclear'), ('surface', 'wall'),
    ('confidence', 'medium'), ('confidence', 'low'),
])
def test_recognized_material_does_not_override_negative_evidence(field, value):
    views, response = evidence()
    for row in response['parsed']['views']:
        row['label'] = 'wooden floor'
    response['parsed']['views'][0][field] = value
    assert not route_floor(views, response)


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


@pytest.mark.parametrize('surface,label', [
    ('wall', 'wall'), ('wall', 'painted concrete wall'), ('wall', 'brick wall surface'),
    ('ceiling', 'ceiling'), ('ceiling', 'suspended ceiling'), ('ceiling', 'white ceiling region'),
])
def test_wall_and_ceiling_need_two_independent_consistent_names(surface, label):
    from farm_runtime.quality.region_semantics import confirmed_surface, context_record
    expected = True
    views, response = evidence()
    for row in response['parsed']['views']:
        row.update(surface=surface, label=label)
    assert route_floor(views, response) is expected
    if expected:
        assert confirmed_surface(views, response) == surface
        obj = dict(object_id=9, native_gaussians=100, label='old label')
        context = context_record(obj, surface)
        assert context['label'] == f'{surface} region'
        assert context['prior_object_record'] == obj
    response['parsed']['views'][1]['confidence'] = 'medium'
    assert not route_floor(views, response)


@pytest.mark.parametrize('surface,label', [
    ('wall', 'wall cabinet'), ('wall', 'wall sign'), ('wall', 'wall poster'),
    ('wall', 'fire extinguisher'), ('wall', 'cabinet wall'), ('wall', 'equipment wall'),
    ('wall', 'concrete floor'), ('ceiling', 'ceiling fan'), ('ceiling', 'ceiling light'),
    ('ceiling', 'ceiling mounted air conditioner'), ('ceiling', 'light fixture'),
    ('ceiling', 'suspended ceiling light'),
])
def test_building_surface_role_never_overrides_equipment_or_surface_contradiction(surface, label):
    views, response = evidence()
    for row in response['parsed']['views']:
        row.update(surface=surface, label=label)
    assert not route_floor(views, response)


def test_disagreement_between_wall_and_ceiling_is_unknown():
    views, response = evidence()
    response['parsed']['views'][0].update(surface='wall', label='concrete wall')
    response['parsed']['views'][1].update(surface='ceiling', label='concrete ceiling')
    assert not route_floor(views, response)
    for fraction in (float('nan'), float('inf'), -1, 1.1):
        views[0]['mask_fraction'] = fraction
        assert not route_floor(views, response)
