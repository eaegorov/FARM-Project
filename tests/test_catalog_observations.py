"""Whole-mask scope and independent evidence guard against neighbor merges."""
from copy import deepcopy
import pytest
from farm_runtime.quality.catalog_observations import select_observed_families


def inputs():
    geometry = dict(groups=[dict(id=i, members=[2*i, 2*i+1]) for i in range(4)])
    catalog = dict(object_id_namespace=dict(geometry=dict(sha256='scene')),
        objects=[dict(object_id=i, source_group=dict(id=i, namespace_sha256='scene'),
                      native_gaussians=100, label='item', native_independent_timestamps=2)
                 for i in range(4)])
    return catalog, geometry


def view(ids, name, time=None, mask=None):
    return dict(joint_catalog_family=ids, source_name=name,
                physical_timestamp=time or name, mask_sha256=mask or name,
                joint_iou=.8)


def frame(name, time=None, singles=()):
    return dict(source_name=name, physical_timestamp=time or name,
                separate_fitting_objects=list(singles))


def test_two_whole_views_join_fragments_without_semantic_similarity():
    cat, geo = inputs()
    cat['objects'][1]['label'] = 'different detector category'
    before = deepcopy(cat)
    groups, _ = select_observed_families(cat, geo, [],
        [view([0,1], 'a'), view([0,1], 'b')], [frame('a'), frame('b')])
    assert groups == [dict(old_ids=[0,1])]
    assert cat == before


def test_larger_forbidden_mask_cannot_link_two_items_inside_it():
    cat, geo = inputs()
    # The enclosing object conflicts with one item. Removing it must not lend
    # its union-mask overlap to the two other, separate shelf objects.
    groups, proof = select_observed_families(cat, geo, [(0,2)],
        [view([0,1,2], 'a'), view([0,1,2], 'b')], [frame('a'), frame('b')])
    assert groups == []
    assert not proof['candidates'][0]['eligible']


def test_two_cameras_at_one_physical_moment_do_not_confirm_identity():
    cat, geo = inputs()
    groups, _ = select_observed_families(cat, geo, [],
        [view([0,1], 'a', 'same'), view([0,1], 'b', 'same')],
        [frame('a', 'same'), frame('b', 'same')])
    assert groups == []


def test_independent_separate_masks_veto_common_mask():
    cat, geo = inputs()
    groups, _ = select_observed_families(cat, geo, [],
        [view([0,1], 'a'), view([0,1], 'b')],
        [frame('a'), frame('b'), frame('c', singles=[0,1])])
    assert groups == []


def test_forbidden_common_mask_does_not_erase_separate_evidence():
    cat, geo = inputs()
    cat['objects'][2]['competing_scope_ids'] = [3]
    groups, _ = select_observed_families(cat, geo, [],
        [view([0,1], 'a'), view([0,1], 'b'), view([0,1,2], 'c')],
        [frame('a'), frame('b'), frame('c', singles=[0,1])])
    assert groups == []


def test_transitive_family_keeps_neighbor_prohibition():
    cat, geo = inputs()
    groups, _ = select_observed_families(cat, geo, [(0,4)],
        [view([0,1], 'a'), view([0,1], 'b'), view([1,2], 'c'), view([1,2], 'd')],
        [frame(x) for x in 'abcd'])
    assert groups == [dict(old_ids=[0,1])]


def test_duplicate_or_wrong_time_witness_fails():
    cat, geo = inputs()
    with pytest.raises(ValueError, match='exactly one'):
        select_observed_families(cat, geo, [], [view([0,1],'a')]*2, [frame('a')])
    with pytest.raises(ValueError, match='frame/time'):
        select_observed_families(cat, geo, [], [view([0,1],'a','other')], [frame('a')])
