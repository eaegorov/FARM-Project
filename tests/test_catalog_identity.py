"""Safety of delayed identity application, independent of scene-specific IDs."""
from copy import deepcopy
import pytest
from farm_runtime.quality.catalog_identity import select_catalog_families


def fixture():
    geometry = dict(groups=[dict(id=i, members=[2*i, 2*i+1]) for i in range(4)])
    objects = [dict(object_id=i, source_group=dict(id=i, namespace_sha256='abc'),
                    native_gaussians=100-i, label='object' if i else None)
               for i in range(4)]
    catalog = dict(object_id_namespace=dict(geometry=dict(sha256='abc')), objects=objects)
    return catalog, geometry, [dict(old_ids=[0, 1])]


def test_labelled_existing_record_survives_without_using_category_identity():
    cat, geo, proposals = fixture()
    cat['objects'][1]['label'] = 'different detector name'
    families, audit = select_catalog_families(cat, geo, proposals, [])
    assert families == {1: [0, 1]}
    assert audit[0]['accepted']
    assert cat['objects'][0]['label'] is None


@pytest.mark.parametrize('field,value', [
    ('label_refinement', {'source': 'a later scope selection'}),
    ('alternative_scope', {'bank': 'another scope'}),
    ('competing_scope_ids', [3]),
])
def test_old_identity_proof_cannot_override_changed_or_unresolved_scope(field, value):
    cat, geo, proposals = fixture()
    cat['objects'][0][field] = value
    families, audit = select_catalog_families(cat, geo, proposals, [])
    assert not families and not audit[0]['accepted']


def test_unconfirmed_observation_does_not_become_a_published_object():
    cat, geo, proposals = fixture()
    cat['objects'][0]['native_gaussians'] = 0
    families, audit = select_catalog_families(cat, geo, proposals, [])
    assert not families
    assert audit[0]['reason'] == 'fewer_than_two_nonempty_catalog_records'


def test_cannot_link_wins_over_a_proposed_union():
    cat, geo, proposals = fixture()
    families, audit = select_catalog_families(cat, geo, proposals, [(1, 2)])
    assert not families and audit[0]['reason'] == 'explicit_separate_object_evidence'


def test_existing_whole_object_cannot_bridge_separate_proposals():
    cat, geo, _ = fixture()
    cat['objects'][0]['object_family'] = dict(member_ids=[0, 2])
    cat['objects'] = [o for o in cat['objects'] if o['object_id'] != 2]
    families, audit = select_catalog_families(cat, geo, [dict(old_ids=[0, 1]), dict(old_ids=[2, 3])], [])
    assert not families
    assert all(r['reason'] == 'would_split_or_bridge_existing_family' for r in audit)


def test_aliases_compose_only_when_the_entire_existing_family_is_present():
    cat, geo, _ = fixture()
    cat['objects'][0]['object_family'] = dict(member_ids=[0, 2])
    cat['objects'] = [o for o in cat['objects'] if o['object_id'] != 2]
    before = deepcopy(cat)
    families, _ = select_catalog_families(cat, geo, [dict(old_ids=[0, 1, 2])], [])
    assert families == {1: [0, 1]}
    assert cat == before


def test_colliding_namespaces_and_overlapping_components_fail_closed():
    cat, geo, proposals = fixture()
    cat['objects'][0]['source_group']['namespace_sha256'] = 'different scene'
    with pytest.raises(ValueError, match='namespace'):
        select_catalog_families(cat, geo, proposals, [])
    cat, geo, proposals = fixture()
    with pytest.raises(ValueError, match='disjoint'):
        select_catalog_families(cat, geo, proposals + [dict(old_ids=[1, 2])], [])
