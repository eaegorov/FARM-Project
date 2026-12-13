"""Numerically nonflat surfaces are not proof of resolved object volume."""
import numpy as np
import pytest
from tools.farm_shaper_bridge.core_geometry import certify_core_volume


def test_noisy_poster_is_not_a_volume_but_resolved_layers_are():
    rng=np.random.default_rng(20261211)
    x,y=np.meshgrid(np.linspace(-.28,.28,29),np.linspace(-.28,.28,29))
    plane=np.c_[x.ravel(),y.ravel(),rng.normal(2,.001,x.size)]
    result=certify_core_volume(plane,np.full(len(plane),.018))
    assert not result['certified'] and result['reason']=='core_volume_within_gaussian_footprint'
    layers=np.r_[plane,plane+[0,0,.2]]
    result=certify_core_volume(layers,np.full(len(layers),.018))
    assert result['certified'] and result['inscribed_radius_m'] > .09


@pytest.mark.parametrize('scale',[.001,1,1000])
@pytest.mark.parametrize('angle',[0.,.31,1.2])
def test_volume_certificate_is_rotation_translation_and_unit_invariant(scale,angle):
    core=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-.2,.2]])
    rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    result=certify_core_volume((core@rotation.T+[100,-20,53])*scale,np.full(len(core),.02*scale))
    assert result['certified']
    np.testing.assert_allclose(result['inscribed_radius_m'],.2*scale,rtol=1e-6)
    assert not certify_core_volume((core@rotation.T+[100,-20,53])*scale,np.full(len(core),.1*scale))['certified']


def test_flat_empty_and_invalid_core_abstain_or_reject():
    assert not certify_core_volume(np.zeros((0,3)),[])['certified']
    assert not certify_core_volume(np.zeros((4,3)),np.zeros(4))['certified']
    with pytest.raises(ValueError):
        certify_core_volume(np.full((4,3),np.nan),np.ones(4))
