"""Tapered planform sizing and whole-triangle interblade clearance."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from pycartcaas.geometry3d import generate_surface
from pycartcaas.geometry3d.rotor_audit import blade_clearance, triangle_distance


def candidate(**updates):
    s = dict(type='rotor', blades=12, root_radius=.2, tip_radius=1., chord=.06,
             tip_chord=.45, pitch_degrees=20., camber=.025,
             planform_mesher='physical_lattice')
    return dict(s, **updates)


def test_triangle_distance_parallel_interior_and_intersection():
    a = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    assert triangle_distance(a, a + [0., 0., .3]) == pytest.approx(.3)
    # Neither triangle contains a vertex of the other in 3-D; an edge crosses
    # the interior of the horizontal face.
    crossing = np.array([[.2, .2, -1.], [.2, .2, 1.], [.8, .2, 1.]])
    assert triangle_distance(a, crossing) == 0.
    assert triangle_distance(a, a + [2., 0., 0.]) == pytest.approx(1.)
    assert triangle_distance(a, a) == 0.


def test_physical_planform_uniformity_and_geometry():
    mesh = generate_surface(candidate(), .0359375)
    quality = mesh.quality_report()
    assert quality['components'] == 12
    assert quality['nonmanifold_edges'] == quality['inconsistent_interior_edges'] == 0
    assert quality['edge_cv'] < .13
    assert quality['minimum_angle_degrees'] > 30
    assert abs(quality['edge_mean_over_target'] - 1) < .04
    assert cKDTree(mesh.vertices).query(mesh.vertices, k=2)[0][:, 1].min() > .75 * .03125
    assert mesh.metadata['mesher'] == 'physical_planform_triangular_lattice_delaunay'
    # Pitch/camber preserve area to within the small camber increase.
    assert 2.448 < mesh.areas.sum() < 2.46


def test_candidate_nonoverlap_is_whole_triangle_certificate():
    mesh = generate_surface(candidate(), .065)
    audit = blade_clearance(mesh, fluid_spacing=.03125)
    assert audit['disjoint_triangle_sector_certificate']
    assert audit['angular_gap_degrees'] > 5
    assert not audit['collision']
    assert .05 < audit['minimum_triangle_clearance'] < .06
    assert audit['minimum_triangle_clearance'] >= audit['sector_distance_lower_bound']


def test_old_constant_chord_twelve_blades_overlap():
    # Flat blades in one plane make the unsafe original enlargement explicit.
    mesh = generate_surface(candidate(chord=.45, camber=0., pitch_degrees=0.), .12)
    audit = blade_clearance(mesh)
    assert not audit['disjoint_triangle_sector_certificate']
    assert audit['collision']


def test_old_default_mesher_is_unchanged_and_invalid_selector_rejected():
    old = dict(type='rotor', blades=3, root_radius=.2, tip_radius=1., chord=.45,
               pitch_degrees=20., camber=.025)
    default = generate_surface(old, .0359375)
    explicit = generate_surface(dict(old, planform_mesher='mapped_rectangle'), .0359375)
    np.testing.assert_array_equal(default.vertices, explicit.vertices)
    np.testing.assert_array_equal(default.faces, explicit.faces)
    assert len(default.vertices) == 1056
    with pytest.raises(ValueError, match='planform_mesher'):
        generate_surface(candidate(planform_mesher='unknown'), .1)


def test_clearance_axis_center_and_azimuth_invariance():
    a = blade_clearance(generate_surface(candidate(blades=4), .14))
    b = blade_clearance(generate_surface(candidate(blades=4, axis=[1., 2., 3.],
                                 center=[.2, -.7, .9], azimuth_degrees=23.), .14))
    assert b['minimum_triangle_clearance'] == pytest.approx(a['minimum_triangle_clearance'], abs=2e-14)
    assert b['angular_gap_degrees'] == pytest.approx(a['angular_gap_degrees'], abs=2e-13)
