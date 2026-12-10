"""Flat-plate cascade driver (examples/three_dimensional/run_flat_plate_cascade.py) on CPU: blade count from the
interblade phase angle, the r = 0 acoustic branches, and a few steps of every excitation on a coarse grid
(transpiration velocity, incident gust and acoustic waves through the sponge, stage-weighted marker loads)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
pytest.importorskip('torch')


def driver():
    spec = importlib.util.spec_from_file_location('run_flat_plate_cascade',
                                                  REPO / 'examples/three_dimensional/run_flat_plate_cascade.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blade_count_and_acoustic_branches():
    d = driver()
    assert d.blade_count(90) == 4 and d.blade_count(-120) == 3 and d.blade_count(30) == 12 and d.blade_count(180) == 2
    with pytest.raises(ValueError):
        d.blade_count(29.0, limit=12)
    # cut on: two real axial roots with upstream / downstream group velocities
    zeta, mach, lam, sigma = math.radians(30), 0.5, 3.0, math.radians(30)
    velocity = (mach * math.cos(zeta), mach * math.sin(zeta))
    k_up, k_dn = d.acoustic_axial_wavenumbers(lam * mach, -sigma, velocity)
    for kx in (k_up, k_dn):
        k2 = kx * kx + sigma * sigma
        doppler = lam * mach - velocity[0] * kx + velocity[1] * sigma
        assert doppler * doppler == pytest.approx(k2, rel=1e-12)
    assert k_up < k_dn
    # cut off
    assert d.acoustic_axial_wavenumbers(0.2 * 0.5, -math.radians(-120) / 0.8, velocity) is None


@pytest.mark.parametrize('excitation', ('bending', 'torsion', 'gust', 'wave_up', 'wave_down'))
def test_cascade_driver_runs_on_cpu(excitation, tmp_path):
    sigma = '90' if excitation.startswith('wave') else '180'    # the r = 0 mode is cut on at 90 deg
    summary = driver().main(['--plain', '--device', 'cpu', '--ib-solver', 'direct', '--cells-per-chord', '12',
                             '--s-over-c', '1', '--stagger', '30', '--mach', '0.5', '--lam', '3', '--sigma', sigma,
                             '--upstream', '1', '--downstream', '1', '--sponge', '1', '--excitation', excitation,
                             '--max-steps', '12', '--ramp-periods', '0', '--out', str(tmp_path)])
    assert summary['blades'] == (4 if excitation.startswith('wave') else 2)
    assert summary['boundary_condition'] == 'sponge'
    assert len(summary['jump']) == summary['markers_per_chord']
    assert np.isfinite(summary['force']).all() and np.isfinite(summary['moment']).all()
    if excitation in ('bending', 'torsion'):
        # every blade carries the same response at its own phase (up to the start-up transient)
        assert summary['force_blade_spread'] <= 1e-3 * max(1.0, abs(complex(*summary['force'])))
        assert not summary['initial_incident']
    else:
        # the incident wave fills the domain from t = 0 (the blades start together, so their phases relax later)
        assert summary['initial_incident']
    if excitation.startswith('wave'):
        assert summary['acoustic_r0_cut_on'] and set(summary['modes']) == {'up', 'down'}
    assert (tmp_path / 'cascade.json').exists() and (tmp_path / 'field.npz').exists()
    field = np.load(tmp_path / 'field.npz')
    nx, ny, _ = summary['grid']
    for name in ('p', 'u', 'v'):      # first-harmonic pressure and velocity (z-averaged)
        assert field[name].shape == (ny, nx) and np.isfinite(field[name]).all()


def test_cascade_default_oblique_pml_metadata(tmp_path):
    run = driver().main(['--plain','--device','cpu','--ib-solver','direct','--cells-per-chord','12',
                         '--s-over-c','1','--stagger','45','--mach','.7','--lam','1','--sigma','90',
                         '--upstream','1','--downstream','1','--layer-length','1','--excitation','wave_up',
                         '--max-steps','8','--out',str(tmp_path)])
    assert run['boundary_condition']=='nonlinear_pml' and run['pml_formulation']=='euler'
    assert run['absorbing_cells']==12 and run['pml_sigma_max']==20
    assert 'sponge' not in run
    with np.load(tmp_path/'field.npz') as field:
        assert field['boundary_condition'].item()=='nonlinear_pml' and field['absorbing_cells'].item()==12


def test_cascade_driver_adaptive_filter_activity(tmp_path):
    """--dc-filter runs the adaptive discontinuity-capturing filter at every stage projection and records where its
    pressure sensor is active (by region relative to the blades) over the averaging window."""
    summary = driver().main(['--plain', '--device', 'cpu', '--ib-solver', 'direct', '--cells-per-chord', '12',
                             '--s-over-c', '1', '--stagger', '30', '--mach', '0.5', '--lam', '3', '--sigma', '180',
                             '--upstream', '1', '--downstream', '1', '--sponge', '1', '--excitation', 'torsion',
                             '--amplitude', '0.01', '--max-steps', '16', '--ramp-periods', '0',
                             '--dc-filter', '--dc-threshold', '1e-8', '--out', str(tmp_path)])
    assert summary['dc_filter'] and summary['dc_threshold'] == 1e-8
    activity = summary['dc_activity']
    assert activity['samples'] > 0
    regions = ('leading_edge', 'chord', 'trailing_edge', 'wake', 'elsewhere')
    assert set(activity['active_by_region']) == set(regions)
    nx, ny, _ = summary['grid']
    assert sum(activity['cells_by_region'].values()) == nx * ny
    assert activity['active_cells'] == sum(activity['active_by_region'].values())
    # a vibrating plate at this amplitude trips the sensor on the blades, not in the far field
    assert activity['active_by_region']['leading_edge'] + activity['active_by_region']['chord'] > 0
    assert 0.0 < activity['max_sigma'] <= 1.0
    field = np.load(tmp_path / 'field.npz')
    assert field['dc_max'].shape == (ny, nx) and float(field['dc_max'].max()) == activity['max_sigma']
    assert np.isfinite(summary['force']).all() and np.isfinite(summary['moment']).all()


def test_activity_regions_band_edge():
    """The filter-activity regions put the cell rows within 3h of a chord line in the blade band on every grid: with
    h = 1/65 (3h not exact in binary) the rows exactly 3h from an unstaggered chord fell outside it by round-off for
    most leading-edge positions. The five regions partition the grid."""
    d = driver()
    h = 1.0 / 65
    y = np.arange(65) * h
    x = np.arange(-13, 78) * h
    mid = (x > 0.1 + 1e-12) & (x < 0.9 - 1e-12)
    for j0 in range(len(y)):
        regions = d.activity_regions(x, y, [np.array([0.0, y[j0], 0.0])], (1.0, 0.0), (0.0, 1.0), 1.0, h)
        assert (regions['chord'][:, mid].sum(axis=0) == 7).all()
        assert (sum(m.astype(int) for m in regions.values()) == 1).all()


def test_absorbing_layer_check():
    """Longest cut-on axial wavelength the sponges must take: the Verdon configuration's downstream r = 0 wave is
    28.7 chords long (a 3-chord sponge reflected it strongly, 20 chords did not); at lambda 0.2 / sigma -45 deg every
    acoustic mode is cut off."""
    d = driver()
    zeta = math.radians(45)
    vel = (0.7 * math.cos(zeta), 0.7 * math.sin(zeta))
    short = d.absorbing_layer_check(1.0 * 0.7, -math.radians(90) / 1.0, 1.0, vel, 3.0)
    assert short['longest_axial_wavelength'] == pytest.approx(28.659, rel=1e-3)
    assert not short['ok'] and short['sponge_over_longest'] == pytest.approx(3.0 / 28.659, rel=1e-3)
    assert any(m['r'] == 0 for m in short['cut_on_modes'])
    assert d.absorbing_layer_check(0.7, -math.pi / 2, 1.0, vel, 20.0)['ok']
    vel = (0.5 * math.cos(zeta), 0.5 * math.sin(zeta))
    low = d.absorbing_layer_check(0.2 * 0.5, math.radians(45), 1.0, vel, 3.0)
    assert low['cut_on_modes'] == [] and low['longest_axial_wavelength'] is None and low['ok']
