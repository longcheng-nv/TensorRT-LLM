"""Explicit LES eddy viscosity (core3d/sgs.py) on CPU: model values for analytic velocity gradients, the prepared
effective viscosity of the energy-stable operator, masking in absorbing layers, the default path unchanged and the
time-step limit."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
torch = pytest.importorskip('torch')

from pycartcaas.core3d import sgs  # noqa: E402
from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402


def config(model, **changes):
    values = dict(nx=16, ny=12, nz=10, length_x=2., length_y=1.5, length_z=1.25, ns_flag=1,
                  viscous_scheme='energy_stable', backend='torch', device='cpu', periodic_axes=('x', 'y', 'z'),
                  les_model=model)
    values.update(changes)
    return CaseConfig3D(**values)


def uniform_gradient(g, shape=(4, 3, 5)):
    return [[torch.full(shape, float(g[i][j]), dtype=torch.float64) for j in range(3)] for i in range(3)]


def nu(model, g, **changes):
    c = config(model, **changes)
    like = torch.ones((4, 3, 5), dtype=torch.float64)
    value = sgs.kinematic_eddy_viscosity(uniform_gradient(g), c, like)
    return float(value.reshape(-1)[0]), c


def delta2(c):
    hx, hy, hz = c.spacing
    return ((hx ** (2 / 3)) * (hy ** (2 / 3))) * (hz ** (2 / 3))


@pytest.mark.parametrize('model', ('smagorinsky', 'wale', 'vreman'))
def test_zero_gradient_gives_zero_viscosity(model):
    assert nu(model, np.zeros((3, 3)))[0] == 0.0


def test_pure_shear():
    gamma = 0.7
    g = np.zeros((3, 3))
    g[0][1] = gamma                      # du/dy
    value, c = nu('smagorinsky', g)
    assert value == pytest.approx(0.17 ** 2 * delta2(c) * gamma, rel=1e-14)
    assert nu('wale', g)[0] == 0.0       # WALE vanishes in pure shear
    assert nu('vreman', g)[0] == 0.0     # so does Vreman's model


def test_solid_body_rotation():
    omega = 1.3
    g = np.zeros((3, 3))
    g[0][1], g[1][0] = -omega, omega
    assert nu('smagorinsky', g)[0] == 0.0
    value, c = nu('wale', g)
    assert value == pytest.approx(0.5 ** 2 * delta2(c) * (2 / 3) ** 0.25 * omega, rel=1e-13)
    value, c = nu('vreman', g)
    hx, hy, _ = c.spacing
    assert value == pytest.approx(2.5 * 0.17 ** 2 * hx * hy * omega / math.sqrt(2), rel=1e-13)


def test_axisymmetric_strain_and_constant_override():
    a = 0.4
    g = np.diag([-a / 2, -a / 2, a])
    value, c = nu('smagorinsky', g)
    assert value == pytest.approx(0.17 ** 2 * delta2(c) * math.sqrt(3) * a, rel=1e-14)
    value, c = nu('smagorinsky', g, les_constant=0.1)
    assert value == pytest.approx(0.1 ** 2 * delta2(c) * math.sqrt(3) * a, rel=1e-14)
    assert nu('vreman', g)[0] > 0 and nu('wale', g)[0] > 0


def test_numpy_and_torch_agree():
    rng = np.random.default_rng(4)
    c = config('wale')
    g = rng.normal(size=(3, 3, 4, 3, 5))
    for model in ('smagorinsky', 'wale', 'vreman'):
        cm = replace(c, les_model=model)
        a = sgs.kinematic_eddy_viscosity(g, cm, np.ones((4, 3, 5)))
        b = sgs.kinematic_eddy_viscosity(torch.as_tensor(g), cm, torch.ones((4, 3, 5), dtype=torch.float64))
        assert np.allclose(a, b.numpy(), rtol=1e-14, atol=0)
        assert np.all(a >= 0)


def state(c, seed=3):
    from pycartcaas.backend import get_backend
    from pycartcaas.core3d.state import conservative
    rng = np.random.default_rng(seed)
    nz, ny, nx = c.shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    rho = 1 + .01 * np.sin(.7 * x + .3 * y + .5 * z)
    velocity = np.stack([.05 * np.cos(.4 * x - .6 * z), .04 * np.sin(.5 * y + .2 * x), .1 + .03 * np.cos(.3 * z + .4 * y)])
    velocity = velocity + .003 * rng.normal(size=velocity.shape)
    pressure = 1 / c.gamma + .003 * np.cos(.5 * x + .5 * y - .4 * z)
    return conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), c.gamma,
                        get_backend('torch', 'cpu')).contiguous()


@pytest.mark.parametrize('model', ('smagorinsky', 'wale', 'vreman'))
def test_prepared_effective_viscosity(model):
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields
    from pycartcaas.core3d.energy_viscosity import prepare_energy_fields
    from pycartcaas.core3d.state import primitive
    base = config('none')
    les = config(model)
    q = state(base)
    plain = prepare_streamed_energy_fields(q, base)
    with_les = prepare_streamed_energy_fields(q, les)
    rho = primitive(q, base.gamma)[0]
    expected = rho * sgs.kinematic_eddy_viscosity(plain[3], les, rho)
    assert torch.allclose(with_les[2] - plain[2], expected, rtol=1e-12, atol=1e-18)
    assert float(expected.max()) > 0
    den = (base.gamma - 1) * base.prandtl
    assert torch.equal(with_les[5], with_les[2] / den)
    for k in (0, 1, 3, 4):              # fields, pressure, gradient, divergence unchanged
        assert torch.equal(with_les[k], plain[k])
    materialized = prepare_energy_fields(q, les)
    assert torch.equal(materialized[3], with_les[2])


def test_eddy_viscosity_is_masked_in_absorbing_layers():
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields
    from pycartcaas.core3d.pml import PMLCoefficients
    from pycartcaas.backend import get_backend
    c = config('smagorinsky', periodic_axes=(), boundary_condition='nonlinear_pml', pml_cells=4,
               freestream_velocity=(0., 0., .1), nx=20, ny=18, nz=16, length_x=2.5, length_y=2.25, length_z=2.)
    mask = PMLCoefficients.build(c, get_backend('torch', 'cpu')).viscosity_mask
    q = state(c)
    mu = prepare_streamed_energy_fields(q, c, mask)[2]
    mask = mask.expand_as(mu)
    assert bool((mu[~mask] == 0).all())
    plain = prepare_streamed_energy_fields(q, replace(c, les_model='none'), mask)[2]
    assert bool((mu[mask] >= plain[mask]).all()) and bool((mu[mask] > plain[mask]).any())


def test_default_path_is_unchanged_and_dt_shrinks():
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields
    from pycartcaas.core3d.solver import _torch_cfl_rate
    base = config('none')
    q = state(base)
    a = prepare_streamed_energy_fields(q, base)
    b = prepare_streamed_energy_fields(q, CaseConfig3D(**{**base.__dict__}))
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    rate = float(_torch_cfl_rate(q, base, 0.0))
    les = config('smagorinsky')
    d = sgs.maximum_effective_diffusivity(q, les)
    rate_les = float(_torch_cfl_rate(q, les, 0.0, d))
    assert rate_les > rate
    # a stale smaller eddy-viscosity value never lowers the limit below the molecular one
    assert float(_torch_cfl_rate(q, les, 0.0, d * 0)) == rate


def test_les_time_step_term_is_refreshed_every_interval():
    from pycartcaas.core3d.solver import Solver3D, _torch_cfl_rate
    from pycartcaas.core3d.state import conservative
    from pycartcaas.backend import get_backend
    for interval in (1, 3):
        c = config('wale', les_dt_interval=interval)
        solver = Solver3D.initialize(c)
        q = state(c)
        solver.state.q.copy_(q)
        dt0 = solver.estimate_dt()
        expected = c.cfl / float(_torch_cfl_rate(q, c, solver._sponge_max, sgs.maximum_effective_diffusivity(q, c)))
        assert dt0 == expected
        assert solver._les_dt_cache[0] == solver.state.iteration
        solver.state.q[1] *= 3.0            # a stronger shear: larger eddy viscosity
        solver.state.iteration += 1
        solver.estimate_dt()
        assert solver._les_dt_cache[0] == (solver.state.iteration if interval == 1 else 0)
        solver.state.iteration += 2
        solver.estimate_dt()
        assert solver._les_dt_cache[0] == solver.state.iteration
    with pytest.raises(ValueError):
        config('wale', les_dt_interval=0)


def test_config_validation():
    with pytest.raises(ValueError):
        config('dynamic')
    with pytest.raises(ValueError):
        CaseConfig3D(ns_flag=1, viscous_scheme='composed', les_model='wale')
    with pytest.raises(ValueError):
        CaseConfig3D(ns_flag=0, viscous_scheme='energy_stable', les_model='wale')
    with pytest.raises(ValueError):
        config('wale', les_constant=0.0)
    assert config('vreman').les_constant is None
    assert sgs.model_constant(config('vreman')) == pytest.approx(2.5 * 0.17 ** 2)
