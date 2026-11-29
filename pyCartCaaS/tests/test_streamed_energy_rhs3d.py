"""CPU-only numerical oracles for a new materialization schedule, not a scheme."""
from dataclasses import replace

import numpy as np
import pytest

from pycartcaas.backend import get_backend
from pycartcaas.core3d import CaseConfig3D, conservative
from pycartcaas.core3d.energy_viscosity import energy_rhs, prepare_energy_fields
from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields, streamed_energy_flux
from pycartcaas.core3d.pml import PMLCoefficients, energy_pml_rhs, make_compiled_energy_pml_rhs


def case(axis=2, law='sutherland', periodic=False, backend='numpy'):
    velocity = [0., 0., 0.]
    velocity[axis] = .04
    return CaseConfig3D(nx=16, ny=18, nz=20, ns_flag=1, reynolds=5000.,
        reference_velocity=.24, reference_length=.45, viscous_scheme='energy_stable',
        viscosity_law=law, boundary_condition='nonlinear_pml', pml_cells=6,
        periodic_axes=('x', 'y', 'z') if periodic else (),
        freestream_velocity=tuple(velocity), backend=backend, device='cpu')


def state(c):
    rng = np.random.default_rng(79)
    q = conservative(1 + rng.normal(size=c.shape) * .002,
        rng.normal(size=(3,) + c.shape) * .01,
        1 / c.gamma + rng.normal(size=c.shape) * .001, c.gamma)
    return q, rng


@pytest.mark.parametrize('axis', (0, 1, 2))
@pytest.mark.parametrize('law', ('constant', 'sutherland'))
def test_shared_preparation_and_each_direction_keep_original_flux_bits(axis, law):
    c = case(axis, law); q, _ = state(c)
    coefficients = PMLCoefficients.build(c, get_backend('numpy'))
    inv, visc, fields, mu = prepare_energy_fields(q, c, coefficients.viscosity_mask)
    common = prepare_streamed_energy_fields(q, c, coefficients.viscosity_mask)
    np.testing.assert_array_equal(common[0], fields)
    np.testing.assert_array_equal(common[2], mu)
    for j in range(3):
        a, b = streamed_energy_flux(q, *common, c, j)
        np.testing.assert_array_equal(a, inv[j])
        np.testing.assert_array_equal(b, visc[j])


@pytest.mark.parametrize('axis', (0, 1, 2))
@pytest.mark.parametrize('law', ('constant', 'sutherland'))
@pytest.mark.parametrize('periodic', (False, True))
def test_numpy_physical_and_nonlinear_PML_RHS_bitwise_equivalence(axis, law, periodic):
    c = case(axis, law, periodic); q, rng = state(c)
    candidate = replace(c, streamed_energy_rhs=True)
    coefficients = PMLCoefficients.build(c, get_backend('numpy'))
    q0 = q.copy()
    np.testing.assert_array_equal(energy_rhs(q, candidate), energy_rhs(q, c))
    for owned in (None, slice(3, c.nz - 3)):
        shape = q.shape if owned is None else q[:, owned].shape
        aux = rng.normal(size=(3,) + shape) * 1e-5
        aux0 = aux.copy()
        expected = energy_pml_rhs(q, aux, c, coefficients, owned_slice=owned)
        actual = energy_pml_rhs(q, aux, candidate, coefficients, owned_slice=owned)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(aux, aux0)
    np.testing.assert_array_equal(q, q0)


def test_eager_Torch_FP64_outputs_fresh_and_all_inputs_and_old_results_unchanged():
    torch = pytest.importorskip('torch')
    c = case(0, backend='torch'); candidate = replace(c, streamed_energy_rhs=True)
    array, rng = state(c); q = torch.tensor(array, dtype=torch.float64)
    aux = torch.tensor(rng.normal(size=(3,) + q.shape) * 1e-5, dtype=torch.float64)
    coefficients = PMLCoefficients.build(c, get_backend('torch', 'cpu'))
    q0, a0 = q.clone(), aux.clone()
    expected = energy_pml_rhs(q, aux, c, coefficients)
    actual = energy_pml_rhs(q, aux, candidate, coefficients)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0., atol=0.)
    held = tuple(v.clone() for v in actual)
    again = energy_pml_rhs(q * 1.0001, aux * .9, candidate, coefficients)
    for old, snapshot, new in zip(actual, held, again):
        torch.testing.assert_close(old, snapshot, rtol=0., atol=0.)
        assert new.data_ptr() != old.data_ptr()
        assert new.is_contiguous()
    torch.testing.assert_close(q, q0, rtol=0., atol=0.)
    torch.testing.assert_close(aux, a0, rtol=0., atol=0.)


def test_real_Torch_CPU_compilation_matches_PML_oracle_with_owned_outputs():
    torch = pytest.importorskip('torch')
    c = replace(case(2, backend='torch'), nx=16, ny=16, nz=16)
    candidate = replace(c, streamed_energy_rhs=True, compile_rhs=True)
    array, rng = state(c); q = torch.tensor(array, dtype=torch.float64)
    owned = slice(3, c.nz - 3)
    aux = torch.tensor(rng.normal(size=(3, 5, c.nz - 6, c.ny, c.nx)) * 1e-5, dtype=torch.float64)
    coefficients = PMLCoefficients.build(c, get_backend('torch', 'cpu'))
    expected = energy_pml_rhs(q, aux, c, coefficients, owned_slice=owned)
    evaluate = make_compiled_energy_pml_rhs(candidate, coefficients, owned_slice=owned)
    q0, a0 = q.clone(), aux.clone()
    actual = evaluate(q, aux)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=3e-13, rtol=3e-12)
    held = tuple(v.clone() for v in actual)
    later = evaluate(q, aux)
    for a, old, new in zip(actual, held, later):
        torch.testing.assert_close(a, old, atol=0., rtol=0.)
        assert a.data_ptr() != new.data_ptr()
    torch.testing.assert_close(q, q0, atol=0., rtol=0.)
    torch.testing.assert_close(aux, a0, atol=0., rtol=0.)


@pytest.mark.parametrize('field,value', [('overlap_halo',1),('streamed_energy_rhs',1)])
def test_execution_switches_require_actual_booleans(field, value):
    with pytest.raises(ValueError, match='booleans'):
        replace(case(), **{field:value})


def test_streaming_requires_the_existing_energy_stable_NS_scheme():
    with pytest.raises(ValueError, match='energy_stable'):
        CaseConfig3D(streamed_energy_rhs=True)
    with pytest.raises(ValueError, match='torch'):
        CaseConfig3D(overlap_halo=True)
