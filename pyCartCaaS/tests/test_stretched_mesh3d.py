"""Thesis 3.2.2 smooth stretched mesh in core3d (core3d/mesh.py and the metric-aware operators).

CPU tests use NumPy/Torch-CPU; the fused-kernel tests need CUDA or TRITON_INTERPRET=1.
"""
from dataclasses import asdict
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.backend import get_backend  # noqa: E402
from pycartcaas.core2d.mesh import build_analytic_stretched_axis  # noqa: E402
from pycartcaas.core3d.config import CaseConfig3D  # noqa: E402
from pycartcaas.core3d.mesh import (build_mesh, fractional_index, ib_reference_axes,  # noqa: E402
                                    mesh_axes, normalize_mesh_spec)
from pycartcaas.core3d.numerics import spatial_derivative  # noqa: E402
from pycartcaas.core3d.pml import PMLCoefficients  # noqa: E402
from pycartcaas.core3d.solver import Solver3D  # noqa: E402

SPEC = {"kind": "thesis_quartic", "h": 0.125, "q0": 1.08,
        "x": {"block": [-0.5, 0.5], "physical": [-1.0, 1.0]},
        "y": {"block": [-0.5, 0.5], "physical": [-0.9, 0.9]},
        "z": {"block": [-0.5, 0.75], "physical": [-1.0, 1.25]}}
PML = 5


def stretched(**values):
    base = dict(ns_flag=1, viscous_scheme="energy_stable", reynolds=500., mach=0.,
                freestream_velocity=(0., 0., .04), reference_velocity=.24, reference_length=.45,
                cfl=.5, filter_sigma=.01)
    base.update(values)
    return CaseConfig3D.with_mesh(SPEC, PML, **base)


def test_axes_reproduce_the_2d_thesis_generator_with_a_c2_block_junction():
    for a, name in zip(build_mesh(SPEC, PML), "xyz"):
        lo, hi = a.info["block_faces"]
        faces, _, info = build_analytic_stretched_axis(lo, hi, *SPEC[name]["physical"], SPEC["h"], SPEC["q0"], PML,
                                                       k2_mode="revised", pml_spacing="polynomial", snap=False)
        assert np.array_equal(faces, a.faces)
        b0, b1 = a.block
        assert np.array_equal(a.uniform_axis()[b0:b1], a.centers[b0:b1])
        assert np.all(a.metric[b0:b1] == 1) and np.all(a.metric >= 1)
        # x'(0) = 1 and x''(0) = 0 at the block faces: the first stretched centre differs only by 4 a1 (h/2)^3.
        a1 = a.info["a1"]
        assert a.metric[b1] - 1 == pytest.approx(4 * a1[1] * (SPEC["h"] / 2) ** 3, rel=1e-12)
        assert a.metric[b0 - 1] - 1 == pytest.approx(4 * a1[0] * (SPEC["h"] / 2) ** 3, rel=1e-12)
        # The PML continues the same quartic: no jump of x'' at the physical/PML interface.
        assert a.info["pml_d2x_jump"] == [0.0, 0.0]
        assert np.all(np.diff(a.centers) > 0) and np.all(a.faces[:-1] < a.centers) and np.all(a.centers < a.faces[1:])
        # Block faces sit on the h lattice anchored at 0, like the uniform grids.
        assert np.allclose(a.faces[b0:b1 + 1] / SPEC["h"], np.round(a.faces[b0:b1 + 1] / SPEC["h"]))


def test_configuration_takes_its_counts_extents_and_origin_from_the_mesh():
    c = stretched()
    axes = mesh_axes(c)
    assert (c.nx, c.ny, c.nz) == tuple(a.n for a in axes)
    assert c.spacing == (SPEC["h"],) * 3
    assert c.mesh == normalize_mesh_spec(SPEC)
    assert CaseConfig3D.from_dict(asdict(c)) == c
    hash(c)
    with pytest.raises(ValueError, match="cells"):
        CaseConfig3D(**{**asdict(c), "nx": c.nx + 1})
    with pytest.raises(ValueError, match="periodic"):
        CaseConfig3D(**{**asdict(c), "periodic_axes": ("y",)})
    with pytest.raises(ValueError, match="energy_stable"):
        CaseConfig3D(**{**asdict(c), "viscous_scheme": "composed"})
    assert CaseConfig3D().mesh is None and CaseConfig3D().spacing == (8 / 48, 6 / 40, 6 / 40)


@pytest.mark.parametrize("backend", ("numpy", "torch"))
def test_free_stream_with_mean_flow_and_PML_is_preserved(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    solver = Solver3D.initialize(stretched(backend=backend))
    q0 = np.asarray(solver.state.backend.to_numpy(solver.state.q)).copy()
    for _ in range(3):
        solver.step()
    q = np.asarray(solver.state.backend.to_numpy(solver.state.q))
    assert np.abs(q - q0).max() < 1e-14


def test_physical_derivative_uses_the_analytic_metric():
    c = stretched()
    s = Solver3D.initialize(c).state
    Z, Y, X = np.meshgrid(s.z, s.y, s.x, indexing="ij")
    k = 2 * math.pi / 4.0
    from pycartcaas.core3d.numerics import derivative
    for j, coordinate in enumerate((X, Y, Z)):
        a = mesh_axes(c)[j]
        field = np.sin(k * coordinate)
        d = spatial_derivative(field, c, j)
        index = [slice(None)] * 3
        index[2 - j] = slice(a.physical[0], a.physical[1])
        error = np.abs(d - k * np.cos(k * coordinate))[tuple(index)].max() / k
        assert error < 1e-2, error      # ~13 cells per wavelength in the coarsest test cells
        # The same stencil with the uniform h instead of h*dx/dxi is an order of magnitude worse here.
        naive = derivative(field, c.spacing[j], -1 - j, False)
        assert np.abs(naive - k * np.cos(k * coordinate))[tuple(index)].max() / k > 8 * error


def test_uniform_periodic_axes_are_allowed_for_validation_cases():
    spec = {**SPEC, "y": {"periodic_cells": 8}}
    c = CaseConfig3D.with_mesh(spec, PML, ns_flag=1, viscous_scheme="energy_stable", reynolds=500., mach=0.,
                               freestream_velocity=(0., 0., .04), reference_velocity=.24, reference_length=.45)
    assert c.periodic_axes == ("y",) and c.ny == 8
    y = mesh_axes(c)[1]
    assert np.all(y.metric == 1) and np.allclose(y.centers, (np.arange(8) - 3.5) * SPEC["h"])
    with pytest.raises(ValueError, match="periodic"):
        CaseConfig3D(**{**asdict(c), "periodic_axes": ()})
    solver = Solver3D.initialize(c)
    q0 = np.asarray(solver.state.q).copy()
    solver.step()
    assert np.abs(np.asarray(solver.state.q) - q0).max() < 1e-14


def test_PML_profile_follows_the_face_coordinates():
    c = stretched()
    coefficients = PMLCoefficients.build(c, get_backend("numpy", "cpu"))
    for j, a in enumerate(mesh_axes(c)):
        sigma = np.asarray(coefficients.sigma[j]).reshape(-1)
        b = PML
        assert sigma[0] == sigma[-1] == c.pml_sigma_max
        assert np.all(sigma[b:a.n - b] == 0) and np.all(sigma[:b] > 0) and np.all(sigma[a.n - b:] > 0)
        assert np.all(np.diff(sigma[:b]) < 0) and np.all(np.diff(sigma[a.n - b:]) > 0)
        depth = (a.faces[b] - a.faces[1]) / (a.faces[b] - a.faces[0])
        assert sigma[1] == pytest.approx(c.pml_sigma_max * depth ** c.pml_exponent, rel=1e-14)
    # Ghost planes of a slab take the end value.
    padded = PMLCoefficients.build(c, get_backend("numpy", "cpu"), z_start=-3, z_stop=c.nz + 3)
    z = np.asarray(padded.sigma[2]).reshape(-1)
    assert z[0] == z[3] == c.pml_sigma_max and z[-1] == c.pml_sigma_max


def test_volume_integrals_and_probes_use_the_stretched_axes():
    c = stretched()
    solver = Solver3D.initialize(c)
    axes = mesh_axes(c)
    weights = math.prod(float(np.sum(c.spacing[0] * a.metric)) for a in axes)
    q = np.asarray(solver.state.q)
    assert np.allclose(solver._integrals(), q[:, 0, 0, 0] * weights, rtol=1e-13)
    s = solver.state
    points = np.array([[s.x[3], s.y[7], s.z[2]], [0.5 * (s.x[1] + s.x[2]), s.y[10], s.z[-3]]])
    pressure = np.asarray(s.p)
    values = solver.sample_pressure(points, perturbation=False)
    assert values[0] == pytest.approx(pressure[2, 7, 3], rel=1e-14)
    assert np.allclose(fractional_index(s.x, points[:, 0]), [3.0, 1.5])


def test_immersed_boundary_gets_uniform_axes_and_must_stay_in_the_block():
    c = stretched()
    s = Solver3D.initialize(c).state
    # A ring of radius 0.1 rotating about z: envelope + 3-cell support margin stays in the block.
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.column_stack((.1 * np.cos(t), .1 * np.sin(t), np.zeros_like(t)))
    axes = ib_reference_axes(c, (s.x, s.y, s.z), ring, omega=(0, 0, .24), distribution_flag=3)
    for j, a in enumerate(mesh_axes(c)):
        steps = np.diff(axes[j])
        assert np.allclose(steps, SPEC["h"], rtol=0, atol=1e-15)
        assert np.array_equal(axes[j][a.block[0]:a.block[1]], (s.x, s.y, s.z)[j][a.block[0]:a.block[1]])
    with pytest.raises(ValueError, match="block"):
        ib_reference_axes(c, (s.x, s.y, s.z), ring * 1.6, omega=(0, 0, .24), distribution_flag=3)
    with pytest.raises(ValueError, match="translation"):
        ib_reference_axes(c, (s.x, s.y, s.z), ring, translation_velocity=(.1, 0, 0))


@pytest.mark.parametrize("j", (0, 1, 2))
def test_stretched_hyper_dissipation_is_nonpositive_in_the_metric_norm(j):
    from pycartcaas.core3d.energy_viscosity import finish_energy_hyper, prepare_energy_hyper
    c = stretched()
    rng = np.random.default_rng(4 + j)
    fields = rng.normal(size=(5,) + c.shape)
    mu = np.zeros(c.shape)
    mu[8:-8, 8:-8, 8:-8] = rng.uniform(0.1, 1.0, size=tuple(n - 16 for n in c.shape))
    response = finish_energy_hyper(prepare_energy_hyper(fields, c, j), mu, c, j)
    local = c.spacing[j] * mesh_axes(c)[j].metric
    shape = [1, 1, 1]
    shape[2 - j] = len(local)
    weight = local.reshape(shape)
    for field, result in ((0, 1), (1, 2), (2, 3)):
        quadratic = float(np.sum(fields[field] * response[result] * weight))
        assert quadratic < 0


torch = pytest.importorskip("torch")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
needs_kernel = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(),
                                  reason="needs TRITON_INTERPRET=1 or a CUDA device")
DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"


def torch_state(c, seed=3):
    from pycartcaas.core3d import conservative
    rng = np.random.default_rng(seed)
    nz, ny, nx = c.shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    rho = 1 + .01 * np.sin(.7 * x + .3 * y + .5 * z) + .002 * rng.normal(size=x.shape)
    velocity = (np.stack([.02 * np.cos(.4 * x - .6 * z), .015 * np.sin(.5 * y + .2 * x),
                          .04 + .02 * np.cos(.3 * z + .4 * y)]) + .003 * rng.normal(size=(3,) + x.shape))
    pressure = 1 / c.gamma + .003 * np.cos(.5 * x + .5 * y - .4 * z) + .0005 * rng.normal(size=x.shape)
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), c.gamma,
                     get_backend("torch", "cpu"))
    return q.to(DEVICE).contiguous()


def close(actual, expected, rtol=1e-11):
    scale = float(expected.abs().max())
    torch.testing.assert_close(actual, expected, atol=rtol * max(scale, 1e-300), rtol=rtol)


def test_torch_operators_match_numpy_on_the_stretched_mesh():
    from pycartcaas.core3d.energy_streaming import streamed_energy_rhs
    from pycartcaas.core3d.energy_viscosity import energy_rhs
    c_np, c_t = stretched(), stretched(backend="torch", device="cpu")
    q = torch_state(c_t).cpu()
    expected = energy_rhs(q.numpy(), c_np)
    close(energy_rhs(q, c_t), torch.tensor(expected), rtol=1e-12)
    close(streamed_energy_rhs(q, CaseConfig3D(**{**asdict(c_t), "streamed_energy_rhs": True})),
          torch.tensor(expected), rtol=1e-12)


def slab(c, rank, world=2, halo=6):
    from pycartcaas.core3d.distributed import _SlabConfig
    width, remainder = divmod(c.nz, world)
    z_start = rank * width + min(rank, remainder)
    local = width + (rank < remainder)
    values = asdict(c)
    values.update(nz=local + 2 * halo, length_z=(local + 2 * halo) * c.spacing[2],
                  periodic_axes=tuple(dict.fromkeys((*c.periodic_axes, "z"))))
    local_config = _SlabConfig(**values, global_z_first=z_start - halo, global_nz=c.nz,
                               global_z_periodic=False, global_spacing=c.spacing)
    coefficients = PMLCoefficients.build(c, get_backend("torch", DEVICE), z_start=z_start - halo,
                                         z_stop=z_start + local + halo)
    return local_config, coefficients, slice(halo, halo + local), z_start, local


def test_stretched_slab_reproduces_the_global_operator():
    """Padded z slabs (halo 6) take their metric from global_z_first; owned planes match the global RHS."""
    from pycartcaas.core3d.energy_streaming import streamed_energy_rhs
    c = stretched(backend="torch", device=DEVICE, streamed_energy_rhs=True)
    q = torch_state(c)
    coefficients = PMLCoefficients.build(c, get_backend("torch", DEVICE))
    rng = np.random.default_rng(9)
    aux = torch.stack([torch.tensor(rng.normal(size=(5,) + c.shape) * 1e-4, device=DEVICE)
                       * (coefficients.sigma[j] > 0) for j in range(3)]).contiguous()
    expected, expected_aux = streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux)
    for rank in (0, 1):
        local_config, local_coefficients, owned, z_start, local = slab(c, rank)
        index = (np.arange(local_config.nz) + z_start - 6) % c.nz
        padded = q[:, index].contiguous()
        padded_aux = aux[:, :, z_start:z_start + local].contiguous()
        result, result_aux = streamed_energy_rhs(padded, local_config, coefficients=local_coefficients,
                                                 aux=padded_aux, owned_slice=owned)
        close(result, expected[:, z_start:z_start + local])
        close(result_aux, expected_aux[:, :, z_start:z_start + local])


@needs_kernel
@pytest.mark.parametrize("j", (0, 1, 2))
def test_fused_kernel_carries_the_metric(j):
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields, streamed_energy_flux
    from pycartcaas.core3d.energy_triton import fused_energy_direction
    from pycartcaas.core3d.energy_viscosity import energy_direction, prepare_energy_hyper
    from pycartcaas.core3d.pml import _couple_energy_direction
    c = stretched(backend="torch", device=DEVICE)
    q = torch_state(c, seed=5)
    coefficients = PMLCoefficients.build(c, get_backend("torch", DEVICE))
    common = prepare_streamed_energy_fields(q, c, coefficients.viscosity_mask)
    euler, viscous = streamed_energy_flux(q, *common, c, j)
    directional = energy_direction(euler, viscous, prepare_energy_hyper(common[0], c, j), common[2], c, j)
    out = torch.zeros_like(q)
    fused_energy_direction(q, common, c, j, out=out)
    close(out, directional)
    rng = np.random.default_rng(13)
    aux = torch.tensor(rng.normal(size=(5,) + c.shape) * 1e-4, device=DEVICE) * (coefficients.sigma[j] > 0)
    contribution, value = _couple_energy_direction(directional, q, aux, c, coefficients, j, None, euler)
    n = c.shape[2 - j]
    out = torch.zeros_like(q)
    memory = torch.full_like(q, float("nan"))
    fused_energy_direction(q, common, c, j, out=out,
                           pml=dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j],
                                    reference=coefficients.reference, aux=[(0, n, aux)], memory=[(0, n, memory)]))
    close(out, contribution)
    close(memory, value)


@needs_kernel
@pytest.mark.parametrize("rank", (0, 1))
def test_fused_kernel_on_a_stretched_slab(rank):
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields, streamed_energy_flux
    from pycartcaas.core3d.energy_triton import fused_energy_direction
    from pycartcaas.core3d.energy_viscosity import energy_direction, prepare_energy_hyper
    c = stretched(backend="torch", device=DEVICE)
    local_config, coefficients, owned, _, _ = slab(c, rank)
    q = torch_state(local_config, seed=21)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    for j in range(3):
        euler, viscous = streamed_energy_flux(q, *common, local_config, j)
        directional = energy_direction(euler, viscous, prepare_energy_hyper(common[0], local_config, j),
                                       common[2], local_config, j)
        out = torch.zeros_like(q[:, owned]).contiguous()
        fused_energy_direction(q, common, local_config, j, owned_slice=owned, out=out)
        close(out, directional[:, owned])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile parity is checked on CUDA")
def test_compiled_streamed_rhs_matches_eager_on_the_stretched_mesh():
    from pycartcaas.core3d.energy_streaming import make_compiled_streamed_energy_rhs, streamed_energy_rhs
    c = stretched(backend="torch", device="cuda", streamed_energy_rhs=True, compile_rhs=True)
    q = torch_state(c, seed=8).cuda()
    coefficients = PMLCoefficients.build(c, get_backend("torch", "cuda"))
    rng = np.random.default_rng(17)
    aux = torch.stack([torch.tensor(rng.normal(size=(5,) + c.shape) * 1e-4, device="cuda")
                       * (coefficients.sigma[j] > 0) for j in range(3)]).contiguous()
    expected, expected_aux = streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux)
    compiled = make_compiled_streamed_energy_rhs(c, coefficients=coefficients)
    result, result_aux = compiled(q, aux)
    close(result, expected)
    close(result_aux, expected_aux)
