"""Fused Triton energy-stable direction kernel against the Torch reference operators.

Run on CPU with the Triton interpreter:  TRITON_INTERPRET=1 python -m pytest -q
tests/test_fused_energy_triton3d.py  (otherwise a CUDA device is required).
"""
from dataclasses import asdict
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('triton')

INTERPRET = os.environ.get('TRITON_INTERPRET') == '1'
pytestmark = pytest.mark.skipif(not INTERPRET and not torch.cuda.is_available(),
                                reason='needs TRITON_INTERPRET=1 (CPU interpreter) or a CUDA device')
DEVICE = 'cpu' if INTERPRET or not torch.cuda.is_available() else 'cuda'

from pycartcaas.backend import get_backend  # noqa: E402
from pycartcaas.core3d import CaseConfig3D, conservative  # noqa: E402
from pycartcaas.core3d.energy_streaming import (prepare_streamed_energy_fields,  # noqa: E402
                                                 streamed_energy_flux, streamed_energy_rhs)
from pycartcaas.core3d.energy_triton import fused_energy_direction, layer_boxes  # noqa: E402
from pycartcaas.core3d.energy_viscosity import energy_direction, prepare_energy_hyper  # noqa: E402
from pycartcaas.core3d.pml import PMLCoefficients, _couple_energy_direction  # noqa: E402

BACKEND = get_backend('torch', DEVICE)
ERRORS = {}


def config(nx=10, ny=9, nz=10, flow_axis=2, law='sutherland', periodic=(), pml_cells=4):
    velocity = [0., 0., 0.]
    velocity[flow_axis] = .04
    return CaseConfig3D(nx=nx, ny=ny, nz=nz, length_x=nx * .125, length_y=ny * .1, length_z=nz * .15,
                        ns_flag=1, reynolds=5000., reference_velocity=.24, reference_length=.45,
                        viscous_scheme='energy_stable', viscosity_law=law,
                        boundary_condition='nonlinear_pml', pml_cells=pml_cells,
                        periodic_axes=tuple(periodic), freestream_velocity=tuple(velocity),
                        backend='torch', device=DEVICE)


def state(c, shape=None, seed=3):
    rng = np.random.default_rng(seed)
    nz, ny, nx = c.shape if shape is None else shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    rho = 1 + .01 * np.sin(.7 * x + .3 * y + .5 * z) + .002 * rng.normal(size=x.shape)
    velocity = (np.stack([.02 * np.cos(.4 * x - .6 * z), .015 * np.sin(.5 * y + .2 * x),
                          .04 + .02 * np.cos(.3 * z + .4 * y)]) + .003 * rng.normal(size=(3,) + x.shape))
    pressure = 1 / c.gamma + .003 * np.cos(.5 * x + .5 * y - .4 * z) + .0005 * rng.normal(size=x.shape)
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), c.gamma,
                     get_backend('torch', 'cpu'))
    return q.to(DEVICE).contiguous()


def reference(q, common, c, j):
    euler, viscous = streamed_energy_flux(q, *common, c, j)
    high = prepare_energy_hyper(common[0], c, j)
    return energy_direction(euler, viscous, high, common[2], c, j), euler


def owned(value, owned_slice):
    return value if owned_slice is None else value[..., owned_slice, :, :]


def along(value, j, lo, hi):
    """Slice of an owned (5, Zo, Y, X) array along direction j."""
    index = [slice(None)] * 4
    index[3 - j] = slice(lo, hi)
    return value[tuple(index)]


def boxes_from_sigma(sigma, j, owned_slice):
    """Owned-coordinate ranges of the directional layer (sigma > 0)."""
    profile = sigma.reshape(-1)
    if j == 2 and owned_slice is not None:
        profile = profile[owned_slice]
    flags = (profile > 0).cpu().numpy().tolist()
    ranges, start = [], None
    for index, flag in enumerate(flags + [False]):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            ranges.append((start, index))
            start = None
    return ranges


def check(name, actual, expected, *, rtol=1e-11):
    """Max-norm relative agreement (FMA/round-off level); prints the measured errors."""
    difference = (actual - expected).abs()
    scale = float(expected.abs().max())
    absolute = float(difference.max())
    ERRORS[name] = (absolute, absolute / scale if scale else 0.)
    print(f'ERR {name}: max_abs={absolute:.3e} max_rel={ERRORS[name][1]:.3e} scale={scale:.3e}')
    log = os.environ.get('FUSED_ENERGY_ERRORS')
    if log:
        import json
        with open(log, 'a') as stream:
            stream.write(json.dumps({'check': name, 'max_abs': absolute, 'max_rel': ERRORS[name][1],
                                     'scale': scale, 'device': DEVICE, 'interpreter': INTERPRET}) + '\n')
    torch.testing.assert_close(actual, expected, atol=rtol * max(scale, 1e-300), rtol=rtol)


def slab(c, rank, world=2, halo=6):
    from pycartcaas.core3d.distributed import _SlabConfig
    width, remainder = divmod(c.nz, world)
    z_start = rank * width + min(rank, remainder)
    local = width + (rank < remainder)
    values = asdict(c)
    values.update(nz=local + 2 * halo, length_z=(local + 2 * halo) * c.spacing[2],
                  periodic_axes=tuple(dict.fromkeys((*c.periodic_axes, 'z'))))
    local_config = _SlabConfig(**values, global_z_first=z_start - halo, global_nz=c.nz,
                               global_z_periodic='z' in c.periodic_axes, global_spacing=c.spacing)
    coefficients = PMLCoefficients.build(c, BACKEND, z_start=z_start - halo, z_stop=z_start + local + halo)
    return local_config, coefficients, slice(halo, halo + local)


@pytest.mark.parametrize('j', (0, 1, 2))
@pytest.mark.parametrize('periodic,law', [((), 'sutherland'), (('x', 'y', 'z'), 'constant'), (('y',), 'sutherland')])
def test_direction_without_PML_matches_reference_and_accumulates(j, periodic, law):
    c = config(law=law, periodic=periodic)
    q = state(c)
    mask = PMLCoefficients.build(c, BACKEND).viscosity_mask
    common = prepare_streamed_energy_fields(q, c, mask)
    expected, _ = reference(q, common, c, j)
    start = torch.randn((5,) + c.shape, dtype=torch.float64, device=DEVICE) * 1e-3
    out = start.clone()
    q0 = q.clone()
    fused_energy_direction(q, common, c, j, out=out)
    check(f'plain-{j}-{"".join(periodic) or "none"}-{law}', out, start + expected)
    assert torch.equal(q, q0)


@pytest.mark.parametrize('rank', (0, 1))
@pytest.mark.parametrize('j', (0, 1, 2))
def test_slab_owned_planes_and_global_z_masks(rank, j):
    c = config(nz=20)
    local_config, coefficients, owned_slice = slab(c, rank)
    q = state(local_config)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    directional, euler = reference(q, common, local_config, j)
    out = torch.zeros_like(owned(q, owned_slice)).contiguous()
    fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out)
    check(f'slab-r{rank}-{j}', out, owned(directional, owned_slice))
    # Dense PML coupling on the same slab (sigma_z indexed by padded z).
    rng = np.random.default_rng(11 + j)
    support = (coefficients.sigma[j] > 0)
    support = owned(support, owned_slice) if j == 2 else support
    aux = torch.tensor(rng.normal(size=out.shape) * 1e-4, device=DEVICE) * support
    contribution, value = _couple_energy_direction(directional, q, aux, local_config, coefficients, j,
                                                   owned_slice, euler)
    out = torch.zeros_like(out)
    memory = torch.full_like(out, float('nan'))
    n = out.shape[3 - j]
    fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out,
                           pml=dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j],
                                    reference=coefficients.reference, aux=[(0, n, aux)],
                                    memory=[(0, n, memory)]))
    check(f'slab-pml-r{rank}-{j}', out, contribution)
    check(f'slab-pml-value-r{rank}-{j}', memory, value)


@pytest.mark.parametrize('j', (0, 1, 2))
@pytest.mark.parametrize('flow_axis', (0, 2))
def test_PML_dense_and_two_compact_boxes_match_coupling(j, flow_axis):
    c = config(flow_axis=flow_axis)
    q = state(c, seed=7)
    coefficients = PMLCoefficients.build(c, BACKEND)
    common = prepare_streamed_energy_fields(q, c, coefficients.viscosity_mask)
    directional, euler = reference(q, common, c, j)
    rng = np.random.default_rng(5)
    aux = torch.tensor(rng.normal(size=(5,) + c.shape) * 1e-4, device=DEVICE) * (coefficients.sigma[j] > 0)
    contribution, value = _couple_energy_direction(directional, q, aux, c, coefficients, j, None, euler)
    base = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference)
    n = c.shape[2 - j]
    out = torch.zeros_like(q)
    memory = torch.full_like(q, float('nan'))
    fused_energy_direction(q, common, c, j, out=out, pml=dict(base, aux=[(0, n, aux)], memory=[(0, n, memory)]))
    check(f'pml-dense-{j}-flow{flow_axis}', out, contribution)
    check(f'pml-dense-value-{j}-flow{flow_axis}', memory, value)
    layer = layer_boxes(n, c.pml_cells)
    assert layer == boxes_from_sigma(coefficients.sigma[j], j, None) and len(layer) == 2
    boxes = [(lo, hi, along(aux, j, lo, hi).contiguous()) for lo, hi in layer]
    memories = [(lo, hi, torch.full_like(along(aux, j, lo, hi).contiguous(), float('nan'))) for lo, hi in layer]
    out = torch.zeros_like(q)
    fused_energy_direction(q, common, c, j, out=out, pml=dict(base, aux=boxes, memory=memories))
    check(f'pml-boxes-{j}-flow{flow_axis}', out, contribution)
    for (lo, hi, stored) in memories:
        check(f'pml-boxes-value-{j}-flow{flow_axis}-{lo}', stored, along(value, j, lo, hi))


@pytest.mark.parametrize('k', (1, 2, 3))
@pytest.mark.parametrize('j', (0, 2))
def test_fused_SSPRK3_auxiliary_stages_on_boxes(k, j):
    c = config(nz=20)
    local_config, coefficients, owned_slice = slab(c, 0)
    q = state(local_config, seed=19)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    directional, euler = reference(q, common, local_config, j)
    shape = owned(q, owned_slice).shape
    support = coefficients.sigma[j] > 0
    support = owned(support, owned_slice) if j == 2 else support
    rng = np.random.default_rng(23 + k)
    current = torch.tensor(rng.normal(size=shape) * 1e-4, device=DEVICE) * support
    rollback = torch.tensor(rng.normal(size=shape) * 1e-4, device=DEVICE) * support
    contribution, value = _couple_energy_direction(directional, q, current, local_config, coefficients, j,
                                                   owned_slice, euler)
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device=DEVICE)
    if k == 1:
        expected = current + dt * value
    elif k == 2:
        expected = .75 * rollback + .25 * (current + dt * value)
    else:
        expected = rollback / 3 + (2 / 3) * (current + dt * value)
    layer = boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
    assert layer
    cur = [(lo, hi, along(current, j, lo, hi).contiguous()) for lo, hi in layer]
    old = [(lo, hi, along(rollback, j, lo, hi).contiguous()) for lo, hi in layer]
    held = [box[2].clone() for box in cur]
    target = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur] if k == 1 else None
    out = torch.zeros(shape, dtype=torch.float64, device=DEVICE)
    fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out,
                           pml=dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j],
                                    reference=coefficients.reference, aux=cur,
                                    stage=(k, None if k == 1 else old, target, dt)))
    check(f'stage{k}-out-{j}', out, contribution)
    written = target if k == 1 else cur
    for (lo, hi, box) in written:
        check(f'stage{k}-aux-{j}-{lo}', box, along(expected, j, lo, hi))
    if k == 1:
        assert all(torch.equal(box[2], snapshot) for box, snapshot in zip(cur, held))
    for (lo, hi, box), source in zip(old, (along(rollback, j, lo, hi) for lo, hi in layer)):
        assert torch.equal(box, source)


@pytest.mark.parametrize('k', (None, 1, 2, 3))
def test_interior_slab_without_layer_cells_takes_empty_box_lists(k):
    """Rank 1 of a 4-rank z split owns no z-layer cell: zero z boxes, coupling = directional RHS.

    Regression: the 8-rank production slab (ranks 2-5 own z 192..576, layer
    width 160) passed empty box lists, which the wrapper used to reject.
    """
    c = config(nz=24)
    local_config, coefficients, owned_slice = slab(c, 1, world=4)
    assert boxes_from_sigma(coefficients.sigma[2], 2, owned_slice) == []
    q = state(local_config, seed=37)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    directional, euler = reference(q, common, local_config, 2)
    shape = owned(q, owned_slice).shape
    zero = torch.zeros(shape, dtype=torch.float64, device=DEVICE)
    contribution, value = _couple_energy_direction(directional, q, zero, local_config, coefficients, 2,
                                                   owned_slice, euler)
    assert not bool(value.abs().max())
    start = torch.randn(shape, dtype=torch.float64, device=DEVICE) * 1e-3
    dt = torch.tensor(7.1e-4, dtype=torch.float64, device=DEVICE)
    pml = dict(sigma=coefficients.sigma[2], beta=coefficients.beta[2], reference=coefficients.reference, aux=[])
    if k is None:
        pml['memory'] = []
    else:
        pml['stage'] = (k, None if k == 1 else [], [] if k == 1 else None, dt)
    out = start.clone()
    fused_energy_direction(q, common, local_config, 2, owned_slice=owned_slice, out=out, pml=pml)
    check(f'empty-z-boxes-stage{k}', out, start + contribution)
    plain = start.clone()
    fused_energy_direction(q, common, local_config, 2, owned_slice=owned_slice, out=plain)
    assert torch.equal(out, plain)


def test_empty_box_lists_are_rejected_where_they_would_drop_coupling():
    c = config(nz=24)
    local_config, coefficients, owned_slice = slab(c, 0, world=4)
    q = state(local_config, seed=41)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    out = torch.zeros(owned(q, owned_slice).shape, dtype=torch.float64, device=DEVICE)
    base = dict(sigma=coefficients.sigma[2], beta=coefficients.beta[2], reference=coefficients.reference, aux=[])
    with pytest.raises(ValueError, match='cover'):
        fused_energy_direction(q, common, local_config, 2, owned_slice=owned_slice, out=out, pml=base)
    local_config, coefficients, owned_slice = slab(c, 1, world=4)
    q = state(local_config, seed=43)
    common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
    out = torch.zeros(owned(q, owned_slice).shape, dtype=torch.float64, device=DEVICE)
    box = torch.zeros((5, 1) + tuple(out.shape[2:]), dtype=torch.float64, device=DEVICE)
    base = dict(sigma=coefficients.sigma[2], beta=coefficients.beta[2], reference=coefficients.reference, aux=[])
    with pytest.raises(ValueError, match='empty'):
        fused_energy_direction(q, common, local_config, 2, owned_slice=owned_slice, out=out,
                               pml=dict(base, memory=[(0, 1, box)]))
    dt = torch.tensor(1e-3, dtype=torch.float64, device=DEVICE)
    with pytest.raises(ValueError, match='stage index'):
        fused_energy_direction(q, common, local_config, 2, owned_slice=owned_slice, out=out,
                               pml=dict(base, stage=(4, [], None, dt)))


def test_three_directions_accumulate_to_streamed_PML_rhs():
    c = config(nx=11, ny=10, nz=9, flow_axis=1)
    q = state(c, seed=29)
    coefficients = PMLCoefficients.build(c, BACKEND)
    rng = np.random.default_rng(31)
    aux = torch.stack([torch.tensor(rng.normal(size=(5,) + c.shape) * 1e-4, device=DEVICE)
                       * (coefficients.sigma[j] > 0) for j in range(3)]).contiguous()
    expected_q, expected_aux = streamed_energy_rhs(q, c, coefficients=coefficients, aux=aux)
    common = prepare_streamed_energy_fields(q, c, coefficients.viscosity_mask)
    out = torch.zeros_like(q)
    memory = torch.full_like(aux, float('nan'))
    for j in range(3):
        n = c.shape[2 - j]
        fused_energy_direction(q, common, c, j, out=out,
                               pml=dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j],
                                        reference=coefficients.reference, aux=[(0, n, aux[j])],
                                        memory=[(0, n, memory[j])]))
    check('three-direction-rhs', out, expected_q)
    check('three-direction-aux-rhs', memory, expected_aux)


def test_wrapper_rejects_invalid_layouts_and_aliases():
    c = config()
    q = state(c)
    coefficients = PMLCoefficients.build(c, BACKEND)
    common = prepare_streamed_energy_fields(q, c, coefficients.viscosity_mask)
    out = torch.zeros_like(q)
    with pytest.raises(ValueError, match='alias'):
        fused_energy_direction(q, common, c, 0, out=q)
    with pytest.raises(ValueError, match='contiguous'):
        fused_energy_direction(q, common, c, 0, out=torch.zeros_like(q).transpose(2, 3).contiguous().transpose(2, 3))
    with pytest.raises(ValueError, match='FP64'):
        fused_energy_direction(q, common, c, 0, out=out.float())
    lo, hi = layer_boxes(c.nx, c.pml_cells)[0]
    box = torch.zeros((5,) + c.shape[:2] + (hi - lo,), dtype=torch.float64, device=DEVICE)
    base = dict(sigma=coefficients.sigma[0], beta=0., reference=coefficients.reference)
    with pytest.raises(ValueError, match='cover'):
        fused_energy_direction(q, common, c, 0, out=out, pml=dict(base, aux=[(lo, hi, box)]))
    dt = torch.tensor(1e-3, dtype=torch.float64, device=DEVICE)
    boxes = [(lo, hi, box), *[(a, b, torch.zeros_like(box)) for a, b in layer_boxes(c.nx, c.pml_cells)[1:]]]
    with pytest.raises(ValueError, match='in place'):
        fused_energy_direction(q, common, c, 0, out=out,
                               pml=dict(base, aux=boxes, stage=(2, [(a, b, t.clone()) for a, b, t in boxes],
                                                                 [(a, b, t.clone()) for a, b, t in boxes], dt)))
    with pytest.raises(ValueError, match='alias'):
        fused_energy_direction(q, common, c, 0, out=out, pml=dict(base, aux=boxes, stage=(1, None, boxes, dt)))
