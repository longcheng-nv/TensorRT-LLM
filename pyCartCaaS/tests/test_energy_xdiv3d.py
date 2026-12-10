"""Reciprocal division of the CuTe energy kernels (schedule letter X) is the IEEE quotient bit for bit.

* energy_cute.xdiv_helpers: 'full' and 'vote' (flag set) return x / d for every numerator - random,
  adversarial (quotient next to a rounding midpoint, maximal reciprocal error), +-0, subnormal, tiny / huge
  normal, inf, NaN - and every divisor of the thesis stretched production mesh (spacings, odd-order face
  spacings, den); 'pow2' and 'vote' (flag clear) for power-of-two divisors.
* The direction kernels with X added to the production schedule give the same out / auxiliary bits on a
  stretched mesh whose uniform block is wider than a tile (CTAs of both vote outcomes) with a state that has
  exact zeros (a free stream without transverse velocity) and a disturbance decaying to subnormal values.
Needs a CUDA device and nvidia-cutlass-dsl.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tests'))
torch = pytest.importorskip('torch')
pytest.importorskip('cutlass')
if not torch.cuda.is_available():
    pytest.skip('CUDA required', allow_module_level=True)

from pycartcaas.core3d import energy_cute  # noqa: E402

_KERNELS = {}


def _divide(kind, x, d, r, flag):
    """Apply xdiv_helpers()[kind] elementwise on the device: q[i] = helper(x[i], d[i], r[i], flag)."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda_driver
    from pycartcaas.core2d.stage_kernels import cute_wrap_all

    helper = energy_cute.xdiv_helpers()[kind]
    if kind not in _KERNELS:
        @cute.kernel
        def kernel(gX: cute.Tensor, gD: cute.Tensor, gR: cute.Tensor, gQ: cute.Tensor, gC: cute.Tensor,
                   gK: cute.Tensor, n: cutlass.Int32):
            tid, _, _ = cute.arch.thread_idx()
            bx, _, _ = cute.arch.block_idx()
            i = bx * 256 + tid
            if i < n:
                gQ[i] = helper(gX[i], gD[i], gR[i], gC[3], gC[0], gC[1], gC[2], gK)

        @cute.jit
        def launch(gX: cute.Tensor, gD: cute.Tensor, gR: cute.Tensor, gQ: cute.Tensor, gC: cute.Tensor,
                   gK: cute.Tensor, n: cutlass.Int32, blocks: cutlass.Int32, stream: cuda_driver.CUstream):
            kernel(gX, gD, gR, gQ, gC, gK, n).launch(grid=[blocks, 1, 1], block=[256, 1, 1], stream=stream)

        _KERNELS[kind] = [launch, None]
    out = torch.empty_like(x)
    consts = torch.tensor([0.0, 2.0 ** -900, 2.0 ** 900, float(flag)], dtype=torch.float64, device=x.device)
    # The energy kernels' constant buffer layout (the rare path reads C_FMAX .. C_T52 there).
    layout = torch.zeros(energy_cute.C_EXTRA + len(energy_cute.EXTRA_VALUES), dtype=torch.float64)
    layout[energy_cute.C_EXTRA:] = torch.tensor(energy_cute.EXTRA_VALUES, dtype=torch.float64)
    args, _ = cute_wrap_all((x, d, r, out, consts, layout.to(x.device)))
    n = x.numel()
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    entry = _KERNELS[kind]
    blocks = (n + 255) // 256
    if entry[1] is None:
        entry[1] = cute.compile(entry[0], *args, n, blocks, stream)
    entry[1](*args, n, blocks, stream)
    torch.cuda.synchronize()
    return out


def _bits(t):
    return t.contiguous().view(torch.int64)


def _production_divisors():
    """Every distinct spacing, odd-order face spacing of the CROR h = 1/128 mesh and den."""
    import json
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d import mesh as M
    path = REPO / 'examples/three_dimensional/configs/cror_11x9/cror_11x9_ns_h128_t30_8gpu.json'
    data = json.loads(path.read_text())
    c = CaseConfig3D.from_dict(dict(data.get('config', data)))
    values = set()
    for d, axis in enumerate(M.mesh_axes(c)):
        n = (c.nx, c.ny, c.nz)[d]
        hm = c.spacing[d] * np.asarray(axis.metric_slice(0, n), dtype=np.float64)
        values.update(float(v) for v in hm)
        values.update(float(0.5 * (a + b)) for a, b in zip(hm[:-1], hm[1:]))
    values.add((c.gamma - 1) * c.prandtl)
    return sorted(values)


def _numerators(rng, divisor, count):
    """Random magnitudes, quotients next to midpoints (and their neighbours), special values."""
    from fractions import Fraction
    xs = list(rng.choice((-1.0, 1.0), size=count) * np.ldexp(1 + rng.random(count), rng.integers(-60, 40, count)))
    for _ in range(24):
        q = math.ldexp(1 + float(rng.random()), int(rng.integers(-30, 30)))
        m = Fraction(q) + Fraction(math.ulp(q)) / 2
        x = float(Fraction(divisor) * m)
        xs += [x + k * math.ulp(x) for k in (-2, -1, 0, 1, 2)]
    for s in (0.55, 0.9, 0.99):
        t = 1 - Fraction(s) * Fraction(2) ** -53
        x = float(Fraction(divisor) * t)
        xs += [x - math.ulp(x), x, x + math.ulp(x)]
    tiny = [5e-324, -5e-324, 2.2250738585072014e-308, -1e-310, 3e-305, 2.0 ** -900, -(2.0 ** -901), 2.0 ** -899]
    huge = [2.0 ** 900, -(2.0 ** 901), 1.7e308, -1.7e308, 2.0 ** 899]
    special = [0.0, -0.0, math.inf, -math.inf]
    return xs + tiny + huge + special


def _check(kind, xs, d, flag):
    x = torch.tensor(xs, dtype=torch.float64, device='cuda')
    dd = torch.full_like(x, d)
    r = torch.full_like(x, 1.0) / dd                       # RN(1 / d) on the device (div.rn), as the kernels
    q = _divide(kind, x, dd, r, flag)
    ref = x / dd
    same = _bits(q) == _bits(ref)
    assert bool(same.all()), (kind, d, [(float(a), float(b), float(c)) for a, b, c in
                                        zip(x[~same][:5], q[~same][:5], ref[~same][:5])])


def test_full_and_vote_are_the_ieee_quotient_for_every_production_divisor():
    rng = np.random.default_rng(2026)
    divisors = _production_divisors()
    assert len(divisors) > 500
    xs_all, ds_all = [], []
    for d in divisors:
        xs = _numerators(rng, d, 64)
        xs_all += xs
        ds_all += [d] * len(xs)
    x = torch.tensor(xs_all, dtype=torch.float64, device='cuda')
    dd = torch.tensor(ds_all, dtype=torch.float64, device='cuda')
    r = torch.ones_like(dd) / dd
    ref = x / dd
    for kind, flag in (('full', 0.0), ('vote', 1.0), ('native_full', 0.0), ('native_vote', 1.0)):
        q = _divide(kind, x, dd, r, flag)
        same = _bits(q) == _bits(ref)
        bad = (~same).nonzero().reshape(-1)[:5].tolist()
        assert not bad, (kind, [(xs_all[i], ds_all[i], float(q[i]), float(ref[i])) for i in bad])


def test_nan_numerators_stay_nan():
    for kind, flag in (('full', 0.0), ('vote', 1.0), ('pow2', 0.0), ('vote', 0.0),
                       ('native_full', 0.0), ('native_vote', 1.0)):
        d = 0.0078125 if kind == 'pow2' or flag == 0.0 and kind == 'vote' else 0.288
        x = torch.tensor([math.nan, -math.nan], dtype=torch.float64, device='cuda')
        dd = torch.full_like(x, d)
        q = _divide(kind, x, dd, torch.ones_like(dd) / dd, flag)
        assert bool(torch.isnan(q).all()), kind


@pytest.mark.parametrize('d', (2.0 ** -7, 2.0 ** -3, 0.5, 2.0 ** -14))
def test_power_of_two_divisors_need_one_product(d):
    rng = np.random.default_rng(7)
    xs = list(rng.choice((-1.0, 1.0), size=4000) * np.ldexp(1 + rng.random(4000), rng.integers(-1070, 1000, 4000)))
    xs += [0.0, -0.0, 5e-324, -5e-324, 1.7e308, -1.7e308, math.inf, -math.inf]
    for kind, flag in (('pow2', 0.0), ('vote', 0.0), ('vote', 1.0), ('full', 0.0)):
        _check(kind, xs, d, flag)


def _rare_numerators(rng, d):
    """Subnormal and tiny numerators, quotients that are exact ties of the subnormal grid (and neighbours), huge."""
    from fractions import Fraction
    xs = list(rng.choice((-1.0, 1.0), size=800) * rng.integers(1, 2 ** 52, size=800) * 2.0 ** -1074)
    xs += list(rng.choice((-1.0, 1.0), size=800) * np.ldexp(1 + rng.random(800), rng.integers(-1022, -901, 800)))
    for _ in range(120):
        k = int(rng.integers(0, 2 ** 52))
        x = float(Fraction(d) * (Fraction(k) + Fraction(1, 2)) * Fraction(2) ** -1074)
        xs += [x + j * math.ulp(x) if x != 0 else j * 5e-324 for j in (-2, -1, 0, 1, 2)]
    xs += list(rng.choice((-1.0, 1.0), size=300) * np.ldexp(1 + rng.random(300), rng.integers(901, 1023, 300)))
    xs += [5e-324, -5e-324, 2.2250738585072014e-308, -2.225073858507201e-308, 1.7976931348623157e308,
           -1.7976931348623157e308, math.inf, -math.inf, 0.0, -0.0]
    return xs


@pytest.mark.parametrize('d', (0.0078125 * 1.0003, 0.0135, 0.2879999999999999, 0.999, 1.7, 3.3))
def test_rare_path_is_the_ieee_quotient_for_subnormal_tiny_and_huge_numerators(d):
    rng = np.random.default_rng(int(d * 1e6) % 2 ** 31)
    xs = _rare_numerators(rng, d)
    for kind, flag in (('full', 0.0), ('vote', 1.0), ('native_full', 0.0), ('native_vote', 1.0)):
        _check(kind, xs, d, flag)


# --------------------------------------------------------------------------- direction kernels with X
# Uniform block of 80 power-of-two rows (h = 2^-4): a tile window of 32 + 2 * 6 rows fits inside it, so CTAs of
# both vote outcomes occur (and stretched rows around it).
SPEC_WIDE = {"kind": "thesis_quartic", "h": 0.0625, "q0": 1.08,
             "x": {"block": [-2.5, 2.5], "physical": [-2.9, 2.9]},
             "y": {"block": [-2.5, 2.5], "physical": [-2.9, 2.9]},
             "z": {"block": [-2.5, 2.5], "physical": [-2.9, 2.9]}}


def _wide_config():
    from pycartcaas.core3d.config import CaseConfig3D
    return CaseConfig3D.with_mesh(SPEC_WIDE, 5, ns_flag=1, viscous_scheme="energy_stable", reynolds=500., mach=0.,
                                  freestream_velocity=(0., 0., .04), reference_velocity=.24,
                                  reference_length=.45, cfl=.5, filter_sigma=.01, backend='torch', device='cuda')


def _zero_and_subnormal_state(c):
    """Free stream along z (u = v = 0 exactly) plus a disturbance in a box whose amplitude falls to subnormal
    values towards the box edges; exact free stream outside the box."""
    from pycartcaas.backend import get_backend
    from pycartcaas.core3d.state import conservative
    nz, ny, nx = c.shape
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    cz, cy, cx = nz / 2, ny / 2, nx / 2
    r2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    blob = np.exp(-3.0 * r2)                 # 1 at the centre, subnormal on the shell r ~ 15.4..15.8, 0 beyond
    inside = (np.abs(x - cx) < 18) & (np.abs(y - cy) < 18) & (np.abs(z - cz) < 18)
    bump = np.where(inside, blob, 0.0)
    rho = 1 + 1e-3 * bump
    velocity = np.stack([2e-3 * bump, -1.5e-3 * bump, .04 + 1e-3 * bump])
    pressure = 1 / c.gamma + 2e-3 * bump
    assert np.any((bump > 0) & (bump < 2.2250738585072014e-308)), 'the disturbance must reach subnormal values'
    q = conservative(torch.tensor(rho), torch.tensor(velocity), torch.tensor(pressure), c.gamma,
                     get_backend('torch', 'cpu'))
    return q.to('cuda').contiguous()


@pytest.mark.parametrize('j', (0, 1, 2))
def test_x_matches_the_division_kernels_on_zero_and_subnormal_state(j, monkeypatch):
    import test_fused_energy_triton3d as T
    from pycartcaas.core3d.energy_streaming import prepare_streamed_energy_fields
    c = _wide_config()
    base = energy_cute._base_schedule()
    for rank in (0, 1):
        local_config, coefficients, owned_slice = T.slab(c, rank)
        q = _zero_and_subnormal_state(local_config)
        common = prepare_streamed_energy_fields(q, local_config, coefficients.viscosity_mask)
        start = torch.mul(T.owned(q, owned_slice), 0).contiguous()
        layer = T.boxes_from_sigma(coefficients.sigma[j], j, owned_slice)
        shape = T.owned(q, owned_slice).shape
        support = coefficients.sigma[j] > 0
        support = T.owned(support, owned_slice) if j == 2 else support
        rng = np.random.default_rng(5 + j)
        current = torch.tensor(rng.normal(size=shape) * 1e-4, device='cuda') * support
        dt = torch.tensor(7.1e-4, dtype=torch.float64, device='cuda')
        results = {}
        # x tiles of 32 x 8 so that whole x tiles fall into the uniform block (power-of-two vote), as y / z do.
        for tiles in ('', 'x=32x8'):
            monkeypatch.setenv(energy_cute.TILES_ENV, tiles)
            for name, letters in (('base', None), ('X', 'X')):
                if letters:
                    entries = {k: tuple(e + letters for e in v) for k, v in base.items()}
                    monkeypatch.setenv(energy_cute.SCHEDULE_ENV, ';'.join(f'{k}={",".join(v)}'
                                                                         for k, v in entries.items()))
                else:
                    monkeypatch.delenv(energy_cute.SCHEDULE_ENV, raising=False)
                cur = [(lo, hi, T.along(current, j, lo, hi).contiguous()) for lo, hi in layer]
                written = [(lo, hi, torch.full_like(box, float('nan'))) for lo, hi, box in cur]
                pml = dict(sigma=coefficients.sigma[j], beta=coefficients.beta[j], reference=coefficients.reference)
                if layer:
                    pml['aux'] = cur
                    pml['stage'] = (1, None, written, dt)
                else:
                    pml['aux'] = []
                    pml['stage'] = (1, None, [], dt)
                out = start.clone()
                energy_cute.fused_energy_direction(q, common, local_config, j, owned_slice=owned_slice, out=out,
                                                   pml=pml)
                results[(tiles, name)] = (out, [box for _, _, box in written])
        ref_out, ref_boxes = results[('', 'base')]
        for key, (out, boxes) in results.items():
            assert torch.equal(_bits(out), _bits(ref_out)), (key, j, rank)
            for a, b in zip(boxes, ref_boxes):
                assert torch.equal(_bits(a), _bits(b)), (key, j, rank, 'aux')
