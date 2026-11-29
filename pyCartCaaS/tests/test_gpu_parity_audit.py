"""GPU kernel parity regressions.

Five groups; every CUDA test skips cleanly without a CUDA device and per
generated kernel when its package (triton / cutlass CuTe DSL) is missing.

(a) Odd-grid stage-kernel parity. ``ws.kau[5:]`` starts 40*ny*nx bytes into
    the (10, ny, nx) fp64 residual buffer, i.e. 8 mod 16 on every grid with an
    odd cell count; a CuTe launcher that wraps it with a fixed
    ``assumed_align=16`` fails ("Tensor data pointer is not aligned to 16
    bytes"). Direct kernel-level check of ``fused_drp_residual``
    (reference / Triton / CuTe) on random flux stacks with a real
    ``ensure_workspace`` state, max abs diff <= 1e-13.
(b) Fused viscous PML-mask parity: Triton/CuTe vs the reference for
    ``viscous_pml_mask`` on and off on a stretched-metric mesh, plus the band
    structure (exact zeros over the PML frame, non-zero inside).
(c) 20-step N-S end-to-end parity: numpy vs CUDA reference vs Triton vs CuTe
    on u/v/p/rho (rtol 1e-12 / atol 1e-13) and graphed == eager bit-exact.
(d) 12-step coupled (in-stage) filter with the sigma schedule switching
    mid-run (``filter_start_time = 5*dt``): graphed == eager bit-exact and
    numpy == CUDA reference at rtol 1e-12.
(e) Dead-graphed-solver capture hazard: a dropped ``Solver2D`` with CUDA
    graphs that a ``solver.graph_stepper <-> stepper.solver`` reference cycle
    kept alive would survive until a cyclic GC pass; torch 2.12's
    ``torch.cuda.graph.__enter__`` does not collect before ``capture_begin``,
    so that pass can run *inside* a later capture and
    ``~CUDAGraph`` -> ``cudaGraphExecDestroy`` (illegal while capturing,
    compute-sanitizer error 900) invalidates it (surfaces as
    ``CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`` on the next checked launch, e.g.
    the CuTe one). The multi-solver helpers here therefore ``gc.collect()``
    after every run, and ``DeadGraphedSolverCaptureHazardTests`` reproduces the
    hazard deterministically (it fails unless ``cuda_graph.py`` breaks the
    cycle and/or collects before capturing).
"""

import gc
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycartcaas.core2d.config import CaseConfig2D
from pycartcaas.core2d.fluxes import update_conservative_variables
from pycartcaas.core2d.mesh import Mesh2D, transform_coordinate_2d
from pycartcaas.core2d.solver import Solver2D
from pycartcaas.core2d.stage_kernels import _available, fused_drp_residual
from pycartcaas.core2d.state import State2D
from pycartcaas.core2d.viscous import viscosity_stress_term
from pycartcaas.core2d.workspace import ensure_workspace

GENERATED = ("triton", "cute_dsl")
FIELDS = ("u", "v", "p", "rho")
# Same N-S base as tests/test_stage_kernels.py (64x56, npml 8, Re=150, Ma=0.3).
NS_BASE = dict(
    nx=64, ny=56, npml=8, cylinder_points=20, mach=0.3, ns_flag=1, reynolds=150.0,
)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _host(backend, array) -> np.ndarray:
    return np.array(backend.to_numpy(array), dtype=np.float64, copy=True)


def _require(test: unittest.TestCase, kernel: str | None = None) -> None:
    if not _cuda_available():
        test.skipTest("CUDA device not available")
    if kernel in GENERATED and not _available(kernel):
        test.skipTest(f"{kernel} not installed")


def _smooth_fields(state: State2D) -> None:
    """Deterministic smooth primitives (same family as the golden fixtures)."""

    cfg = state.config
    b = state.backend
    xx, yy = np.meshgrid(
        np.linspace(0.0, 1.0, cfg.nx), np.linspace(0.0, 1.0, cfg.ny), indexing="xy"
    )
    two_pi = 2.0 * np.pi
    state.u[:] = b.asarray(cfg.mach + 0.05 * np.sin(two_pi * xx) * np.cos(two_pi * yy))
    state.v[:] = b.asarray(0.04 * np.cos(two_pi * xx) * np.sin(2.0 * two_pi * yy))
    state.p[:] = b.asarray(cfg.p_inlet * (1.0 + 0.03 * np.cos(two_pi * (xx + yy))))
    state.rho[:] = b.asarray(cfg.rho_inlet * (1.0 + 0.02 * np.sin(two_pi * (xx - yy))))
    update_conservative_variables(state)


# --------------------------------------------------------------------------
# (a) odd-grid stage-kernel parity
# --------------------------------------------------------------------------

# (nx, ny, npml): 7x11 and 33x33 and 163x163 have odd cell counts (the kau
# y-half is then 8 mod 16); 64x57 has an odd ny but an even cell count.
ODD_GRIDS = ((7, 11, 3), (33, 33, 8), (64, 57, 8), (163, 163, 24))


class OddGridStageKernelParityTests(unittest.TestCase):
    def _state(self, nx: int, ny: int, npml: int, kernel: str):
        cfg = CaseConfig2D(
            nx=nx, ny=ny, npml=npml, na=3, cylinder_points=12, mach=0.3,
            backend="torch", device="cuda", stage_kernel=kernel,
        )
        state = State2D.allocate(cfg)
        return state, ensure_workspace(state)

    @staticmethod
    def _apply(state, ws, f, g, k0, kau0):
        import torch

        state.f_stack.copy_(f)
        state.g_stack.copy_(g)
        ws.k.copy_(k0)
        ws.kau.copy_(kau0)
        fused_drp_residual(state, ws, "x")
        fused_drp_residual(state, ws, "y")
        torch.cuda.synchronize()
        return ws.k.clone(), ws.kau.clone()

    def _assert_parity(self, kernel: str) -> None:
        _require(self, kernel)
        import torch

        misaligned_covered = False
        for nx, ny, npml in ODD_GRIDS:
            with self.subTest(nx=nx, ny=ny, npml=npml):
                gen = torch.Generator(device="cpu").manual_seed(1000 * nx + ny)

                def rnd(*shape):
                    return (torch.rand(shape, generator=gen, dtype=torch.float64) * 2.0 - 1.0).cuda()

                f, g, k0, kau0 = rnd(5, ny, nx), rnd(5, ny, nx), rnd(5, ny, nx), rnd(10, ny, nx)
                ref_state, ref_ws = self._state(nx, ny, npml, "reference")
                k_ref, kau_ref = self._apply(ref_state, ref_ws, f, g, k0, kau0)
                alt_state, alt_ws = self._state(nx, ny, npml, kernel)
                misaligned_covered |= alt_ws.kau[5:].data_ptr() % 16 != 0
                k_alt, kau_alt = self._apply(alt_state, alt_ws, f, g, k0, kau0)
                self.assertIs(alt_ws.stage_kernel_impl.__name__ != "_fused_reference", True)
                dk = (k_alt - k_ref).abs().max().item()
                dkau = (kau_alt - kau_ref).abs().max().item()
                self.assertLessEqual(dk, 1e-13, f"{kernel} K residual diverged on {nx}x{ny}")
                self.assertLessEqual(dkau, 1e-13, f"{kernel} KAu residual diverged on {nx}x{ny}")
                # The kernels actually did work (non-empty core).
                self.assertGreater((k_ref - k0).abs().max().item(), 0.0)
        # The regression precondition: at least one grid handed the kernel a
        # kau y-half that is only 8-byte aligned.
        self.assertTrue(misaligned_covered, "no odd-cell-count grid exercised the 8 mod 16 kau half")

    def test_cute_dsl_odd_grid_parity(self):
        self._assert_parity("cute_dsl")

    def test_triton_odd_grid_parity(self):
        self._assert_parity("triton")


# --------------------------------------------------------------------------
# (b) fused viscous PML-mask parity (stretched metrics)
# --------------------------------------------------------------------------


class ViscousMaskParityTests(unittest.TestCase):
    @staticmethod
    def _stretched_mesh(cfg: CaseConfig2D) -> Mesh2D:
        """Smooth cubic stretch (up to ~22% at the edges) -> non-unit xi/eta/J."""

        delta = cfg.delta

        def axis(n: int) -> np.ndarray:
            i = np.arange(n, dtype=float) - 0.5 * (n - 1)
            return delta * (i + 0.3 * i**3 / float(n * n))

        x, y = axis(cfg.nx), axis(cfg.ny)
        jacobian, xi_x, eta_y = transform_coordinate_2d(x, y, delta)
        return Mesh2D.from_arrays(x=x, y=y, jacobian=jacobian, xi_x=xi_x, eta_y=eta_y)

    def _increments(self, kernel: str, mask_on: bool):
        cfg = CaseConfig2D(
            **NS_BASE, backend="torch", device="cuda", stage_kernel=kernel,
            viscous_pml_mask=mask_on,
        )
        state = State2D.allocate(cfg, mesh=self._stretched_mesh(cfg))
        # Sanity: the metrics really are non-unit.
        b = state.backend
        self.assertGreater(np.abs(_host(b, state.mesh.jacobian) - 1.0).max(), 0.1)
        _smooth_fields(state)
        f0, g0 = _host(b, state.f_stack), _host(b, state.g_stack)
        viscosity_stress_term(state)
        return _host(b, state.f_stack) - f0, _host(b, state.g_stack) - g0

    def _assert_mask_parity(self, kernel: str) -> None:
        _require(self, kernel)
        nx, ny, npml = NS_BASE["nx"], NS_BASE["ny"], NS_BASE["npml"]
        frame = np.ones((ny, nx), dtype=bool)
        frame[npml : ny - npml, npml : nx - npml] = False
        for mask_on in (True, False):
            with self.subTest(viscous_pml_mask=mask_on):
                ref = self._increments("reference", mask_on)
                alt = self._increments(kernel, mask_on)
                for name, r, a in zip(("F", "G"), ref, alt, strict=True):
                    self.assertLessEqual(
                        np.abs(a - r).max(), 1e-13,
                        f"fused {kernel} viscous {name} increments diverged (mask={mask_on})",
                    )
                    self.assertGreater(np.abs(r).max(), 0.0)
                    # Continuity (q1) and the unused q4 slot are never touched.
                    self.assertTrue(np.all(a[[0, 3]] == 0.0))
                    if mask_on:
                        self.assertTrue(
                            np.all(a[:, frame] == 0.0),
                            f"{kernel} {name}: non-zero viscous increment inside the PML frame",
                        )
                        for comp in (1, 2, 4):
                            self.assertGreater(np.abs(a[comp][~frame]).max(), 0.0)
                    else:
                        # Mask off: the frame must be touched (the switch is real).
                        self.assertGreater(np.abs(a[:, frame]).max(), 0.0)

    def test_triton_viscous_mask_parity(self):
        self._assert_mask_parity("triton")

    def test_cute_dsl_viscous_mask_parity(self):
        self._assert_mask_parity("cute_dsl")

    def test_reference_mask_band_structure(self):
        """The reference itself (numpy) honours the band: exact zeros in the frame."""

        nx, ny, npml = NS_BASE["nx"], NS_BASE["ny"], NS_BASE["npml"]
        frame = np.ones((ny, nx), dtype=bool)
        frame[npml : ny - npml, npml : nx - npml] = False
        for mask_on in (True, False):
            cfg = CaseConfig2D(**NS_BASE, viscous_pml_mask=mask_on)
            state = State2D.allocate(cfg, mesh=self._stretched_mesh(cfg))
            _smooth_fields(state)
            f0 = state.f_stack.copy()
            viscosity_stress_term(state)
            inc = state.f_stack - f0
            if mask_on:
                self.assertTrue(np.all(inc[:, frame] == 0.0))
            else:
                self.assertGreater(np.abs(inc[:, frame]).max(), 0.0)
            self.assertGreater(np.abs(inc[:, ~frame]).max(), 0.0)


# --------------------------------------------------------------------------
# (c) 20-step N-S end-to-end parity incl. CUDA graphs
# --------------------------------------------------------------------------


def _run_solver(cfg: CaseConfig2D, steps: int) -> dict:
    solver = Solver2D.initialize(cfg)
    for _ in range(steps):
        solver.step()
    b = solver.state.backend
    out = {name: _host(b, getattr(solver.state, name)) for name in FIELDS}
    out["q_stack"] = _host(b, solver.state.q_stack)
    out["au_stack"] = _host(b, solver.state.au_stack)
    out["cl"] = float(solver.cl)
    out["cd"] = float(solver.cd)
    out["graphs"] = len(solver.graph_stepper.graphs) if solver.graph_stepper else 0
    out["time"] = solver.time
    # Retire the solver NOW. Were a graphed solver kept alive by a
    # solver <-> CudaGraphStepper cycle and the cyclic GC ran during a later
    # solver's capture, its ~CUDAGraph (cudaGraphExecDestroy) would
    # invalidate that capture (see module docstring, (e)).
    del solver
    gc.collect()
    if b.is_torch:
        import torch

        torch.cuda.synchronize()
    return out


def _assert_close(test, alt: dict, ref: dict, label: str, rtol=1e-12, atol=1e-13) -> None:
    for name in FIELDS:
        np.testing.assert_allclose(
            alt[name], ref[name], rtol=rtol, atol=atol, err_msg=f"{label}: {name} diverged"
        )
    test.assertFalse(any(np.isnan(alt[name]).any() for name in FIELDS), f"{label}: NaN")


def _assert_bit_exact(test, alt: dict, ref: dict, label: str) -> None:
    for name in (*FIELDS, "q_stack", "au_stack"):
        test.assertTrue(np.array_equal(alt[name], ref[name]), f"{label}: {name} not bit-exact")
    test.assertEqual(alt["cl"], ref["cl"], f"{label}: cl not bit-exact")
    test.assertEqual(alt["cd"], ref["cd"], f"{label}: cd not bit-exact")


class EndToEndNSParityTests(unittest.TestCase):
    STEPS = 20
    _runs: dict = {}

    @classmethod
    def _run(cls, backend: str, device: str, kernel: str = "reference", graphs: bool = False) -> dict:
        key = (backend, device, kernel, graphs)
        if key not in cls._runs:
            cfg = CaseConfig2D(
                **NS_BASE, total_steps=cls.STEPS, backend=backend, device=device,
                stage_kernel=kernel, use_cuda_graphs=graphs,
            )
            cls._runs[key] = _run_solver(cfg, cls.STEPS)
        return cls._runs[key]

    def test_cuda_reference_matches_numpy(self):
        _require(self)
        _assert_close(self, self._run("torch", "cuda"), self._run("numpy", "cpu"), "cuda-reference vs numpy")

    def _assert_generated(self, kernel: str) -> None:
        _require(self, kernel)
        alt = self._run("torch", "cuda", kernel)
        _assert_close(self, alt, self._run("numpy", "cpu"), f"{kernel} vs numpy")
        _assert_close(self, alt, self._run("torch", "cuda"), f"{kernel} vs cuda-reference")

    def test_triton_matches_numpy_and_cuda_reference(self):
        self._assert_generated("triton")

    def test_cute_dsl_matches_numpy_and_cuda_reference(self):
        self._assert_generated("cute_dsl")

    def _assert_graphed(self, kernel: str) -> None:
        _require(self, kernel)
        graphed = self._run("torch", "cuda", kernel, graphs=True)
        self.assertGreaterEqual(graphed["graphs"], 2, "CUDA graphs were not captured (5/6-stage variants)")
        _assert_bit_exact(self, graphed, self._run("torch", "cuda", kernel), f"{kernel} graphed vs eager")
        _assert_close(self, graphed, self._run("numpy", "cpu"), f"{kernel}+graphs vs numpy")

    def test_cute_dsl_cuda_graphs_bit_exact(self):
        self._assert_graphed("cute_dsl")

    def test_triton_cuda_graphs_bit_exact(self):
        self._assert_graphed("triton")


# --------------------------------------------------------------------------
# (d) coupled filter + mid-run sigma schedule change under CUDA graphs
# --------------------------------------------------------------------------


class CoupledFilterScheduleTests(unittest.TestCase):
    """``filter_start_time = 5*dt`` so sigma leaves the constant window at step
    6 and ramps 0.5 -> 0.3 over the following steps while the in-stage
    (coupled) filter and the post-step filter both run."""

    STEPS = 12
    _runs: dict = {}

    @classmethod
    def _config(cls, coupled_flag: int, **kw) -> CaseConfig2D:
        base = CaseConfig2D(
            **NS_BASE, total_steps=cls.STEPS, coupled_flag=coupled_flag,
            coupled_filter_enabled=True, filter_sigma=0.5, **kw,
        )
        return replace(base, filter_start_time=5.0 * base.dt)

    @classmethod
    def _run(cls, coupled_flag: int, backend: str, device: str, kernel: str = "reference", graphs: bool = False) -> dict:
        key = (coupled_flag, backend, device, kernel, graphs)
        if key not in cls._runs:
            cfg = cls._config(
                coupled_flag, backend=backend, device=device, stage_kernel=kernel, use_cuda_graphs=graphs
            )
            cls._runs[key] = _run_solver(cfg, cls.STEPS)
        return cls._runs[key]

    def test_schedule_really_changes_mid_run(self):
        from pycartcaas.core2d.filter import filter_sigma_value

        cfg = self._config(0)
        sigmas = [filter_sigma_value(cfg, (k + 1) * cfg.dt) for k in range(self.STEPS)]
        self.assertEqual(sigmas[0], 0.5)
        self.assertGreater(len(set(sigmas)), 3, sigmas)
        self.assertEqual(sigmas[-1], 0.3)

    def _assert_numpy_vs_cuda(self, coupled_flag: int) -> None:
        _require(self)
        _assert_close(
            self, self._run(coupled_flag, "torch", "cuda"), self._run(coupled_flag, "numpy", "cpu"),
            f"coupled_flag={coupled_flag} cuda-reference vs numpy",
        )

    def test_cuda_reference_matches_numpy(self):
        self._assert_numpy_vs_cuda(0)

    def test_cuda_reference_matches_numpy_coupled_ib(self):
        self._assert_numpy_vs_cuda(1)

    def _assert_graphed(self, coupled_flag: int) -> None:
        _require(self)
        for kernel in ("reference", *GENERATED):
            if kernel in GENERATED and not _available(kernel):
                continue
            with self.subTest(kernel=kernel):
                graphed = self._run(coupled_flag, "torch", "cuda", kernel, graphs=True)
                self.assertGreaterEqual(graphed["graphs"], 2)
                _assert_bit_exact(
                    self, graphed, self._run(coupled_flag, "torch", "cuda", kernel),
                    f"coupled_flag={coupled_flag} {kernel} graphed vs eager",
                )

    def test_graphed_matches_eager_bit_exact(self):
        self._assert_graphed(0)

    def test_graphed_matches_eager_bit_exact_coupled_ib(self):
        self._assert_graphed(1)


# --------------------------------------------------------------------------
# (e) dead graphed solver finalized during a later capture
# --------------------------------------------------------------------------


class DeadGraphedSolverCaptureHazardTests(unittest.TestCase):
    """Deterministic reproduction of the GC-timing hazard described in the
    module docstring: forces a cyclic GC pass inside the second solver's
    capture while the first (dropped) graphed solver is still cyclic garbage.
    Passes as long as ``cuda_graph.py`` makes dropped solvers die by refcount
    (no solver <-> stepper cycle) and/or collects before ``capture_begin``."""

    def test_dropped_graphed_solver_does_not_poison_next_capture(self):
        _require(self)
        import torch
        from unittest import mock

        from pycartcaas.core2d.cuda_graph import CudaGraphStepper

        cfg = CaseConfig2D(
            **NS_BASE, total_steps=3, backend="torch", device="cuda",
            use_cuda_graphs=True, stage_kernel="reference",
        )
        gc.collect()
        first = Solver2D.initialize(cfg)
        for _ in range(3):
            first.step()
        self.assertGreaterEqual(len(first.graph_stepper.graphs), 2)
        del first  # with the cycle in place only a GC pass can free its graphs

        original_body = CudaGraphStepper._body

        def body_with_gc_pass(stepper, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                gc.collect()  # what the gen-0 threshold does at a random moment
            return original_body(stepper, *args, **kwargs)

        second = Solver2D.initialize(cfg)
        with mock.patch.object(CudaGraphStepper, "_body", body_with_gc_pass):
            for _ in range(3):
                second.step()
        torch.cuda.synchronize()
        self.assertGreaterEqual(len(second.graph_stepper.graphs), 2)
        del second
        gc.collect()


if __name__ == "__main__":
    unittest.main()
