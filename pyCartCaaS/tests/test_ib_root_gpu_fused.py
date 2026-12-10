"""PCC_IB_ROOT_FAST=...,fuse: the fused PCG iteration (GraphPCGExecution.step_fused) leaves bitwise the
buffers of the production iteration (GraphPCGExecution.step), and whole solves are bitwise unchanged."""
import numpy as np
import pytest
import torch

from pycartcaas.core3d.ib import ImmersedBoundary3D
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve
from pycartcaas.geometry3d import generate_surface

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused PCG kernels need CUDA")
BASE = "block=cols16_r256_pipe,iters=1,predict,precapture,async"


def problem():
    axis = (np.arange(40) - 19.5) * .04
    mesh = generate_surface(dict(type="sphere", radius=.55), .05)
    return ImmersedBoundary3D(mesh, (axis, axis, axis), ns_flag=1, density_mode="exact", distribution_flag=3,
                              tolerance=1e-12)


def solver(ib):
    return RootGPUInfluenceSolve(ib.operators, ib.normals, 1, "cuda:0", small_dense_limit=0, block_size=256,
                                 graph_batch_size=8, coalesced_blocks=True, tolerance=1e-10)


def test_fused_layout_invariant_of_the_principal_blocks():
    """The fused preconditioner scatters z through `index`: positions < count must hold the Morton
    permutation, `inverse_order` its inverse and `valid` exactly the positions < count."""
    from pycartcaas.core3d.ib_root_gpu_blocks import interpolation_csr, principal_blocks
    ib = problem()
    count = ib.interpolation.shape[0]
    order = np.random.default_rng(3).permutation(count)
    blocks = principal_blocks(interpolation_csr(ib.interpolation), ib.normals, 1, order, block_size=256)
    flat = blocks.index.ravel()
    np.testing.assert_array_equal(flat[:count], order)
    np.testing.assert_array_equal(blocks.inverse_order[flat[:count]], np.arange(count))
    np.testing.assert_array_equal(blocks.valid.ravel(), np.arange(flat.size) < count)


@cuda
def test_fused_iterations_leave_bitwise_the_buffers_of_step(monkeypatch):
    cp = pytest.importorskip("cupy")
    from pycartcaas.core3d.ib_root_gpu_graph import GraphPCGExecution
    ib = problem()
    owner = solver(ib)
    n, m = ib.interpolation.shape
    assert n > 3 * 256                                  # several principal blocks and padding
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE)
    reference = GraphPCGExecution(owner, 8)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",fuse")
    fused = GraphPCGExecution(owner, 8)
    assert reference._fused is None and fused._fused is not None
    rng = np.random.default_rng(11)
    rhs = cp.asarray(rng.normal(size=(n, 3)))
    rhs[:, 2] *= 1e-3                                   # columns converge at different iterations
    rhs[:, 1] *= 0.
    rhs[0, 1] = 1e-30                                   # a tiny column (signed zeros, early freezing)
    rho = cp.asarray(1. + .1 * np.sin(np.arange(m) * .37))
    for exe in (reference, fused):
        for array in (*exe.buffer.values(), *exe.scalars.values(), exe.grid, exe.unsorted, exe.lower, exe.selected):
            array.fill(0.)
        exe._initialize_device(rhs, rho)

    def state(exe):
        arrays = {**{f"buffer.{k}": v for k, v in exe.buffer.items()},
                  **{f"scalar.{k}": v for k, v in exe.scalars.items()},
                  "grid": exe.grid, "unsorted": exe.unsorted, "active": exe.active, "counts": exe.counts,
                  "invalid": exe.invalid}
        return {k: cp.asnumpy(v).tobytes() for k, v in arrays.items()}

    cp.cuda.Device().synchronize()
    assert state(reference) == state(fused)
    converged = None
    for iteration in range(1, 401):                     # until every column is frozen, then three no-op steps
        reference.step()
        fused.step_fused()
        a, b = state(reference), state(fused)
        different = sorted(k for k in a if a[k] != b[k])
        assert not different, f"iteration {iteration}: {different}"
        if converged is None and not cp.asnumpy(reference.active).any():
            converged = iteration
        if converged is not None and iteration >= converged + 3:
            break
    assert converged is not None, "the reference PCG did not freeze every column within 400 iterations"
    assert cp.asnumpy(reference.counts).max() > 8        # the comparison covered real iterations
    assert int(cp.asnumpy(fused._fused_counter)[0]) == 0  # the last block reset the completion counter


@cuda
def test_fused_solves_are_bitwise_the_unfused_fast_solves(monkeypatch):
    """Device inputs take solve_device_fast (host inputs take the original GraphPCGExecution.solve)."""
    cp = pytest.importorskip("cupy")
    from pycartcaas.core3d import ib_root_gpu_graph
    ib = problem()
    n, m = ib.interpolation.shape
    rng = np.random.default_rng(5)
    rhs = rng.normal(size=(n, 3))
    rho = 1. + .05 * rng.random(m)
    calls = {"fused": 0}
    original = ib_root_gpu_graph.GraphPCGExecution.step_fused

    def counted(self):
        calls["fused"] += 1
        return original(self)

    monkeypatch.setattr(ib_root_gpu_graph.GraphPCGExecution, "step_fused", counted)
    results = []
    for tokens in (BASE, BASE + ",fuse"):
        monkeypatch.setenv("PCC_IB_ROOT_FAST", tokens)
        owner = solver(ib)
        runs = []
        for scale in (1., 1.3, .2):                     # capture, then replays of the same graph
            x, residual, iterations = owner.solve(cp.asarray(rhs * scale), cp.asarray(rho * (2. - scale / 2)))
            runs.append((np.asarray(x).tobytes(), residual, iterations,
                         list(owner.last_info["root_gpu_column_iterations"]),
                         list(owner.last_info["root_gpu_column_residuals"])))
        assert (owner._graph_execution._fused is not None) == tokens.endswith("fuse")
        assert owner._graph_execution.fast_graph is not None    # the fast path ran (its graph was captured)
        results.append(runs)
    assert calls["fused"] >= 2                          # warm-up + capture of the fused iteration
    assert results[0] == results[1]
