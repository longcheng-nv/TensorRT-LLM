"""PCC_IB_ROOT_FAST=...,mega: one cooperative PCG kernel per solve (ib_root_gpu_mega).

Not bitwise the graph executor (block inverse preconditioner, different summation order), so the
checks are: agreement with the graph and the reference solves within the solve tolerance, the
original-operator acceptance, run-to-run determinism, frozen zero columns and the original
maximum-iteration error."""
import numpy as np
import pytest
import torch

from pycartcaas.core3d.ib import ImmersedBoundary3D
from pycartcaas.core3d.ib_root_gpu import RootGPUInfluenceSolve
from pycartcaas.geometry3d import generate_surface

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the PCG megakernel needs CUDA")
BASE = "block=cols16_r256_pipe,iters=1,predict,precapture,async"


def problem():
    axis = (np.arange(40) - 19.5) * .04
    mesh = generate_surface(dict(type="sphere", radius=.55), .05)
    return ImmersedBoundary3D(mesh, (axis, axis, axis), ns_flag=1, density_mode="exact", distribution_flag=3,
                              tolerance=1e-12)


def solver(ib, **kwargs):
    options = dict(small_dense_limit=0, block_size=256, graph_batch_size=8, coalesced_blocks=True, tolerance=1e-10)
    options.update(kwargs)
    return RootGPUInfluenceSolve(ib.operators, ib.normals, 1, "cuda:0", **options)


def inputs(ib, seed=7):
    n, m = ib.interpolation.shape
    rng = np.random.default_rng(seed)
    rhs = rng.normal(size=(n, 3))
    rhs[:, 2] *= 1e-6
    return rhs, 1. + .08 * np.sin(np.arange(m) * .29)


def device_solve(helper, rhs, rho):
    """Device inputs take solve_device_fast, i.e. the megakernel (host inputs take the original graph solve)."""
    import cupy as cp
    return helper.solve(cp.asarray(rhs), cp.asarray(rho))


@pytest.fixture
def launches(monkeypatch):
    """Counts megakernel launches."""
    from pycartcaas.core3d import ib_root_gpu_mega
    count = {"n": 0}
    original = ib_root_gpu_mega.MegaPCG.solve

    def counted(self, rhs, rho):
        count["n"] += 1
        return original(self, rhs, rho)

    monkeypatch.setattr(ib_root_gpu_mega.MegaPCG, "solve", counted)
    return count


def test_mega_source_compiles_without_a_device():
    """NVRTC compile check of both index types (no GPU, no CUDA context)."""
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    from pycartcaas.core3d.ib_root_gpu_mega import kernel_source
    variants = ((512, 1, 64, 2, False), (512, 2, 32, 4, True), (1024, 1, 64, 8, True), (256, 4, 32, 1, False))
    for (index_type, block_size), (threads, minb, qrows, sub, m32) in zip(
            (("long long", 256), ("int", 256), ("long long", 37), ("long long", 200)), variants):
        source = kernel_source(index_type, block_size, threads, minb, qrows, sub, m32)
        program = nvrtc.createProgram(source, "mega.cu", [], [])
        nvrtc.compileProgram(program, ["--std=c++14", "--gpu-architecture=compute_90"])
        ptx = nvrtc.getPTX(program)
        assert b".entry ib_pcg_mega" in (ptx if isinstance(ptx, bytes) else ptx.encode())


@cuda
def test_mega_solves_agree_with_the_graph_and_reference_solves(monkeypatch, launches):
    pytest.importorskip("cupy")
    ib = problem()
    rhs, rho = inputs(ib)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE)
    graph = solver(ib)
    expected_graph, _, _ = device_solve(graph, rhs, rho)
    graph_iterations = list(graph.last_info["root_gpu_column_iterations"])
    reference = RootGPUInfluenceSolve(ib.operators, ib.normals, 1, "cuda:0", small_dense_limit=0, block_size=256,
                                      tolerance=1e-10)
    expected, _, _ = reference.solve(rhs, rho)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",mega")
    mega = solver(ib)
    for scale in (1., .37):                              # two solves of the same pose
        answer, residual, iterations = device_solve(mega, rhs * scale, rho)
        assert mega._graph_execution._mega is not None
        assert residual < 1e-10 and max(mega.last_info["root_gpu_column_residuals"]) < 1e-10
        for column in range(3):
            for target in (expected_graph, expected):
                error = np.linalg.norm(answer[:, column] - scale * target[:, column]) / np.linalg.norm(scale * target[:, column])
                assert error < 2e-9, (column, error)
        counts = mega.last_info["root_gpu_column_iterations"]
        # ~300 iterations here: a different summation order moves the count by a few iterations
        assert all(abs(a - b) <= max(3, .03 * b) for a, b in zip(counts, graph_iterations)), (counts, graph_iterations)
        assert mega.last_info["root_gpu_preconditioner_parity_relative"] < 1e-10
    assert launches["n"] == 2


@cuda
def test_mega_is_deterministic_and_keeps_zero_columns_frozen(monkeypatch, launches):
    pytest.importorskip("cupy")
    ib = problem()
    rhs, rho = inputs(ib, seed=3)
    rhs[:, 1] = 0.
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",mega")
    runs = []
    for _ in range(2):
        mega = solver(ib)
        answer, residual, iterations = device_solve(mega, rhs, rho)
        runs.append((np.asarray(answer).tobytes(), residual, iterations, list(mega.last_info["root_gpu_column_iterations"])))
        np.testing.assert_array_equal(answer[:, 1], np.zeros(len(answer)))
        assert mega.last_info["root_gpu_column_iterations"][1] == 0
    assert runs[0] == runs[1] and launches["n"] == 2


@cuda
def test_mega_keeps_the_maximum_iteration_error(monkeypatch, launches):
    pytest.importorskip("cupy")
    ib = problem()
    rhs, rho = inputs(ib, seed=9)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",mega")
    helper = solver(ib, max_iterations=3)
    with pytest.raises(RuntimeError, match="maximum iterations"):
        device_solve(helper, rhs, rho)
    assert launches["n"] == 1


@cuda
def test_mega_handles_a_principal_block_smaller_than_256(monkeypatch, launches):
    """Fewer markers than one block: the block size is the marker count (not 256)."""
    pytest.importorskip("cupy")
    axis = (np.arange(22) - 10.5) * .1
    mesh = generate_surface(dict(type="sphere", radius=.23), .2)
    ib = ImmersedBoundary3D(mesh, (axis, axis, axis), ns_flag=1, density_mode="exact", distribution_flag=3,
                            tolerance=1e-12)
    n, m = ib.interpolation.shape
    assert n < 256
    rng = np.random.default_rng(13)
    rhs, rho = rng.normal(size=(n, 3)), 1. + .1 * rng.random(m)
    reference = RootGPUInfluenceSolve(ib.operators, ib.normals, 1, "cuda:0", small_dense_limit=0, block_size=256,
                                      tolerance=1e-10)
    expected, _, _ = reference.solve(rhs, rho)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",mega")
    mega = solver(ib)
    answer, residual, _ = device_solve(mega, rhs, rho)
    assert launches["n"] == 1 and mega._graph_execution.index.shape[1] == n and mega._graph_execution._mega is not None
    assert residual < 1e-10 and mega.last_info["root_gpu_preconditioner_parity_relative"] < 1e-10
    for column in range(3):
        assert np.linalg.norm(answer[:, column] - expected[:, column]) / np.linalg.norm(expected[:, column]) < 2e-9


def test_mega_variant_knobs_are_validated():
    from pycartcaas.core3d.ib_root_gpu_mega import variant
    assert variant({}) == (512, 1, 64, 2, False)
    assert variant({"PCC_MEGA_THREADS": "1024", "PCC_MEGA_QROWS": "64", "PCC_MEGA_SUB": "4", "PCC_MEGA_M32": "1"}) == (1024, 1, 64, 4, True)
    for bad in ({"PCC_MEGA_THREADS": "384"}, {"PCC_MEGA_MINB": "3"}, {"PCC_MEGA_THREADS": "1024", "PCC_MEGA_MINB": "4"},
                {"PCC_MEGA_QROWS": "48"}, {"PCC_MEGA_SUB": "3"}, {"PCC_MEGA_M32": "2"}):
        with pytest.raises(ValueError):
            variant(bad)


@cuda
def test_mega_fp32_block_inverse_keeps_the_fp64_acceptance(monkeypatch, launches):
    """PCC_MEGA_M32=1: FP32 block inverse (FP64 products and sums), tuned launch shape; the solution still
    passes the original FP64 operator check and agrees with the reference solve."""
    pytest.importorskip("cupy")
    ib = problem()
    rhs, rho = inputs(ib, seed=21)
    reference = RootGPUInfluenceSolve(ib.operators, ib.normals, 1, "cuda:0", small_dense_limit=0, block_size=256,
                                      tolerance=1e-10)
    expected, _, _ = reference.solve(rhs, rho)
    for key, value in (("PCC_MEGA_M32", "1"), ("PCC_MEGA_MINB", "2"), ("PCC_MEGA_QROWS", "32"), ("PCC_MEGA_SUB", "4")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PCC_IB_ROOT_FAST", BASE + ",mega")
    mega = solver(ib)
    answer, residual, _ = device_solve(mega, rhs, rho)
    executor = mega._graph_execution._mega
    assert executor.m32 and executor.block_inverse.dtype.itemsize == 4 and launches["n"] == 1
    assert residual < 1e-10 and mega.last_info["root_gpu_preconditioner_parity_relative"] < 1e-10
    for column in range(3):
        error = np.linalg.norm(answer[:, column] - expected[:, column]) / np.linalg.norm(expected[:, column])
        assert error < 2e-9, (column, error)
