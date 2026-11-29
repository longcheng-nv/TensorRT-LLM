"""Optional float64 dense Torch LU for a fixed immersed-boundary matrix.

The original operator is copied without a diagonal shift, regularization or
other model change. Factorization is cached in the object. NumPy right-hand
sides and solutions make this a small optional seam in the CPU sparse IB
path; every returned solution is checked against the original host matrix.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import sparse


class TorchInfluenceSolve:
    """Factor a nonsingular influence matrix once and solve vector/multi-RHS.

    CUDA uses a dense double-precision LU with partial pivoting. ``device=cpu``
    is useful for parity tests. There is no fallback to another solver or a
    modified operator when factorization or the requested residual fails.
    ``solve`` returns ``(NumPy solution, Frobenius relative residual, number
    of iterative-refinement corrections)``. Each nonzero RHS column must
    additionally meet the same relative tolerance individually.
    """

    def __init__(self, matrix, device="cuda:0", tolerance=1e-9, *, max_refinement=3):
        import torch
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("tolerance must be finite and lie in (0,1)")
        if not isinstance(max_refinement, int) or max_refinement < 0:
            raise ValueError("max_refinement must be a nonnegative integer")
        if sparse.issparse(matrix):
            if np.iscomplexobj(matrix.data):
                raise ValueError("influence matrix must be real")
            self.host_matrix = matrix.astype(np.float64, copy=True).tocsr()
            finite = np.isfinite(self.host_matrix.data).all()
        else:
            if np.iscomplexobj(matrix):
                raise ValueError("influence matrix must be real")
            self.host_matrix = np.array(matrix, dtype=np.float64, copy=True)
            finite = np.isfinite(self.host_matrix).all()
        shape = self.host_matrix.shape
        if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0 or not finite:
            raise ValueError("influence matrix must be finite, square and nonempty")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("influence LU supports cpu and CUDA devices")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA dense influence solve requested but Torch CUDA is unavailable")
        self.tolerance = float(tolerance)
        self.max_refinement = max_refinement
        self.size = shape[0]
        self.matrix_bytes = self.size * self.size * 8
        self.solve_count = 0
        self.last_column_residuals = []
        started = time.perf_counter()
        dense = self.host_matrix.toarray() if sparse.issparse(self.host_matrix) else self.host_matrix
        with torch.no_grad():
            self.matrix = torch.tensor(dense, dtype=torch.float64, device=self.device)
            self.factors, self.pivots, info = torch.linalg.lu_factor_ex(self.matrix, check_errors=False)
            status = int(info.item())
            if status != 0:
                raise RuntimeError(f"Singular or invalid influence matrix in Torch LU (factorization info={status}); no regularization applied")
            if not bool(torch.isfinite(self.factors).all().item()):
                raise RuntimeError("Nonfinite influence LU factors; no regularization applied")
        self.factorization_seconds = time.perf_counter() - started

    def _residual(self, rhs, solution):
        residual = rhs - self.host_matrix @ solution
        rhs_norms = np.linalg.norm(rhs, axis=0)
        error_norms = np.linalg.norm(residual, axis=0)
        relative_columns = np.zeros_like(rhs_norms)
        np.divide(error_norms, rhs_norms, out=relative_columns, where=rhs_norms != 0)
        relative_columns[(rhs_norms == 0) & (error_norms != 0)] = np.inf
        relative = float(np.linalg.norm(residual) / np.linalg.norm(rhs))
        return residual, relative, relative_columns

    def solve(self, rhs):
        import torch
        if np.iscomplexobj(rhs):
            raise ValueError("influence right-hand side must be real")
        values = np.asarray(rhs, dtype=np.float64)
        if (values.ndim not in (1, 2) or values.shape[0] != self.size
                or (values.ndim == 2 and values.shape[1] == 0) or not np.isfinite(values).all()):
            raise ValueError(f"Expected a finite ({self.size},) or ({self.size},K>=1) right-hand side")
        vector = values.ndim == 1
        rhs2 = np.ascontiguousarray(values[:, None] if vector else values)
        if not np.any(rhs2):
            self.solve_count += 1
            self.last_column_residuals = [0.] * rhs2.shape[1]
            return np.zeros_like(values), 0., 0
        with torch.no_grad():
            device_rhs = torch.as_tensor(rhs2, dtype=torch.float64, device=self.device)
            device_solution = torch.linalg.lu_solve(self.factors, self.pivots, device_rhs)
            solution = device_solution.detach().cpu().numpy().copy()
            for corrections in range(self.max_refinement + 1):
                residual, relative, column_relative = self._residual(rhs2, solution)
                if (np.isfinite(relative) and np.isfinite(column_relative).all()
                        and relative <= self.tolerance and np.max(column_relative) <= self.tolerance):
                    self.last_column_residuals = column_relative.tolist()
                    self.solve_count += 1
                    return (solution[:, 0] if vector else solution), relative, corrections
                if corrections == self.max_refinement:
                    break
                correction_rhs = torch.as_tensor(np.ascontiguousarray(residual), dtype=torch.float64, device=self.device)
                correction = torch.linalg.lu_solve(self.factors, self.pivots, correction_rhs)
                solution += correction.detach().cpu().numpy()
        raise RuntimeError(f"Torch influence solve residual {relative:.3e}, worst column {np.max(column_relative):.3e} exceeds {self.tolerance:.3e}; no regularization applied")


def benchmark(output, device="cuda:0", repeats=40):
    """Benchmark the actual 2562-marker sphere Gram matrix against SciPy LU."""
    import torch
    from scipy.sparse.linalg import splu
    from ..geometry3d import generate_surface
    from .ib import build_delta_operators
    if repeats < 2:
        raise ValueError("At least two benchmark repeats are required")
    mesh = generate_surface({"type": "sphere", "radius": .5}, .0575)
    points, normals, areas = mesh.vertex_quadrature()
    axes = tuple(-length / 2 + (np.arange(round(length / .05)) + .5) * .05 for length in (8., 6., 6.))
    operators = build_delta_operators(points, axes, areas)
    matrix = operators.gram.tocsc()
    started = time.perf_counter()
    cpu = splu(matrix, permc_spec="MMD_AT_PLUS_A")
    cpu_factor_seconds = time.perf_counter() - started
    gpu = TorchInfluenceSolve(matrix, device=device, tolerance=1e-9)
    generator = np.random.default_rng(20261101)
    # Both a smooth physically typical mismatch and an arbitrary vector test
    # correctness without conflating solution error with matrix conditioning.
    smooth = np.column_stack((np.ones(len(points)), points[:, 1], points[:, 2])) * .2
    arbitrary = generator.normal(size=(len(points), 3))
    results = {}
    for name, rhs in (("smooth", smooth), ("arbitrary", arbitrary)):
        cpu_solution = cpu.solve(rhs)
        gpu_solution, relative, corrections = gpu.solve(rhs)
        cpu_relative = float(np.linalg.norm(matrix @ cpu_solution - rhs) / np.linalg.norm(rhs))
        solution_difference = float(np.linalg.norm(gpu_solution - cpu_solution) / np.linalg.norm(cpu_solution))
        if cpu_relative > 1e-9:
            raise RuntimeError(f"CPU benchmark residual {cpu_relative} does not meet tolerance")
        # Warm both paths before collecting full host-in/host-out wall times.
        for _ in range(5):
            cpu.solve(rhs)
            gpu.solve(rhs)
        cpu_times, gpu_times = [], []
        for _ in range(repeats):
            started = time.perf_counter()
            x = cpu.solve(rhs)
            cpu_residual = float(np.linalg.norm(matrix @ x - rhs) / np.linalg.norm(rhs))
            cpu_times.append(time.perf_counter() - started)
            if cpu_residual > 1e-9:
                raise RuntimeError("CPU benchmark solve failed its residual check")
            started = time.perf_counter()
            gpu.solve(rhs)
            gpu_times.append(time.perf_counter() - started)
        results[name] = {"cpu_relative_residual": cpu_relative, "gpu_relative_residual": relative,
                         "gpu_column_relative_residuals": gpu.last_column_residuals,
                         "refinement_corrections": corrections, "relative_solution_difference": solution_difference,
                         "cpu_median_seconds": float(np.median(cpu_times)),
                         "gpu_median_seconds": float(np.median(gpu_times)),
                         "cpu_min_seconds": float(np.min(cpu_times)), "gpu_min_seconds": float(np.min(gpu_times)),
                         "speedup_median": float(np.median(cpu_times) / np.median(gpu_times))}
    result = {"schema": "pycartcaas.core3d.ib_gpu_benchmark.v1", "status": "benchmark_complete",
              "device": str(gpu.device), "gpu_name": torch.cuda.get_device_name(gpu.device) if gpu.device.type == "cuda" else None,
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "matrix_shape": list(matrix.shape), "matrix_nnz": matrix.nnz,
              "cpu_factor_nnz": int(cpu.L.nnz + cpu.U.nnz), "dense_matrix_bytes": gpu.matrix_bytes,
              "cpu_factorization_seconds": cpu_factor_seconds, "gpu_factorization_seconds": gpu.factorization_seconds,
              "repeats": repeats, "workloads": results,
              "timing_scope": "cached factor; NumPy RHS to returned NumPy solution including original-host-matrix residual check; factorization excluded",
              "model_change": "none: same unregularized float64 operator",
              "recommendation": "optional_torch_solver_is_faster" if all(v["speedup_median"] > 1 for v in results.values()) else "retain_cpu_default; no universal speedup measured"}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.benchmark, args.device, args.repeats), indent=2))
