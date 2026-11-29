"""Optional all-CUDA exact-density immersed-boundary projection.

This execution path uses exactly I diag(1/rho) I.T, with the normal dot
products for Euler. Density, momentum, weighted Gram assembly, factorization,
correction and diagnostics stay on the GPU. No diagonal shift, clipping or
alternate force model is used. Only scalar diagnostics and point forces are
returned to the host; the conservative CUDA state is updated in place.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import sparse


class TorchExactIBProjector:
    """Cache one surface pose's sparse operators; factor its exact A_rho.

    ``points`` should be supplied for exact point-torque diagnostics, especially
    across a periodic seam. Without it, the interpolation's first moment is
    used. ``gram_backend='auto'`` attempts CUDA CSR x CSR once, then uses
    CSR x cached dense I.T if that operation is unavailable. Both assemble
    the same operator. A failed Cholesky or residual is always an error.
    """

    def __init__(self, operators, normals, ns_flag, device, tolerance=1e-9, *,
                 points=None, gram_backend="auto", max_refinement=3,
                 max_dense_bytes=512 * 1024 ** 2):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("TorchExactIBProjector requires an available CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if ns_flag not in (0, 1):
            raise ValueError("ns_flag must be 0 or 1")
        if not math.isfinite(tolerance) or not 0 < tolerance < 1:
            raise ValueError("tolerance must be finite and in (0,1)")
        if gram_backend not in ("auto", "sparse", "dense_rhs"):
            raise ValueError("gram_backend must be auto, sparse or dense_rhs")
        if not isinstance(max_refinement, int) or max_refinement < 0:
            raise ValueError("max_refinement must be a nonnegative integer")
        interpolation = operators.interpolation.astype(np.float64).tocsr()
        interpolation.check_format(full_check=True)
        interpolation.sum_duplicates()
        interpolation.sort_indices()
        self.count, self.active_count = interpolation.shape
        if self.count < 1 or self.active_count < 1 or not np.isfinite(interpolation.data).all():
            raise ValueError("Invalid sparse interpolation operator")
        self.dense_gram_bytes = self.count * self.count * 8
        self.max_dense_bytes = int(max_dense_bytes)
        if self.dense_gram_bytes > self.max_dense_bytes:
            raise ValueError("Exact CUDA dense Gram exceeds max_dense_bytes; select the CPU matrix-free exact solver")
        normal = np.asarray(normals, dtype=np.float64)
        if normal.shape != (self.count, 3) or not np.isfinite(normal).all():
            raise ValueError("normals must have shape (marker_count,3) and be finite")
        if not np.allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-10):
            raise ValueError("normals must be unit vectors")
        indices = np.asarray(operators.active_indices)
        if (indices.shape != (self.active_count,) or not np.issubdtype(indices.dtype, np.integer)
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("Active grid indices must be unique and match interpolation columns")
        self.shape = tuple(operators.shape)
        if len(self.shape) != 3 or any(not isinstance(n, (int, np.integer)) or n <= 0 for n in self.shape):
            raise ValueError("Eulerian shape must contain three positive integers")
        if indices.min() < 0 or indices.max() >= math.prod(self.shape):
            raise ValueError("Active grid index is outside the Eulerian state")
        coordinates = np.asarray(operators.active_coordinates, dtype=np.float64)
        if coordinates.shape != (self.active_count, 3) or not np.isfinite(coordinates).all():
            raise ValueError("Active grid coordinates must have shape (active_count,3)")
        surface_volumes = np.asarray(operators.surface_volumes, dtype=np.float64)
        if surface_volumes.shape != (self.count,) or np.any(surface_volumes <= 0) or not np.isfinite(surface_volumes).all():
            raise ValueError("Surface volumes must be positive and finite")
        self.cell_volume = float(operators.cell_volume)
        if not math.isfinite(self.cell_volume) or self.cell_volume <= 0:
            raise ValueError("Cell volume must be positive and finite")
        if points is None:
            points = interpolation @ coordinates
        points = np.asarray(points, dtype=np.float64)
        if points.shape != (self.count, 3) or not np.isfinite(points).all():
            raise ValueError("points must have shape (marker_count,3)")
        self.ns_flag, self.tolerance = ns_flag, float(tolerance)
        self.max_refinement = max_refinement
        self.gram_backend = gram_backend
        self.factorizations = 0
        self.apply_count = 0
        self.partition_error = float(operators.partition_error)
        host_gram = (interpolation @ interpolation.T).tocsr()
        if not ns_flag:
            coo = host_gram.tocoo()
            host_gram = sparse.coo_matrix((coo.data * np.einsum("ij,ij->i", normal[coo.row], normal[coo.col]),
                                          (coo.row, coo.col)), shape=coo.shape).tocsr()
            host_gram.eliminate_zeros()
        self.matrix_nnz = int(host_gram.nnz)
        with torch.no_grad():
            self.interpolation = self._csr(interpolation)
            self.transpose = self._csr(interpolation.T.tocsr())
            self.indices = torch.tensor(indices, dtype=torch.long, device=self.device)
            self.coordinates = torch.tensor(coordinates, dtype=torch.float64, device=self.device)
            self.normals = torch.tensor(normal, dtype=torch.float64, device=self.device)
            self.points = torch.tensor(points, dtype=torch.float64, device=self.device)
            self.surface_volumes = torch.tensor(surface_volumes, dtype=torch.float64, device=self.device)
            self.normal_dot = None if ns_flag else self.normals @ self.normals.T
        self._transpose_dense = None
        if gram_backend == "dense_rhs":
            self._ensure_dense_transpose()

    def _csr(self, matrix):
        torch = self.torch
        return torch.sparse_csr_tensor(torch.tensor(matrix.indptr, dtype=torch.int64, device=self.device),
                    torch.tensor(matrix.indices, dtype=torch.int64, device=self.device),
                    torch.tensor(matrix.data, dtype=torch.float64, device=self.device),
                    size=matrix.shape, device=self.device, check_invariants=True)

    def _ensure_dense_transpose(self):
        if self._transpose_dense is None:
            if self.active_count * self.count * 8 > self.max_dense_bytes:
                raise ValueError("Cached dense I.T exceeds max_dense_bytes for the CUDA Gram fallback")
            self._transpose_dense = self.transpose.to_dense()

    def _weighted_gram(self, invrho):
        torch = self.torch
        I = self.interpolation
        weighted = torch.sparse_csr_tensor(I.crow_indices(), I.col_indices(),
                      I.values() * invrho[I.col_indices()], size=I.shape, device=self.device, check_invariants=False)
        if self.gram_backend in ("auto", "sparse"):
            try:
                gram = torch.sparse.mm(weighted, self.transpose).to_dense()
                self.gram_backend = "sparse"
            except (NotImplementedError, RuntimeError) as error:
                # This fallback changes execution only. Cholesky/residual
                # failures below are never caught or routed to another model.
                if self.gram_backend == "sparse":
                    raise
                text = str(error).lower()
                if not any(word in text for word in ("not implemented", "not supported", "unsupported", "sparse")):
                    raise
                self.gram_backend = "dense_rhs"
                self._ensure_dense_transpose()
                gram = torch.sparse.mm(weighted, self._transpose_dense)
        else:
            gram = torch.sparse.mm(weighted, self._transpose_dense)
        return gram if self.ns_flag else gram * self.normal_dot

    def _operator(self, value, invrho):
        torch = self.torch
        if self.ns_flag:
            return torch.sparse.mm(self.interpolation, torch.sparse.mm(self.transpose, value) * invrho[:, None])
        source = torch.sparse.mm(self.transpose, self.normals * value)
        trace = torch.sparse.mm(self.interpolation, source * invrho[:, None])
        return (trace * self.normals).sum(dim=1, keepdim=True)

    def apply(self, q, dt, wall_velocity, rotation_center):
        """Project CUDA float64 q in place and return CPU diagnostics/forces."""
        torch = self.torch
        if (not isinstance(q, torch.Tensor) or q.device != self.device or q.dtype != torch.float64
                or tuple(q.shape) != (5,) + self.shape or not q.is_contiguous()):
            raise ValueError("Exact CUDA projection needs a contiguous float64 state on the projector's CUDA device with the expected shape")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        velocity = np.asarray(wall_velocity, dtype=np.float64)
        center = np.asarray(rotation_center, dtype=np.float64)
        if velocity.shape != (self.count, 3) or not np.isfinite(velocity).all() or center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Wall velocity and rotation center must be finite, with shapes (marker_count,3) and (3,)")
        with torch.no_grad():
            active = q.reshape(5, -1).index_select(1, self.indices)
            rho = active[0]
            if not bool((torch.isfinite(active).all() & (rho > 0).all()).item()):
                raise FloatingPointError("Exact CUDA IB predictor has nonfinite state or nonpositive density")
            wall = torch.as_tensor(velocity, dtype=torch.float64, device=self.device)
            body_center = torch.as_tensor(center, dtype=torch.float64, device=self.device)
            momentum = active[1:4].T.contiguous()
            invrho = rho.reciprocal()
            mismatch = wall - torch.sparse.mm(self.interpolation, momentum * invrho[:, None])
            rhs = mismatch if self.ns_flag else (mismatch * self.normals).sum(dim=1, keepdim=True)
            gram = self._weighted_gram(invrho)
            factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
            status = int(info.item())
            if status != 0:
                raise RuntimeError(f"Exact CUDA influence Cholesky failed at leading minor {status}; no regularization applied")
            self.factorizations += 1
            answer = torch.cholesky_solve(rhs, factor)
            rhs_norm = torch.linalg.vector_norm(rhs)
            relative = 0.
            for corrections in range(self.max_refinement + 1):
                residual = rhs - self._operator(answer, invrho)
                ratio = torch.linalg.vector_norm(residual) / torch.where(rhs_norm > 0, rhs_norm, torch.ones_like(rhs_norm))
                relative = float(ratio.item())
                if math.isfinite(relative) and relative <= self.tolerance:
                    break
                if corrections == self.max_refinement:
                    raise RuntimeError(f"Exact CUDA influence residual {relative:.3e} exceeds {self.tolerance:.3e}; no regularization applied")
                answer += torch.cholesky_solve(residual, factor)
            point_scaled = answer if self.ns_flag else self.normals * answer
            delta_momentum = torch.sparse.mm(self.transpose, point_scaled)
            new_momentum = momentum + delta_momentum
            delta_energy = ((new_momentum * new_momentum).sum(dim=1) - (momentum * momentum).sum(dim=1)) * invrho / 2
            active[1:4] = new_momentum.T
            active[4] += delta_energy
            # Compute every validation quantity before mutating the flow.
            velocity_trace = torch.sparse.mm(self.interpolation, new_momentum * invrho[:, None])
            rho_trace = torch.sparse.mm(self.interpolation, rho[:, None])
            momentum_trace = torch.sparse.mm(self.interpolation, new_momentum) / rho_trace
            slip = velocity_trace - wall
            normal_slip = (slip * self.normals).sum(dim=1)
            measure = torch.linalg.vector_norm(slip, dim=1) if self.ns_flag else normal_slip.abs()
            tangent_slip = torch.linalg.vector_norm(slip - normal_slip[:, None] * self.normals, dim=1)
            point_impulse = point_scaled * self.cell_volume
            grid_impulse = delta_momentum * self.cell_volume
            force = -grid_impulse.sum(dim=0) / dt
            torque = -torch.linalg.cross(self.coordinates - body_center, grid_impulse, dim=1).sum(dim=0) / dt
            point_torque = -torch.linalg.cross(self.points - body_center, point_impulse, dim=1).sum(dim=0) / dt
            work = delta_energy.sum() * self.cell_volume / dt
            surface_work = (point_impulse * wall).sum() / dt
            dissipation = .5 * (delta_momentum * delta_momentum * invrho[:, None]).sum() * self.cell_volume / dt
            def trace_error(trace):
                difference = trace - wall
                return torch.linalg.vector_norm(difference, dim=1) if self.ns_flag else (difference * self.normals).sum(dim=1).abs()
            scalars = torch.stack((measure.max(), (measure.square().mean()).sqrt(), normal_slip.abs().max(), tangent_slip.max(),
                                   work, surface_work, dissipation, (work - surface_work + dissipation).abs(),
                                   trace_error(momentum_trace).max(), trace_error(velocity_trace).max(),
                                   torch.linalg.vector_norm(grid_impulse.sum(dim=0) - point_impulse.sum(dim=0)),
                                   torch.linalg.vector_norm(torque - point_torque)))
            packed = torch.cat((force, torque, scalars)).cpu().numpy()
            point_force = (point_impulse / dt).cpu().numpy()
            if not np.isfinite(packed).all() or not np.isfinite(point_force).all():
                raise FloatingPointError("Nonfinite exact CUDA IB result; flow was not modified")
            q.reshape(5, -1).index_copy_(1, self.indices, active)
        self.apply_count += 1
        f, t = packed[:3].tolist(), packed[3:6].tolist()
        d = packed[6:]
        diagnostic = {"force": f, "torque": t, "force_on_body": f, "torque_on_body": t,
                      "wall_slip_linf": float(d[0]), "wall_slip_rms": float(d[1]),
                      "normal_slip_linf": float(d[2]), "tangential_slip_linf": float(d[3]),
                      "solve_relative_residual": relative, "linear_relative_residual": relative,
                      "wall_error_max": float(d[0]), "linear_iterations": corrections,
                      "work_rate": float(d[4]), "surface_work_rate": float(d[5]),
                      "projection_dissipation_rate": float(d[6]), "exact_energy_identity_error": float(d[7]),
                      "momentum_trace_wall_error": float(d[8]), "velocity_trace_wall_error": float(d[9]),
                      "force_balance_error": float(d[10]), "torque_balance_error": float(d[11]),
                      "delta_partition_error": self.partition_error,
                      "lagrangian_points": self.count, "active_cells": self.active_count,
                      "matrix_nnz": self.matrix_nnz, "linear_solver": "torch_dense_cholesky_exact",
                      "density_mode": "exact", "factorizations": self.factorizations,
                      "density_factorizations": self.factorizations, "operator_builds": 1,
                      "gram_backend": self.gram_backend, "forcing_energy_convention": "preserve_internal_energy"}
        return diagnostic, point_force


__all__ = ["TorchExactIBProjector"]
