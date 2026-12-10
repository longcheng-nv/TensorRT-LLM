"""Device-resident immersed-boundary projection: ImmersedBoundary3D(linear_solver="torch_resident").

The operators, constraint and force model of the CPU sparse path of ``ImmersedBoundary3D.apply`` - momentum or
exact density mode, the N-S no-slip or the normal-only constraint, the optional wall model of
core3d/wall_model.py - with every step on the device of the Torch state:

* the interpolation / spreading operators (and the wall model's probe / stress operators) are Torch CSR tensors;
* the constant-density influence matrix (the Gram matrix, or its normal-only form) is factored once per pose (dense
  LU, no shift or regularisation) and inverted explicitly, so that every solve is one matrix-vector product;
* momentum mode solves it directly, with iterative refinement against the sparse matrix whenever the residual
  exceeds the tolerance; exact mode runs the PCG of ``ImmersedBoundary3D._solve_exact`` (same matrix-free operator,
  that LU as preconditioner, the same stopping rule ``|r| <= 0.1 tol |b|`` per column);
* the wall model's Spalding law is solved by a fixed number of Newton steps from a log-law initial guess
  (``EquilibriumWallModel.uplus_torch``).

Only the scalar diagnostics and the marker forces return to the host, in one copy per projection. The dense
inverse holds M^2 doubles (M markers; twice that while it is formed): meant for stationary or rarely re-posed bodies
up to a few times 10^4 markers.
The results equal the CPU path's to round-off (different summation order), not bit for bit.
"""
from __future__ import annotations

import math

import numpy as np


class TorchResidentIB:
    """One surface pose's device operators and influence LU (see the module docstring)."""

    def __init__(self, ib, device, *, max_dense_bytes=24 * 1024 ** 3):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        ops = ib.operators
        self.count = len(ib.points)
        if self.count * self.count * 8 > max_dense_bytes:
            raise ValueError(f"torch_resident: the dense influence LU of {self.count} markers exceeds "
                             f"{max_dense_bytes} bytes; use linear_solver='direct' or coarser markers")
        self.ns_flag = int(ib.ns_flag)
        self.wall_model = ib.wall_model
        self.normal_only = not (ib.ns_flag and ib.wall_model is None)
        self.density_mode = ib.density_mode
        self.tolerance = float(ib.tolerance)
        self.max_iterations = int(ib.max_iterations)
        self.cell_volume = float(ops.cell_volume)
        self.partition_error = float(ops.partition_error)
        self.matrix_nnz = int(ib.matrix.nnz)
        self.active_count = int(len(ops.active_indices))
        f64 = dict(dtype=torch.float64, device=self.device)
        with torch.no_grad():
            self.I = self._csr(ops.interpolation)
            self.IT = self._csr(ops.interpolation_transpose)
            self.indices = torch.tensor(np.asarray(ops.active_indices), dtype=torch.long, device=self.device)
            self.coordinates = torch.tensor(np.asarray(ops.active_coordinates), **f64)
            self.normals = torch.tensor(np.asarray(ib.normals), **f64)
            self.wall = torch.tensor(np.asarray(ib.wall_velocity), **f64)
            self.points = torch.tensor(np.asarray(ib.points), **f64)
            self.matrix = self._csr(ib.matrix)
            dense = torch.as_tensor(ib.matrix.toarray(), **f64)
            lu, pivots, info = torch.linalg.lu_factor_ex(dense, check_errors=False)
            if int(info.item()) != 0 or not bool(torch.isfinite(lu).all()):
                raise RuntimeError("Singular or nonfinite immersed-boundary influence LU (torch_resident); "
                                   "increase surface point spacing or repair duplicate points")
            # The explicit inverse (from the LU, once per pose) turns every solve into a matrix-vector product: the
            # two triangular solves of an LU are sequential and far slower on a GPU. The influence matrix is
            # symmetric positive definite and well conditioned for marker spacings near h, and every solution is
            # still checked against the sparse matrix (iterative refinement when the residual exceeds the tolerance).
            dense.copy_(torch.eye(self.count, dtype=torch.float64, device=self.device))
            self.inverse = torch.linalg.lu_solve(lu, pivots, dense)
            del dense, lu, pivots
            if not bool(torch.isfinite(self.inverse).all()):
                raise RuntimeError("Nonfinite immersed-boundary influence inverse (torch_resident)")
            if self.wall_model is not None:
                probe, stress = ib.probe_operators, ib.stress_operators
                self.P = self._csr(probe.interpolation)
                self.probe_indices = torch.tensor(np.asarray(probe.active_indices), dtype=torch.long,
                                                  device=self.device)
                self.ST = self._csr(stress.interpolation_transpose)
                self.stress_indices = torch.tensor(np.asarray(stress.active_indices), dtype=torch.long,
                                                   device=self.device)
                self.stress_volume = float(stress.cell_volume)
                self.stress_coordinates = torch.tensor(np.asarray(stress.active_coordinates), **f64)
                self.areas = torch.tensor(np.asarray(ib.areas), **f64)
                self.gamma = float(self.wall_model.config.gamma)

    def _csr(self, matrix):
        torch = self.torch
        m = matrix.tocsr(copy=True)        # the builder's operators are sealed: sort a copy
        m.sum_duplicates()
        m.sort_indices()
        return torch.sparse_csr_tensor(torch.tensor(m.indptr, dtype=torch.int64, device=self.device),
                                       torch.tensor(m.indices, dtype=torch.int64, device=self.device),
                                       torch.tensor(m.data, dtype=torch.float64, device=self.device),
                                       size=m.shape, device=self.device, check_invariants=True)

    def _mm(self, matrix, value):
        return self.torch.sparse.mm(matrix, value)

    # ------------------------------------------------------------------ linear solves
    def _lu_solve(self, rhs):
        return self.inverse @ rhs

    def _operator(self, value, invrho):
        """Exact-density influence operator (matrix-free), as ImmersedBoundary3D._solve_exact."""
        if not self.normal_only:
            return self._mm(self.I, self._mm(self.IT, value) * invrho[:, None])
        source = self._mm(self.IT, self.normals * value)
        trace = self._mm(self.I, source * invrho[:, None])
        return (trace * self.normals).sum(dim=1, keepdim=True)

    def _solve_momentum(self, rhs, valid):
        torch = self.torch
        answer = self._lu_solve(rhs)
        rhs_norm = torch.linalg.vector_norm(rhs)
        corrections = 0
        while True:
            residual = rhs - self._mm(self.matrix, answer)
            ok, rnorm, bnorm = torch.stack((valid.to(torch.float64), torch.linalg.vector_norm(residual),
                                            rhs_norm)).tolist()
            if ok != 1.0:
                raise FloatingPointError("IB predictor has nonfinite state or nonpositive density")
            relative = rnorm / bnorm if bnorm > 0 else rnorm
            if math.isfinite(relative) and relative <= self.tolerance:
                return answer, relative, corrections
            if corrections == 3 or not math.isfinite(relative):
                raise RuntimeError(f"torch_resident influence solve residual {relative:.3e} exceeds "
                                   f"{self.tolerance:.3e}; no regularization applied")
            answer = answer + self._lu_solve(residual)
            corrections += 1

    def _solve_exact(self, rhs, invrho, valid):
        """Column-wise PCG on the exact-density operator, LU-preconditioned (as the CPU path)."""
        torch = self.torch
        b = rhs
        bnorm = torch.linalg.vector_norm(b, dim=0)
        ok, total = torch.stack((valid.to(torch.float64), torch.linalg.vector_norm(b))).tolist()
        if ok != 1.0:
            raise FloatingPointError("IB predictor has nonfinite state or nonpositive density")
        if total == 0:
            return torch.zeros_like(b), 0.0, 0
        target = 0.1 * self.tolerance * bnorm
        x = torch.zeros_like(b)
        r = b.clone()
        z = self._lu_solve(r)
        p = z.clone()
        rz = (r * z).sum(dim=0)
        iterations = 0
        converged = bool((torch.linalg.vector_norm(r, dim=0) <= target).all())
        while not converged:
            if iterations >= self.max_iterations:
                raise RuntimeError("torch_resident exact-density PCG did not converge; inspect geometry/grid "
                                   "conditioning")
            ap = self._operator(p, invrho)
            pap = (p * ap).sum(dim=0)
            alpha = torch.where(pap != 0, rz / torch.where(pap != 0, pap, torch.ones_like(pap)), torch.zeros_like(pap))
            x = x + alpha * p
            r = r - alpha * ap
            iterations += 1
            converged = bool((torch.linalg.vector_norm(r, dim=0) <= target).all())
            if converged:
                break
            z = self._lu_solve(r)
            rz_new = (r * z).sum(dim=0)
            beta = torch.where(rz != 0, rz_new / torch.where(rz != 0, rz, torch.ones_like(rz)), torch.zeros_like(rz))
            rz = rz_new
            p = z + beta * p
        residual = self._operator(x, invrho) - b
        relative = float(torch.linalg.vector_norm(residual)) / total
        if not math.isfinite(relative) or relative > self.tolerance:
            raise RuntimeError(f"torch_resident exact-density residual {relative:.3e} exceeds {self.tolerance:.3e}")
        return x, relative, iterations

    # ------------------------------------------------------------------ wall model
    def _wall_stress(self, flat, dt):
        torch = self.torch
        from .state import primitive
        wm = self.wall_model
        cells = flat.index_select(1, self.probe_indices)
        rho_c, velocity_c, p_c = primitive(cells, self.gamma)
        temperature_c = self.gamma * p_c / rho_c
        rho_p = self._mm(self.P, rho_c[:, None])[:, 0]
        velocity_p = self._mm(self.P, velocity_c.T.contiguous())
        temperature_p = self._mm(self.P, temperature_c[:, None])[:, 0]
        tau, tangent, u_tau, yplus, speed = wm.wall_stress_torch(rho_p, velocity_p, temperature_p, self.normals,
                                                                 self.wall)
        point_impulse = -(tau * self.areas * dt)[:, None] * tangent
        active = flat.index_select(1, self.stress_indices)
        momentum = active[1:4].T
        delta = self._mm(self.ST, point_impulse / self.stress_volume)
        new_momentum = momentum + delta
        active[4] += ((new_momentum * new_momentum).sum(dim=1) - (momentum * momentum).sum(dim=1)) / (2 * active[0])
        active[1:4] = new_momentum.T
        flat.index_copy_(1, self.stress_indices, active)
        scalars = torch.stack((u_tau.mean(), u_tau.max(), tau.mean(), yplus.mean(), yplus.min(), speed.mean()))
        return point_impulse, delta * self.stress_volume, scalars

    # ------------------------------------------------------------------ projection
    def apply(self, ib, q, dt, time, source_weight=1.0):
        """Project ``q`` in place; return (diagnostics, marker impulse / dt as a host array). The wall-model shear
        acts over source_weight * dt (the RK stage increment)."""
        torch = self.torch
        exact = self.density_mode == "exact"
        if ib.wall_velocity_function is not None:      # prescribed per-projection marker velocity
            self.wall = torch.as_tensor(ib.wall_velocity, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            flat = q.view(5, -1)
            wall = self._wall_stress(flat, dt * float(source_weight)) if self.wall_model is not None else None
            active = flat.index_select(1, self.indices)
            rho = active[0]
            valid = torch.isfinite(active).all() & (rho > 0).all()
            momentum = active[1:4].T.contiguous()
            rho_boundary = self._mm(self.I, rho[:, None])[:, 0]
            if exact:
                mismatch = self.wall - self._mm(self.I, momentum / rho[:, None])
            else:
                mismatch = rho_boundary[:, None] * self.wall - self._mm(self.I, momentum)
            rhs = (mismatch * self.normals).sum(dim=1, keepdim=True) if self.normal_only else mismatch
            if exact:
                answer, relative, iterations = self._solve_exact(rhs, rho.reciprocal(), valid)
            else:
                answer, relative, iterations = self._solve_momentum(rhs, valid)
            point_scaled = answer * self.normals if self.normal_only else answer
            delta_momentum = self._mm(self.IT, point_scaled)
            new_momentum = momentum + delta_momentum
            delta_energy = ((new_momentum * new_momentum).sum(dim=1) - (momentum * momentum).sum(dim=1)) / (2 * rho)
            active[1:4] = new_momentum.T
            active[4] += delta_energy
            momentum_trace = self._mm(self.I, new_momentum) / rho_boundary[:, None]
            velocity_trace = self._mm(self.I, new_momentum / rho[:, None])
            achieved = velocity_trace if exact else momentum_trace
            slip = achieved - self.wall
            normal_slip = (slip * self.normals).sum(dim=1)
            measure = torch.linalg.vector_norm(slip, dim=1) if self.ns_flag else normal_slip.abs()
            tangent_slip = torch.linalg.vector_norm(slip - normal_slip[:, None] * self.normals, dim=1)
            point_impulse = point_scaled * self.cell_volume
            grid_impulse = delta_momentum * self.cell_volume
            center = torch.as_tensor(ib.rotation_center + ib.translation_velocity * time, dtype=torch.float64,
                                     device=q.device)
            force = -grid_impulse.sum(dim=0) / dt
            torque = -torch.linalg.cross(self.coordinates - center, grid_impulse, dim=1).sum(dim=0) / dt
            grid_total = grid_impulse.sum(dim=0)
            if wall is not None:
                wall_point, wall_grid, wall_scalars = wall
                force = force - wall_grid.sum(dim=0) / dt
                torque = torque - torch.linalg.cross(self.stress_coordinates - center, wall_grid, dim=1).sum(dim=0) / dt
                point_impulse = point_impulse + wall_point
                grid_total = grid_total + wall_grid.sum(dim=0)
            point_torque = -torch.linalg.cross(self.points - center, point_impulse, dim=1).sum(dim=0) / dt
            work = delta_energy.sum() * self.cell_volume / dt
            surface_work = (point_impulse * self.wall).sum() / dt
            dissipation = .5 * (delta_momentum * delta_momentum / rho[:, None]).sum() * self.cell_volume / dt

            def trace_error(trace):
                difference = trace - self.wall
                return (torch.linalg.vector_norm(difference, dim=1) if self.ns_flag
                        else (difference * self.normals).sum(dim=1).abs())

            scalars = torch.stack((measure.max(), measure.square().mean().sqrt(), normal_slip.abs().max(),
                                   tangent_slip.max(), work, surface_work, dissipation,
                                   (work - surface_work + dissipation).abs(), trace_error(momentum_trace).max(),
                                   trace_error(velocity_trace).max(),
                                   torch.linalg.vector_norm(grid_total - point_impulse.sum(dim=0)),
                                   torch.linalg.vector_norm(torque - point_torque)))
            parts = [force, torque, scalars]
            if wall is not None:
                parts.append(wall[2])
            parts.append((point_impulse / dt).reshape(-1))
            packed = torch.cat(parts).cpu().numpy()
            if not np.isfinite(packed).all():
                raise FloatingPointError("Nonfinite torch_resident IB result; the constraint was not applied")
            flat.index_copy_(1, self.indices, active)
        d = packed[6:18]
        diagnostics = {
            "time": float(time), "force": packed[:3].tolist(), "torque": packed[3:6].tolist(),
            "force_on_body": packed[:3].tolist(), "torque_on_body": packed[3:6].tolist(),
            "wall_slip_linf": float(d[0]), "wall_slip_rms": float(d[1]), "normal_slip_linf": float(d[2]),
            "tangential_slip_linf": float(d[3]), "solve_relative_residual": relative,
            "linear_relative_residual": relative, "linear_iterations": iterations, "wall_error_max": float(d[0]),
            "work_rate": float(d[4]), "surface_work_rate": float(d[5]), "projection_dissipation_rate": float(d[6]),
            "exact_energy_identity_error": float(d[7]), "momentum_trace_wall_error": float(d[8]),
            "velocity_trace_wall_error": float(d[9]), "force_balance_error": float(d[10]),
            "torque_balance_error": float(d[11]), "delta_partition_error": self.partition_error,
            "lagrangian_points": self.count, "active_cells": self.active_count, "matrix_nnz": self.matrix_nnz,
            "linear_solver": ("torch_resident_pcg_lu" if exact else "torch_resident_lu"),
            "density_mode": self.density_mode, "operator_builds": ib.operator_builds,
            "factorizations": ib.factorizations, "forcing_energy_convention": "preserve_internal_energy",
        }
        offset = 18
        if wall is not None:
            w = packed[18:24]
            diagnostics["wall_model"] = {"u_tau_mean": float(w[0]), "u_tau_max": float(w[1]),
                                         "tau_w_mean": float(w[2]), "probe_yplus_mean": float(w[3]),
                                         "probe_yplus_min": float(w[4]), "probe_speed_mean": float(w[5]),
                                         "height": self.wall_model.height}
            offset = 24
        point_force = packed[offset:].reshape(self.count, 3)
        return diagnostics, point_force


__all__ = ["TorchResidentIB"]
