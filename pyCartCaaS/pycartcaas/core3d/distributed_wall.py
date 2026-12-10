"""Spalding wall stress on owned z slabs, followed by the normal IB projection."""
from collections import OrderedDict
from dataclasses import dataclass
import math
import os

import numpy as np
import torch
import torch.distributed as dist

from .ib import _SUPPORT
from .ib_geometry_prefetch import owned_delta_stencil, owned_marker_rows


@dataclass
class SlabStencil:
    rows: torch.Tensor
    indices: tuple
    weights: torch.Tensor
    coordinates: torch.Tensor | None


def _as_sparse(matrix, device):
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr, device=device),
                                   torch.as_tensor(matrix.indices, device=device),
                                   torch.as_tensor(matrix.data, device=device),
                                   size=matrix.shape, device=device)


def _slab_stencil(points, boundary, spacing, device, *, spread):
    """Keep only the interpolation columns belonging to this rank, including seams."""
    axes = boundary.axes
    start, stop = boundary.owned_z_start, boundary.owned_z_stop
    if device.type == 'cuda' and boundary.gpu_projection and not boundary.periodic_axes:
        import cupy as cp
        from .ib_pose_gpu import axis_part
        from .ib_stencil_gpu import compact_stencil, coordinates
        flag = boundary.distribution_flag
        rows = owned_marker_rows(points, axes[2], flag, (), boundary.local_spacing, start, stop,
                                 z_spacing=spacing[2])
        if not len(rows):
            return None
        with cp.cuda.Device(device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
            if flag == 3 and boundary.local_spacing is not None and os.environ.get('PCC_WALL_DEVICE_WEIGHTS') == '1':
                from .ib_axis_device import wall_axis_part
                part = wall_axis_part(cp, points[rows], axes, boundary.local_spacing)
            else:
                part = axis_part(points[rows], axes, np.ones(len(rows)), flag, local_spacing=boundary.local_spacing)
                # Check the original unit-sum kernel before restricting columns to this slab.
                sums = np.prod([axis.sum(1) for axis in part['weights']], axis=0)
                if np.max(np.abs(sums - 1)) > 1e-10:
                    raise ValueError('Wall delta interpolation does not preserve a constant')
            compact = compact_stencil(cp, part, (start, stop))
            if compact is not None:
                matrix, active = compact
                if not active.size:
                    return None
                coords = torch.from_dlpack(coordinates(cp, active, part)) if spread else None
                matrix = matrix.T.tocsr() if spread else matrix
                weights = torch.sparse_csr_tensor(torch.from_dlpack(matrix.indptr), torch.from_dlpack(matrix.indices),
                                                  torch.from_dlpack(matrix.data), size=matrix.shape, device=device)
                zy, x = cp.divmod(active, len(axes[0]))
                z, y = cp.divmod(zy, len(axes[1]))
                indices = tuple(torch.from_dlpack(v) for v in (z-start, y, x))
                return SlabStencil(torch.as_tensor(rows, device=device), indices, weights, coords)
    slab = owned_delta_stencil(points, axes, boundary.distribution_flag, boundary.periodic_axes,
                              boundary.local_spacing, start, stop, z_spacing=spacing[2])
    if slab is None:
        return None
    rows, active, matrix, coordinates = slab
    nx, ny = len(axes[0]), len(axes[1])
    indices = (active // (ny * nx) - start, active // nx % ny, active % nx)
    return SlabStencil(torch.as_tensor(rows, dtype=torch.long, device=device),
                       tuple(torch.as_tensor(v, dtype=torch.long, device=device) for v in indices),
                       _as_sparse(matrix.T if spread else matrix, device),
                       torch.as_tensor(coordinates, device=device))


class DistributedWallModelBoundary:
    """Exchange five interpolated marker primitives and deposit shear only on owned cells.

    The supplied boundary imposes no penetration. The volume solver remains viscous.
    The explicit tangential source uses the same RK factors as the single-domain IB.
    """

    def __init__(self, normal_boundary, wall_model):
        self._members = getattr(normal_boundary, 'groups', [normal_boundary])
        self._layout = self._members[0]
        if any(member.ns_flag for member in self._members) or wall_model.config.ns_flag != 1:
            raise ValueError('Distributed WMLES requires a normal projection and a viscous flow')
        self.normal = normal_boundary
        self.wall_model = wall_model
        self._poses = OrderedDict()
        self._spacing = self._layout.local_spacing or tuple(float(a[1]-a[0]) for a in self._layout.axes)
        self._volume = math.prod(self._spacing)
        self._areas = (self._layout.areas if len(self._members) == 1
                       else np.concatenate([member.areas for member in self._members]))
        self.last_diagnostics = {}
        self._shear_force = None

    def __getattr__(self, key):
        return getattr(self.normal, key)

    @property
    def _section_timer(self):
        return getattr(self.normal, '_section_timer', None)

    @_section_timer.setter
    def _section_timer(self, value):
        self.normal._section_timer = value

    def _pose(self, time, device):
        data = self._layout
        key = (time if self.normal.moving else 0., device)
        if key not in self._poses:
            if len(self._poses) == 2:
                self._poses.popitem(last=False)
            points, normals, velocity = self.normal.geometry(time)
            # Match the serial IB support in its local uniform Cartesian plateau.
            width = (_SUPPORT[data.distribution_flag] * (np.abs(normals) @ np.asarray(self._spacing)))[:, None]
            if data.local_spacing is None:
                width = _SUPPORT[data.distribution_flag] * max(self._spacing)
            probe = _slab_stencil(self.wall_model.probe_points(points, normals), data,
                                  self._spacing, device, spread=False)
            stress = _slab_stencil(self.wall_model.stress_points(points, normals, width), data,
                                   self._spacing, device, spread=True)
            self._poses[key] = (probe, stress, points, torch.as_tensor(normals, device=device),
                                torch.as_tensor(velocity, device=device), torch.as_tensor(self._areas, device=device))
        self._poses.move_to_end(key)
        return self._poses[key]

    def _sum(self, tensor):
        if self._layout._distributed:
            dist.all_reduce(tensor, group=self._layout.process_group)

    def _body_loads(self, impulse, points, dt, time):
        if self.normal is self._layout:
            return self.normal.body_loads(impulse, points, dt, time)
        forces = np.empty((len(self.normal.body_names), 3))
        torques = np.empty_like(forces)
        start = 0
        for member, indices in zip(self._members, self.normal.body_indices):
            stop = start + len(member.areas)
            forces[indices], torques[indices] = member.body_loads(impulse[start:stop], points[start:stop], dt, time)
            start = stop
        return forces, torques

    def apply(self, q, dt, time, source_weight=1.0):
        start_error = ''
        if not isinstance(q, torch.Tensor) or q.dtype != torch.float64:
            start_error = 'Distributed wall stress expects an owned FP64 Torch state'
        elif not math.isfinite(dt) or dt <= 0 or not math.isfinite(source_weight) or source_weight < 0:
            start_error = 'Invalid wall-stress time increment'
        self._layout._sync_error(start_error, 'wall-model input')
        error = ''
        try:
            probe, stress, points, normals, wall_velocity, areas = self._pose(time, q.device)
            sampled = q.new_zeros((len(points), 5))
            if probe is not None:
                active = q[(slice(None),) + probe.indices].T
                rho = active[:, 0]
                velocity = active[:, 1:4] / rho[:, None]
                pressure = (self.wall_model.config.gamma-1) * (active[:, 4] - .5*(active[:, 1:4]*velocity).sum(1))
                if not bool((torch.isfinite(active).all() & (rho > 0).all() & (pressure > 0).all()).item()):
                    raise FloatingPointError('Invalid fluid state at a wall-model probe')
                temperature = self.wall_model.config.gamma * pressure / rho
                primitive = torch.cat([rho[:, None], velocity, temperature[:, None]], dim=1)
                sampled[probe.rows] = torch.sparse.mm(probe.weights, primitive)
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            error = str(exc)
        self._layout._sync_error(error, 'wall-model probe')
        self._sum(sampled)
        original = None
        error = ''
        try:
            tau, tangent, u_tau, yplus, speed = self.wall_model.wall_stress_torch(
                sampled[:, 0], sampled[:, 1:4], sampled[:, 4], normals, wall_velocity)
            if not bool(torch.isfinite(tau).all()) or not bool((sampled[:, 0] > 0).all()):
                raise FloatingPointError('Invalid interpolated wall-model state')
            impulse = -(tau * areas * (dt * source_weight))[:, None] * tangent
            center = self._layout.rotation_center + self._layout.translation_velocity * time
            balance = q.new_zeros(7)
            if stress is not None:
                grid = torch.sparse.mm(stress.weights, impulse[stress.rows])
                indices = (slice(None),) + stress.indices
                original = q[indices]
                active = original.clone()
                momentum = active[1:4].T
                delta = grid / self._volume
                energy = ((momentum + .5*delta) * delta).sum(1) / active[0]
                active[4].add_(energy)
                active[1:4].add_(delta.T)
                q[indices] = active
                balance[:3] = grid.sum(0)
                arm = stress.coordinates - torch.as_tensor(center, device=q.device)
                balance[3:6] = torch.linalg.cross(arm, grid).sum(0)
                balance[6] = energy.sum() * self._volume
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as exc:
            error = str(exc)
        try:
            self._layout._sync_error(error, 'wall-model stress spreading')
            self._sum(balance)
            diagnostic = dict(self.normal.apply(q, dt, time))
        except Exception:
            if original is not None:
                q[indices] = original
            raise
        # As in the single-domain implementation the total torque is about the
        # Eulerian deposition points; individual bodies use their own marker centres.
        grid = balance.cpu().numpy()
        marker_impulse = impulse.cpu().numpy()
        self._shear_force = marker_impulse / dt
        force = (np.asarray(diagnostic['force']) - grid[:3] / dt).tolist()
        torque = (np.asarray(diagnostic['torque']) - grid[3:6] / dt).tolist()
        diagnostic.update(force=force, force_on_body=force, torque=torque, torque_on_body=torque)
        if self._layout.body_groups is not None:
            forces, torques = self._body_loads(marker_impulse, points, dt, time)
            diagnostic['body_force'] = (np.asarray(diagnostic['body_force']) + forces).tolist()
            diagnostic['body_torque'] = (np.asarray(diagnostic['body_torque']) + torques).tolist()
        stats = torch.stack([u_tau.mean(), u_tau.max(), tau.mean(), yplus.mean(), yplus.min(), speed.mean()])
        names = ('u_tau_mean', 'u_tau_max', 'tau_w_mean', 'probe_yplus_mean', 'probe_yplus_min', 'probe_speed_mean')
        diagnostic['wall_model'] = dict(zip(names, stats.tolist()), height=self.wall_model.height,
            shear_force_on_body=(-grid[:3] / dt).tolist(),
            shear_torque_on_body=(-grid[3:6] / dt).tolist(), shear_grid_work_rate=grid[6] / dt,
            force_balance_error=float(np.linalg.norm(grid[:3] - marker_impulse.sum(axis=0))))
        self.last_diagnostics = diagnostic
        return diagnostic

    @property
    def last_point_force(self):
        normal_force = self.normal.last_point_force
        return normal_force if self._shear_force is None else normal_force + self._shear_force

    @property
    def last_point_force_density(self):
        volumes = (self._layout.operators.surface_volumes if len(self._members) == 1 else
                   np.concatenate([member.operators.surface_volumes for member in self._members]))
        return self.last_point_force / volumes[:, None]

    def diagnostics(self):
        return dict(self.last_diagnostics)

    def close(self):
        self._poses.clear()
        self.normal.close()
