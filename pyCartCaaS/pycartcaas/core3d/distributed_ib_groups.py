"""Immersed-boundary groups with separate root ranks (concurrent influence solves).

Markers whose delta supports can never share a cell form independent influence systems: the
influence matrix of the whole surface is block diagonal over such groups, and their momentum
corrections touch disjoint cells. ``GroupedImmersedBoundary3D`` gives every group its own
``DistributedImmersedBoundary3D`` with its own root rank (by default the rank owning most of the
group's swept support band, e.g. one rank per rotor row) and runs every group's local first
phase (validation, pose, the root's early projection) before any group's collective phase, so the
roots can build concurrently on different GPUs. A root owning all of its support can also
solve during this first phase. Multi-slab normal GPU groups gather all predictor states before
solving independently on their roots and broadcasting in group order.

The corrected state equals the single-root projection of the whole surface up to the influence
solve tolerance (block-diagonal system, every block solved to the same tolerance). The merged
diagnostics keep the keys and meaning of one boundary: total force, total torque about the first
group's reference centre, per-body loads in global body order, summed work rates, the worst wall
error and residual, plus a per-group summary ``ib_groups``.
"""
from __future__ import annotations

import math

import numpy as np

_SUM = ("work_rate", "surface_work_rate", "projection_dissipation_rate", "lagrangian_points", "active_cells",
        "matrix_nnz", "compact_exchange_peak_bytes", "force_balance_error", "torque_balance_error")
_MAX = ("wall_slip_linf", "normal_slip_linf", "tangential_slip_linf", "solve_relative_residual",
        "linear_relative_residual", "wall_error_max", "momentum_trace_wall_error", "velocity_trace_wall_error",
        "delta_partition_error", "linear_iterations")


class GroupedImmersedBoundary3D:
    """Several ``DistributedImmersedBoundary3D`` groups applied as one boundary (see module doc).

    ``groups`` must use the same process group and z decomposition; ``body_indices[g]`` lists the
    global body index of every body of group g (in that group's body order).
    """

    def __init__(self, groups, body_indices):
        if not groups or len(groups) != len(body_indices):
            raise ValueError("one body-index list per group is required")
        self.groups = list(groups)
        self.body_indices = [list(map(int, b)) for b in body_indices]
        flat = sorted(i for b in self.body_indices for i in b)
        if flat != list(range(len(flat))):
            raise ValueError("every body must belong to exactly one group")
        names = [None] * len(flat)
        for group, indices in zip(self.groups, self.body_indices):
            for name, index in zip(group.body_names or (), indices):
                names[index] = name
        self.body_names = tuple(names)
        self.root = [group.root for group in self.groups]
        self.moving = any(group.moving for group in self.groups)
        self.last_diagnostics = {}

    # ----- solver interface ---------------------------------------------------------------
    @property
    def _support_read_hook(self):
        return getattr(self.groups[0], "_support_read_hook", None)

    @_support_read_hook.setter
    def _support_read_hook(self, value):
        for group in self.groups:
            group._support_read_hook = value

    def support_clear_of_faces(self, layout, periodic_axes=()):
        return all(group.support_clear_of_faces(layout, periodic_axes) for group in self.groups)

    def maximum_wall_speed(self, time=0.):
        return max(group.maximum_wall_speed(time) for group in self.groups)

    def geometry(self, time):
        if len(self.groups) == 1:
            return self.groups[0].geometry(time)
        poses = [group.geometry(time) for group in self.groups]
        return tuple(np.concatenate(parts) for parts in zip(*poses))

    def prepare_step(self, time, dt):
        for group in self.groups:
            group.prepare_step(time, dt)

    def close(self):
        for group in self.groups:
            group.close()

    @property
    def operator_builds(self):
        return sum(group.operator_builds for group in self.groups)

    @property
    def factorizations(self):
        return sum(group.factorizations for group in self.groups)

    @property
    def last_point_force(self):
        """Marker forces in group order (group g's markers, then group g+1's, ...)."""
        return np.concatenate([np.asarray(group.last_point_force) for group in self.groups])

    def diagnostics(self):
        return dict(self.last_diagnostics)

    def apply(self, q, dt, time):
        """Local phases of every group first (concurrent root projections), then the collective phases."""
        begun = [group.begin_apply(q, dt, time) for group in self.groups]
        timer = getattr(self, "_section_timer", None)
        if timer is not None:
            timer.replace("ib_collective")
        # A later row can reject its solve. Keep only the compact, already computed
        # updates until all rows succeed so a failed stage can be retried.
        commits = []
        if len(self.groups) > 1 and all(group.gpu_projection and not group.ns_flag for group in self.groups):
            # Gather every row first. Different roots can now solve concurrently even
            # when their blade supports cross slabs. Broadcast in the same group order.
            stages = [group.gather_group_stage(token) for group, token in zip(self.groups, begun)]
            for group, stage in zip(self.groups, stages):
                group._solve_gpu_stage(stage, dt, float(time))
            diagnostics = [group._distribute_gpu_stage(stage, dt, commits) for group, stage in zip(self.groups, stages)]
        else:
            diagnostics = [group.finish_apply(token, deferred=commits) for group, token in zip(self.groups, begun)]
        merged = self._merge(diagnostics, float(time))
        for commit in commits:
            commit()
        self.last_diagnostics = merged
        return self.last_diagnostics

    # ----- diagnostics --------------------------------------------------------------------
    def _merge(self, diagnostics, time):
        merged = dict(diagnostics[0])
        centers = [group.rotation_center + group.translation_velocity * time for group in self.groups]
        force = np.sum([np.asarray(d["force"], dtype=float) for d in diagnostics], axis=0)
        torque = np.zeros(3)
        for d, center in zip(diagnostics, centers):
            # Torque of group g about the common reference centre (that of group 0).
            torque += np.asarray(d["torque"], dtype=float) + np.cross(center - centers[0], np.asarray(d["force"], dtype=float))
        merged.update(force=force.tolist(), torque=torque.tolist(), force_on_body=force.tolist(), torque_on_body=torque.tolist())
        for key in _SUM:
            if all(key in d for d in diagnostics):
                merged[key] = sum(d[key] for d in diagnostics)
        for key in _MAX:
            if all(key in d for d in diagnostics):
                merged[key] = max(d[key] for d in diagnostics)
        counts = np.array([d.get("lagrangian_points", 1) for d in diagnostics], dtype=float)
        merged["wall_slip_rms"] = float(math.sqrt(sum(c * d.get("wall_slip_rms", 0.) ** 2 for c, d in zip(counts, diagnostics)) / counts.sum()))
        merged["exact_energy_identity_error"] = abs(merged["work_rate"] - merged["surface_work_rate"] + merged["projection_dissipation_rate"])
        if all("body_force" in d for d in diagnostics):
            body_force = [None] * len(self.body_names)
            body_torque = [None] * len(self.body_names)
            for d, indices in zip(diagnostics, self.body_indices):
                for f, t, index in zip(d["body_force"], d["body_torque"], indices):
                    body_force[index], body_torque[index] = f, t
            merged.update(body_names=list(self.body_names), body_force=body_force, body_torque=body_torque)
        merged["ib_groups"] = [{"root": group.root, "bodies": [self.body_names[i] for i in indices],
                                "lagrangian_points": d.get("lagrangian_points"), "linear_iterations": d.get("linear_iterations"),
                                "root_gpu_column_iterations": d.get("root_gpu_column_iterations"),
                                "wall_error_max": d.get("wall_error_max"), "linear_relative_residual": d.get("linear_relative_residual")}
                               for group, indices, d in zip(self.groups, self.body_indices, diagnostics)]
        merged["ib_root_layout"] = "one root per independent group"
        return merged


def per_body_groups(mesh, layouts, z_axis, spacing, distribution_flag, periodic_axes=(), *, axes=None):
    """Group the bodies of a multi-body surface by root rank.

    ``layouts`` lists every rank's owned (z_start, z_stop) cell range on the global ``z_axis``. A
    body's root is the rank owning most of its swept z band plus the delta support; bodies with the
    same root form one group. Disjoint expanded swept intervals on one axis with equal
    translation speeds certify independence for all times. For periodic axes check the
    nearest periodic image using the IB grid's period.
    Returns ``(roots, body_index_lists)``.
    """
    from .bodies import mesh_bodies, swept_box
    from .ib import _SUPPORT
    entries = mesh_bodies(mesh)
    if not entries:
        raise ValueError("per-body IB roots need a multi-body surface")
    reach = (math.ceil(_SUPPORT.get(int(distribution_flag), 3.)) + 1) * np.broadcast_to(spacing, (3,))
    z_axis = np.asarray(z_axis, dtype=float)
    periods = {}
    available_axes = (None, None, z_axis) if axes is None else axes
    for dim, (name, axis) in enumerate(zip('xyz', available_axes)):
        if name in periodic_axes:
            periods[dim] = None if axis is None else float(axis[-1] - axis[0] +
                .5 * ((axis[-1] - axis[-2]) + (axis[1] - axis[0])))
    boxes, roots = [], []
    for index, entry in enumerate(entries):
        points = (mesh.wall_points[mesh.wall_marker_ids == index] if hasattr(mesh, 'wall_marker_ids')
                  else mesh.vertices[int(entry["vertex_start"]):int(entry["vertex_stop"])])
        lo, hi = swept_box(points, entry["omega"], entry["rotation_center"])
        boxes.append((lo - reach, hi + reach))
        first, last = int(np.searchsorted(z_axis, lo[2] - reach[2])), int(np.searchsorted(z_axis, hi[2] + reach[2], side="right"))
        overlaps = [max(0, min(last, b) - max(first, a)) for a, b in layouts]
        roots.append(int(np.argmax(overlaps)))
    groups = {}
    for index, root in enumerate(roots):
        groups.setdefault(root, []).append(index)
    order = sorted(groups, key=lambda r: groups[r][0])
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            for ia in groups[a]:
                for ib in groups[b]:
                    (la, ha), (lb, hb) = boxes[ia], boxes[ib]
                    relative_static = np.equal(entries[ia]["translation_velocity"], entries[ib]["translation_velocity"])
                    separate = (ha < lb) | (hb < la)
                    for dim, length in periods.items():
                        if length is None:
                            separate[dim] = False
                            continue
                        centers = .5 * (ha[dim] + la[dim] - hb[dim] - lb[dim])
                        nearest = abs((centers + .5*length) % length - .5*length)
                        separate[dim] = nearest > .5 * (ha[dim] - la[dim] + hb[dim] - lb[dim])
                    if not np.any(relative_static & separate):
                        raise ValueError(f"bodies {entries[ia]['name']!r} and {entries[ib]['name']!r} have different IB roots "
                                         "but their swept support boxes overlap or lack a permanent separating axis; use ib_root: auto")
    return [int(r) for r in order], [groups[r] for r in order]


__all__ = ["GroupedImmersedBoundary3D", "per_body_groups"]
