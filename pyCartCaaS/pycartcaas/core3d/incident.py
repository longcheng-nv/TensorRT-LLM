"""Inviscid incident plane waves for the sponge or Euler side PML.

The prescribed reference is the mean flow plus time-harmonic primitive plane waves,

    (rho, u, v, w, p)(x, t) = mean + Re sum_j a_j exp(i (omega_j t - k_j . x)),

The Euler PML selects each wave's incident face by its normal group velocity, updates the reference flux
and auxiliary sources at each SSPRK stage, and imposes the wave on that terminal rim. A sponge uses the
reference as its relaxation target. The wave amplitudes solve the small-disturbance Euler equations about
the uniform stream. Their sum is converted to conservative variables before evaluating nonlinear fluxes.
"""
from __future__ import annotations

import cmath
import math

import numpy as np


from ..plane_waves import acoustic_wave, vortical_gust


class PlaneWaveIncidence:
    """Stage-dependent prescribed field on the absorbing faces of ``solver``.

    waves: sequence of (omega, k (3,), a (5,) complex primitive amplitudes (rho', u', v', w', p')).
    """

    def __init__(self, solver, waves):
        self.solver = solver
        state, config = solver.state, solver.config
        self.gamma = float(config.gamma)
        self.waves = [(float(o), np.asarray(k, dtype=np.float64), np.asarray(a, dtype=np.complex128))
                      for o, k, a in waves]
        if not self.waves:
            raise ValueError("PlaneWaveIncidence needs at least one wave")
        for omega, k, a in self.waves:
            if k.shape != (3,) or a.shape != (5,):
                raise ValueError("each wave needs a 3-vector wavevector and five primitive amplitudes")
            if not math.isfinite(omega) or not np.isfinite(k).all() or not np.isfinite(a).all():
                raise ValueError("Incident frequencies, wavevectors and amplitudes must be finite")
        self.mean = (1.0, tuple(float(v) for v in config.velocity), 1.0 / self.gamma)
        self._time = None
        self._device_cache = None
        self._undriven_values = None
        self.faces = {}
        if solver.pml_coefficients is not None:
            from .pml import side_axis
            axis = side_axis(config)
            if axis is None:
                raise ValueError("Incident side PML needs one open axis and two periodic axes")
            groups = {True: [], False: []}
            for wave in self.waves:
                omega, k, a = wave
                group = config.velocity[axis]
                if a[4] != 0:
                    intrinsic = omega - np.dot(config.velocity, k)
                    if intrinsic == 0:
                        raise ValueError("An incident acoustic mode needs a nonzero intrinsic frequency")
                    group += k[axis] / intrinsic  # c0 = 1
                if abs(group) <= 1.e-12:
                    raise ValueError("A grazing mode carries no incident flux through the open axis")
                groups[group > 0].append(wave)
            for low, modes in groups.items():
                if modes:
                    face = IncidentPMLFace(solver, axis, low, modes)
                    if face.present:
                        self.faces[low] = face
            return
        # the region the reference acts on: sponge > 0 or within three cells of a nonperiodic face
        shape = tuple(state.q.shape[1:])
        layout = getattr(solver, 'layout', None)
        mask = np.zeros(shape, dtype=bool)
        if config.boundary_condition == 'sponge':
            sponge = solver.sponge if layout is None else solver.sponge[layout.owned_slice]
            mask |= np.asarray(state.backend.to_numpy(sponge)) > 0
        for axis, (n, name) in enumerate(zip((config.nx, config.ny, config.nz), ("x", "y", "z"))):
            if name in config.periodic_axes:
                continue
            index = [slice(None)] * 3
            start = layout.z_start if axis == 2 and layout is not None else 0
            index[2 - axis] = slice(0, max(0, 3-start))
            mask[tuple(index)] = True
            index[2 - axis] = slice(max(0, n-3-start), None)
            mask[tuple(index)] = True
        self.flat = np.flatnonzero(mask.reshape(-1))
        z, y, x = np.unravel_index(self.flat, shape)
        coords = [np.asarray(a, dtype=np.float64) for a in (state.x, state.y, state.z)]
        self.points = np.stack((coords[0][x], coords[1][y], coords[2][z]))

    # ------------------------------------------------------------------ evaluation
    def _phases(self, points, like):
        """exp(-i k . x) per wave on ``points`` (3, n), on the backend of ``like``."""
        out = []
        for _, k, _ in self.waves:
            phase = np.exp(-1j * (k[0] * points[0] + k[1] * points[1] + k[2] * points[2]))
            out.append(_as_backend(phase, like))
        return out

    def primitive(self, time, phases, like):
        """(rho, (u, v, w), p) of mean + waves at the points of ``phases``."""
        rho0, velocity0, p0 = self.mean
        comps = [None] * 5
        for (omega, _, a), phase in zip(self.waves, phases):
            e = phase * cmath.exp(1j * omega * time)
            for c in range(5):
                if a[c] == 0:
                    continue
                term = (e * complex(a[c])).real
                comps[c] = term if comps[c] is None else comps[c] + term
        base = phases[0].real * 0 if phases else None
        means = (rho0,) + velocity0 + (p0,)
        values = [means[c] + (base if comps[c] is None else comps[c]) for c in range(5)]
        return values[0], values[1:4], values[4]

    def conservative_at(self, time, points, like):
        from .state import conservative
        rho, velocity, p = self.primitive(time, self._phases(points, like), like)
        backend = self.solver.state.backend
        return conservative(rho, _stack(velocity, like), p, self.gamma, backend)

    def full_field(self, time):
        """Conservative mean + waves on the whole grid (e.g. the initial condition)."""
        state = self.solver.state
        z, y, x = np.meshgrid(*(np.asarray(a, dtype=np.float64) for a in (state.z, state.y, state.x)), indexing="ij")
        q = self.conservative_at(time, np.stack((x.ravel(), y.ravel(), z.ravel())), state.q)
        return q.reshape(tuple(state.q.shape))

    def wave_data(self):
        """Portable representation for restart, including complex amplitudes."""
        return [[w, k.tolist(), a.real.tolist(), a.imag.tolist()] for w, k, a in self.waves]

    @classmethod
    def restore(cls, solver, data):
        return cls(solver, [(w, k, np.asarray(re) + 1j*np.asarray(im)) for w, k, re, im in data])

    def release(self):
        """Restore serial sponge targets and allow this mode to bind again at the same time."""
        if self._undriven_values is not None:
            flat, index, values = self._undriven_values
            flat[:, index] = values
            self._undriven_values = None
        self._time = None

    def update(self, reference, time):
        """Refresh the incident PML sources or the sponge target at this stage time."""
        time = float(time)
        if self._time == time:
            return
        if self.solver.pml_coefficients is not None:
            for face in self.faces.values():
                face.update(time)
            self._time = time
            return
        key = str(getattr(reference, "device", "cpu"))
        if self._device_cache is None or self._device_cache[0] != key:
            phases = self._phases(self.points, reference)
            index = _as_backend(self.flat, reference, integer=True)
            self._device_cache = (key, phases, index)
        _, phases, index = self._device_cache
        rho, velocity, p = self.primitive(time, phases, reference)
        from .state import conservative
        q = conservative(rho, _stack(velocity, reference), p, self.gamma, self.solver.state.backend)
        flat = reference.reshape(5, -1)
        if self._undriven_values is None and not hasattr(self.solver, "layout"):
            # The serial sponge closes over this exact tensor. Save only the entries we overwrite.
            self._undriven_values = (flat, index, flat[:, index])
        if type(reference).__module__.startswith("torch"):
            flat.index_copy_(1, index, q)
        else:
            flat[:, index] = q
        self._time = time


class IncidentPMLFace:
    """Appendix E in scattered auxiliary variables. All fluxes here are Euler fluxes."""

    def __init__(self, solver, axis, low, modes):
        from .pml import _axis_index
        state, cfg = solver.state, solver.config
        self.axis, self.gamma = axis, cfg.gamma
        size = (cfg.nx, cfg.ny, cfg.nz)[axis]
        start = solver.layout.z_start if axis == 2 and hasattr(solver, 'layout') else 0
        stop = start + state.q.shape[-1-axis]
        width = cfg.absorbing_cells
        lo, hi = (0, width) if low else (size-width, size)
        lo, hi = max(lo, start), min(hi, stop)
        self.present = lo < hi
        if not self.present:
            return
        self.index = _axis_index(axis, lo-start, hi-start)
        rim_lo, rim_hi = (lo, min(hi, 3)) if low else (max(lo, size-3), hi)
        self.rim = _axis_index(axis, rim_lo-lo, rim_hi-lo) if rim_hi > rim_lo else None
        from .mesh import mesh_axes
        from .numerics import DRP
        coords = list(getattr(solver, 'global_axes', (state.x, state.y, state.z)))
        starts = [0, 0, solver.layout.z_start if hasattr(solver, 'layout') else 0]
        stops = [a+n for a,n in zip(starts, reversed(state.q.shape[1:]))]
        starts[axis], stops[axis] = lo, hi
        core = []
        self.spacing = []
        self.varying = [any(k[j] != 0 for _,k,_ in modes) for j in range(3)]
        mesh = mesh_axes(cfg)
        for j, (first, last) in enumerate(zip(starts, stops)):
            # Sample the known analytic wave through the stencil on both sides
            # of the PML interface. This avoids differentiating a truncated wave.
            count = len(coords[j])
            halo = len(DRP) if self.varying[j] and last-first < count else 0
            indices = np.arange(first-halo, last+halo)
            indices = indices % count if "xyz"[j] in cfg.periodic_axes else np.clip(indices, 0, count-1)
            coords[j] = np.asarray(coords[j])[indices]
            core.append(slice(halo, halo+last-first))
            spacing = cfg.spacing[j]
            if mesh is not None:
                shape = [1,1,1]
                shape[2-j] = -1
                spacing = _as_backend((spacing*mesh[j].metric[indices]).reshape(shape), state.q)
            self.spacing.append(spacing)
        self.core = (slice(None), *reversed(core))
        z, y, x = np.meshgrid(*coords[::-1], indexing='ij', sparse=True)
        self.shape = (len(coords[2]), len(coords[1]), len(coords[0]))
        k = np.array([w[1] for w in modes])
        omega = np.array([w[0] for w in modes])
        amp = np.stack([w[2] for w in modes])
        # Rows give the primitive fluctuation and its analytic time derivative.
        multipliers = np.vstack((np.ones(len(modes)), 1j*omega))
        coef = (multipliers[:, :, None] * amp).transpose(0, 2, 1).reshape(10, -1)
        self.basis = _as_backend(np.concatenate((coef.real, -coef.imag), axis=1), state.q)
        phase = np.stack([np.exp(-1j*(kx*x + ky*y + kz*z)).ravel() for kx, ky, kz in k])
        self.phase = _as_backend(phase, state.q)
        self.omega = _as_backend(omega[:, None], state.q)
        self.mean = _as_backend(np.array([1., *cfg.velocity, 1./cfg.gamma])[:, None, None, None], state.q)
        self.torch = state.backend.is_torch
        from .pml import _reference_flux
        self.mean_flux = _reference_flux(cfg, solver.pml_coefficients, axis)

    def update(self, time):
        if self.torch:
            import torch
            phase = torch.exp(1j*time*self.omega) * self.phase
            parts = torch.cat((phase.real, phase.imag))
        else:
            phase = np.exp(1j*time*self.omega) * self.phase
            parts = np.concatenate((phase.real, phase.imag))
        fields = (self.basis @ parts).reshape((2, 5) + self.shape)
        primitive = self.mean + fields[0]
        rho, u, p = primitive[0], primitive[1:4], primitive[4]
        kinetic = .5*(u*u).sum(axis=0)
        momentum = rho*u
        energy = p/(self.gamma-1) + rho*kinetic
        self.q = _stack((rho, *momentum, energy), rho)[self.core]
        dr, du, dp = fields[1,0], fields[1,1:4], fields[1,4]
        dm = dr*u + rho*du
        de = dp/(self.gamma-1) + kinetic*dr + (momentum*du).sum(axis=0)
        residual = _stack((dr, *dm, de), rho)[self.core]
        from .numerics import derivative
        for j in range(3):
            if j != self.axis and not self.varying[j]:
                continue
            flux_m = momentum*u[j]
            flux_m[j] += p
            flux = _stack((momentum[j], *flux_m, (energy+p)*u[j]), rho)
            gradient = derivative(flux, self.spacing[j], -1-j)[self.core] if self.varying[j] else 0.
            residual += gradient
            if j == self.axis:
                self.normal_derivative = gradient
                self.flux_difference = flux[self.core] - self.mean_flux
        self.residual = residual

    def sources(self, sigma, beta):
        correction = (beta*sigma)*self.flux_difference
        return self.residual + correction, self.normal_derivative + correction

    def impose_rim(self, q):
        if self.rim is not None:
            q[self.index][self.rim] = self.q[self.rim]


def _as_backend(array, like, integer=False):
    if type(like).__module__.startswith("torch"):
        import torch
        dtype = torch.long if integer else (torch.complex128 if np.iscomplexobj(array) else torch.float64)
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=like.device)
    return np.asarray(array)


def _stack(values, like):
    if type(like).__module__.startswith("torch"):
        import torch
        return torch.stack(list(values))
    return np.stack(list(values))


__all__ = ["PlaneWaveIncidence", "vortical_gust", "acoustic_wave"]
