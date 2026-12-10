"""Equilibrium wall model for wall-modelled LES (WMLES) at immersed-boundary walls (opt-in, docs/LES_3D.md).

The wall-stress formulation: the immersed boundary keeps only the no-penetration constraint (normal velocity of the
wall), and the wall shear stress predicted by an equilibrium law of the wall from the LES velocity sampled at a
distance ``height`` from the wall is applied as an explicit tangential momentum flux

    F_k = -tau_w t_k dS_k,    tau_w = rho_p u_tau^2,    t_k = u_t / |u_t|,

where u_t is the tangential velocity relative to the wall at the probe point X_k + height n_k and u_tau solves
Spalding's law (Spalding 1961), valid from the viscous sublayer through the log layer:

    y+ = u+ + exp(-kappa B) [exp(kappa u+) - 1 - kappa u+ - (kappa u+)^2 / 2 - (kappa u+)^3 / 6],
    u+ = |u_t| / u_tau,  y+ = height u_tau / nu_p.

The flux enters the fluid through a delta function centred ``stress_offset`` inside the fluid (default: the delta
support half-width), so that a thin or zero-thickness wall gives it to its fluid side only.
"""
from __future__ import annotations

import math

import numpy as np


class EquilibriumWallModel:
    """Spalding-law wall stress for IB walls.

    height:        distance of the velocity probe from the wall (physical units; typically 2-4 cells).
    stress_offset: distance of the stress-spreading point from the wall (None: the delta support half-width).
    kappa, b:      von Karman constant and log-law intercept (0.41, 5.2).
    config:        the case config (gamma and the viscosity law of the fluid at the probe).
    """

    def __init__(self, config, height, *, stress_offset=None, kappa=0.41, b=5.2, max_iterations=60, tolerance=1e-12):
        if not (math.isfinite(height) and height > 0):
            raise ValueError('wall-model height must be positive')
        if stress_offset is not None and not (math.isfinite(stress_offset) and stress_offset >= 0):
            raise ValueError('stress_offset must be non-negative')
        if not (kappa > 0 and math.isfinite(b)):
            raise ValueError('kappa must be positive and B finite')
        self.config = config
        self.height = float(height)
        self.stress_offset = None if stress_offset is None else float(stress_offset)
        self.kappa = float(kappa)
        self.b = float(b)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)

    # -------------------------------------------------------------------- law of the wall
    def yplus(self, uplus):
        """Spalding's y+(u+)."""
        k = self.kappa
        ku = k * uplus
        return uplus + math.exp(-k * self.b) * (np.exp(ku) - 1.0 - ku - ku * ku / 2.0 - ku ** 3 / 6.0)

    def _dyplus(self, uplus):
        k = self.kappa
        ku = k * uplus
        return 1.0 + math.exp(-k * self.b) * k * (np.exp(ku) - 1.0 - ku - ku * ku / 2.0)

    def _initial_uplus(self, re, xp):
        """Newton start: the smaller of the laminar u+ = sqrt(Re_h) and three fixed-point steps of the log law
        u+ = ln(Re_h / u+) / kappa + B from u+ = 20 (clamped to >= 1); from it 5 Newton steps reach round-off for
        Re_h in [1e-6, 1e10]."""
        u = re * 0 + 20.0
        tiny = 1e-300
        for _ in range(3):
            u = xp.maximum(xp.log(xp.maximum(re, tiny) / u) / self.kappa + self.b, 1.0 + 0 * u)
        return xp.minimum(xp.sqrt(xp.maximum(re, 0 * re)), u)

    def uplus(self, reynolds):
        """u+ with u+ y+(u+) = Re_h = U h / nu (vectorised damped Newton to the tolerance; G is increasing)."""
        re = np.asarray(reynolds, dtype=np.float64)
        u = self._initial_uplus(re, np)
        for _ in range(self.max_iterations):
            y = self.yplus(u)
            g = u * y - re
            dg = y + u * self._dyplus(u)
            step = g / np.where(dg > 0, dg, 1.0)       # (Re_h = 0: u+ = 0, g = dg = 0)
            u_new = np.maximum(u - step, 0.5 * u)
            if np.all(np.abs(u_new - u) <= self.tolerance * np.maximum(u_new, 1.0)):
                u = u_new
                break
            u = u_new
        return u

    def uplus_torch(self, reynolds, iterations=8):
        """Torch u+(Re_h): the same Newton map as ``uplus`` with a fixed number of steps (no host sync)."""
        import torch
        re = reynolds.clamp_min(0.0)
        u = self._initial_uplus(re, _TorchOps)
        k = self.kappa
        e = math.exp(-k * self.b)
        for _ in range(iterations):
            ku = k * u
            ex = torch.exp(ku)
            y = u + e * (ex - 1.0 - ku - ku * ku / 2.0 - ku ** 3 / 6.0)
            dy = 1.0 + e * k * (ex - 1.0 - ku - ku * ku / 2.0)
            g = u * y - re
            dg = y + u * dy
            step = g / torch.where(dg > 0, dg, torch.ones_like(dg))
            u = torch.maximum(u - step, 0.5 * u)
        return u

    def wall_stress_torch(self, rho_p, velocity_p, temperature_p, normals, wall_velocity, iterations=8):
        """Torch ``wall_stress`` on the device: (tau_w, tangent, u_tau, y+ of the probe, tangential speed)."""
        import torch
        from .numerics import viscosity
        relative = velocity_p - wall_velocity
        normal_part = (relative * normals).sum(dim=1)
        tangential = relative - normal_part[:, None] * normals
        speed = torch.linalg.vector_norm(tangential, dim=1)
        mu = viscosity(temperature_p, self.config)
        nu = mu / rho_p
        uplus = self.uplus_torch(speed * self.height / nu, iterations)
        positive = speed > 0
        u_tau = torch.where(positive, speed / torch.where(uplus > 0, uplus, torch.ones_like(uplus)),
                            torch.zeros_like(speed))
        tau = rho_p * u_tau * u_tau
        tangent = torch.where(positive[:, None], tangential / torch.where(positive, speed,
                                                                           torch.ones_like(speed))[:, None],
                              torch.zeros_like(tangential))
        yplus = self.height * u_tau / nu
        return tau, tangent, u_tau, yplus, speed

    def friction_velocity(self, speed, nu):
        """u_tau from the tangential speed at the probe and the kinematic viscosity there (0 where speed = 0)."""
        speed = np.asarray(speed, dtype=np.float64)
        nu = np.asarray(nu, dtype=np.float64)
        re = speed * self.height / nu
        uplus = self.uplus(re)
        with np.errstate(divide='ignore', invalid='ignore'):
            u_tau = np.where(speed > 0, speed / np.where(uplus > 0, uplus, 1.0), 0.0)
        return u_tau

    # -------------------------------------------------------------------- IB coupling
    def probe_points(self, points, normals):
        return points + self.height * normals

    def stress_points(self, points, normals, support_half_width):
        offset = support_half_width if self.stress_offset is None else self.stress_offset
        return points + offset * normals

    def wall_stress(self, rho_p, velocity_p, temperature_p, normals, wall_velocity):
        """(tau_w, tangent, u_tau, y+ of the probe) per marker.

        rho_p, temperature_p: (M,); velocity_p, normals, wall_velocity: (M, 3)."""
        from .numerics import viscosity
        relative = velocity_p - wall_velocity
        normal_part = np.einsum('ij,ij->i', relative, normals)
        tangential = relative - normal_part[:, None] * normals
        speed = np.linalg.norm(tangential, axis=1)
        mu = np.asarray(viscosity(np.asarray(temperature_p, dtype=np.float64), self.config), dtype=np.float64)
        nu = mu / rho_p
        u_tau = self.friction_velocity(speed, nu)
        tau = rho_p * u_tau * u_tau
        with np.errstate(divide='ignore', invalid='ignore'):
            tangent = np.where(speed[:, None] > 0, tangential / np.where(speed > 0, speed, 1.0)[:, None], 0.0)
        yplus = self.height * u_tau / nu
        return tau, tangent, u_tau, yplus


class _TorchOps:
    """The three array functions of _initial_uplus for Torch tensors."""
    @staticmethod
    def maximum(a, b):
        import torch
        return torch.maximum(a, b) if isinstance(b, torch.Tensor) else torch.clamp_min(a, b)

    @staticmethod
    def minimum(a, b):
        import torch
        return torch.minimum(a, b)

    @staticmethod
    def log(a):
        import torch
        return torch.log(a)

    @staticmethod
    def sqrt(a):
        import torch
        return torch.sqrt(a)


__all__ = ['EquilibriumWallModel']


def geometry_prefetch_is_pure(wall):
    """Whether the native wall material targets and current observer permit early geometry work."""
    model = wall.wall_model
    observer = getattr(wall, "stage_scalar_observer", None)
    return (
        type(model) is EquilibriumWallModel
        and getattr(model.probe_points, "__func__", None) is EquilibriumWallModel.probe_points
        and getattr(model.stress_points, "__func__", None) is EquilibriumWallModel.stress_points
        and (observer is None or getattr(observer, "reads_only_stage_scalars", False))
    )
