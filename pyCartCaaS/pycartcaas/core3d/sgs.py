"""Explicit LES subgrid-scale eddy viscosity for the energy-stable N-S operator (opt-in).

``config.les_model`` selects the model; ``none`` (the default) leaves every operator unchanged. With a model the
preparation of the shared energy fields adds the eddy viscosity mu_t = rho nu_t to the molecular viscosity:

    mu_eff = mu + mu_t,    kappa_eff = mu_eff / ((gamma - 1) Pr)

so the viscous stresses, the heat flux and the high-order (hyper) completion of the viscous operator all use the
effective viscosity (turbulent Prandtl number Pr_t = Pr; the energy-stable operator ties kappa to mu, see
docs/LES_3D.md). Inside absorbing layers mu_t is masked exactly like mu.

Models, with the resolved velocity gradient G_ij = du_i/dx_j (the D6 gradient the preparation computes anyway),
S = (G + G^T) / 2 and the filter width Delta = (h_x h_y h_z)^(1/3) from the local (metric) cell sizes:

* ``smagorinsky`` (Smagorinsky 1963, Lilly 1967): nu_t = (C Delta)^2 |S|, |S| = sqrt(2 S:S), C = 0.17.
* ``wale`` (Nicoud & Ducros 1999): with g2 = G G and S^d = (g2 + g2^T) / 2 - tr(g2) I / 3,
  nu_t = (C Delta)^2 (S^d:S^d)^(3/2) / ((S:S)^(5/2) + (S^d:S^d)^(5/4)), C = 0.5. Vanishes in pure shear and at
  walls (y^3 behaviour), so it needs no damping function.
* ``vreman`` (Vreman 2004): alpha_ij = du_j/dx_i, beta_ij = sum_m h_m^2 alpha_mi alpha_mj,
  B = b11 b22 - b12^2 + b11 b33 - b13^2 + b22 b33 - b23^2, nu_t = C sqrt(B / (alpha:alpha)), C = 2.5 * 0.17^2.
  Uses the anisotropic cell sizes directly; vanishes in pure shear.

Every power is a product of square roots (no pow), and Delta^2 is the product of per-axis factors h^(2/3), so the
CuTe preparation (prepare_cute) evaluates the same expressions in the same order; the two implementations differ
by FMA contraction only.
"""
from __future__ import annotations

import math

import numpy as np

MODELS = ('none', 'smagorinsky', 'wale', 'vreman')
MODEL_ID = {name: index for index, name in enumerate(MODELS)}
DEFAULT_CONSTANTS = {'smagorinsky': 0.17, 'wale': 0.5, 'vreman': 2.5 * 0.17 ** 2}


def les_active(config):
    return getattr(config, 'les_model', 'none') not in (None, 'none')


def model_constant(config):
    model = config.les_model
    value = getattr(config, 'les_constant', None)
    return float(DEFAULT_CONSTANTS[model] if value is None else value)


def _xp(value):
    if type(value).__module__.startswith('torch'):
        import torch
        return torch
    return np


def _axis_spacing(config, direction, like):
    """Physical cell size along `direction`, broadcastable to a (Z, Y, X) field (a float on a uniform mesh)."""
    if getattr(config, 'mesh', None) is None:
        return float(config.spacing[direction])
    from .mesh import metric_spacing
    return metric_spacing(config, direction, like)


def width_factors(config, like):
    """(h_x^(2/3), h_y^(2/3), h_z^(2/3)) and (h_x^2, h_y^2, h_z^2): Delta^2 = product of the first triple."""
    two_thirds, squares = [], []
    for direction in range(3):
        h = _axis_spacing(config, direction, like)
        two_thirds.append(h ** (2.0 / 3.0))
        squares.append(h * h)
    return tuple(two_thirds), tuple(squares)


def _get(gradient, i, j):
    return gradient[i][j]


def kinematic_eddy_viscosity(gradient, config, like):
    """nu_t of config.les_model from G[i][j] = du_i/dx_j (nested lists or a (3, 3, ...) array)."""
    model = config.les_model
    xp = _xp(like)
    constant = model_constant(config)
    g = [[_get(gradient, i, j) for j in range(3)] for i in range(3)]
    (fx, fy, fz), (hx2, hy2, hz2) = width_factors(config, like)
    if model == 'smagorinsky':
        # 2 S:S with S = (G + G^T) / 2 written through s_ij = G_ij + G_ji (the stored strain): 2 S:S = (sum s^2) / 2.
        s00, s11, s22 = g[0][0] + g[0][0], g[1][1] + g[1][1], g[2][2] + g[2][2]
        s01, s02, s12 = g[0][1] + g[1][0], g[0][2] + g[2][0], g[1][2] + g[2][1]
        two_ss = 0.5 * ((s00 * s00 + s11 * s11) + s22 * s22 + 2.0 * ((s01 * s01 + s02 * s02) + s12 * s12))
        delta2 = (fx * fy) * fz
        return (constant * constant) * delta2 * xp.sqrt(two_ss)
    if model == 'wale':
        # S:S
        s00, s11, s22 = g[0][0], g[1][1], g[2][2]
        s01, s02, s12 = 0.5 * (g[0][1] + g[1][0]), 0.5 * (g[0][2] + g[2][0]), 0.5 * (g[1][2] + g[2][1])
        ss = (s00 * s00 + s11 * s11) + s22 * s22 + 2.0 * ((s01 * s01 + s02 * s02) + s12 * s12)
        # g2 = G G
        g2 = [[(g[i][0] * g[0][j] + g[i][1] * g[1][j]) + g[i][2] * g[2][j] for j in range(3)] for i in range(3)]
        trace = ((g2[0][0] + g2[1][1]) + g2[2][2]) / 3.0
        d00, d11, d22 = g2[0][0] - trace, g2[1][1] - trace, g2[2][2] - trace
        d01, d02, d12 = 0.5 * (g2[0][1] + g2[1][0]), 0.5 * (g2[0][2] + g2[2][0]), 0.5 * (g2[1][2] + g2[2][1])
        sdsd = (d00 * d00 + d11 * d11) + d22 * d22 + 2.0 * ((d01 * d01 + d02 * d02) + d12 * d12)
        root_sd = xp.sqrt(sdsd)
        numerator = sdsd * root_sd                                     # (Sd:Sd)^(3/2)
        denominator = (ss * ss) * xp.sqrt(ss) + sdsd * xp.sqrt(root_sd)  # (S:S)^(5/2) + (Sd:Sd)^(5/4)
        delta2 = (fx * fy) * fz
        safe = xp.where(denominator > 0, denominator, denominator * 0 + 1.0)
        return xp.where(denominator > 0, (constant * constant) * delta2 * (numerator / safe), numerator * 0)
    if model == 'vreman':
        # alpha_mi = du_i/dx_m = G[i][m]; beta_ij = sum_m h_m^2 G[i][m] G[j][m]
        h2 = (hx2, hy2, hz2)
        beta = [[(h2[0] * (g[i][0] * g[j][0]) + h2[1] * (g[i][1] * g[j][1])) + h2[2] * (g[i][2] * g[j][2])
                 for j in range(3)] for i in range(3)]
        bb = ((beta[0][0] * beta[1][1] - beta[0][1] * beta[0][1])
              + (beta[0][0] * beta[2][2] - beta[0][2] * beta[0][2])) + (beta[1][1] * beta[2][2] - beta[1][2] * beta[1][2])
        aa = ((g[0][0] * g[0][0] + g[0][1] * g[0][1]) + g[0][2] * g[0][2]
              + ((g[1][0] * g[1][0] + g[1][1] * g[1][1]) + g[1][2] * g[1][2])) \
            + ((g[2][0] * g[2][0] + g[2][1] * g[2][1]) + g[2][2] * g[2][2])
        ok = (aa > 0) & (bb > 0)
        safe = xp.where(ok, aa, aa * 0 + 1.0)
        ratio = xp.where(ok, bb, bb * 0) / safe
        return constant * xp.sqrt(ratio)
    raise ValueError(f'unknown les_model {model!r}')


def eddy_viscosity(rho, gradient, config, viscous_mask=None):
    """mu_t = rho nu_t, masked like the molecular viscosity (zero in absorbing layers)."""
    mu_t = rho * kinematic_eddy_viscosity(gradient, config, rho)
    if viscous_mask is not None:
        mu_t = mu_t * viscous_mask
    return mu_t


def effective_viscosity(rho, mu, gradient, config, viscous_mask=None):
    """(mu_eff, kappa_eff) = (mu + mu_t, mu_eff / ((gamma - 1) Pr)); mu is the masked molecular viscosity."""
    mu = mu + eddy_viscosity(rho, gradient, config, viscous_mask)
    return mu, mu / ((config.gamma - 1) * config.prandtl)


def effective_diffusivity(q, config, viscous_mask=None):
    """(mu + mu_t) / rho on the field of q (the time-step limit of an LES run; unmasked: conservative)."""
    from .energy_viscosity import D6
    from .numerics import spatial_derivative, viscosity
    from .state import primitive
    rho, velocity, pressure = primitive(q, config.gamma)
    temperature = config.gamma * pressure / rho
    mu = viscosity(temperature, config)
    if viscous_mask is not None:
        mu = mu * viscous_mask
    gradient = [[spatial_derivative(velocity[i], config, j, coefficients=D6) for j in range(3)] for i in range(3)]
    mu, _ = effective_viscosity(rho, mu, gradient, config, viscous_mask)
    return mu / rho


def maximum_effective_diffusivity(q, config, viscous_mask=None):
    """max over the field of (mu + mu_t) / rho for the explicit time-step limit (serial / reference use)."""
    return effective_diffusivity(q, config, viscous_mask).max()


__all__ = ['MODELS', 'MODEL_ID', 'DEFAULT_CONSTANTS', 'les_active', 'model_constant', 'width_factors',
           'kinematic_eddy_viscosity', 'eddy_viscosity', 'effective_viscosity', 'effective_diffusivity',
           'maximum_effective_diffusivity']
