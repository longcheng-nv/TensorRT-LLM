"""Acoustic branches and periodic pressure-mode extraction for the flat-plate cascade examples."""
import math

import numpy as np


def acoustic_axial_wavenumbers(omega, ky, velocity):
    """Axial wavenumbers k_X of (omega - U.k)^2 = |k|^2 with k_Y = ky: (k_up, k_down) by the axial group velocity
    (upstream / downstream running), or None when the mode is cut off."""
    ux, uy = velocity
    d = omega - uy * ky
    a = 1.0 - ux * ux
    disc = d * d - a * ky * ky
    if disc <= 0:
        return None
    roots = [(-ux * d + s * math.sqrt(disc)) / a for s in (1.0, -1.0)]
    out = {}
    for kx in roots:
        doppler = omega - ux * kx - uy * ky
        norm = math.hypot(kx, ky)
        group = ux + math.copysign(1.0, doppler) * kx / norm
        out['down' if group > 0 else 'up'] = kx
    if len(out) != 2:
        raise ValueError('acoustic roots do not separate into upstream and downstream branches')
    return out['up'], out['down']


def mode_fit(run, field, ref_kx, region, incident=None):
    """Least-squares split of the r = 0 mode A(X) = avg_Y P e^{i ky0 Y} over the axial interval ``region`` into
    the upstream and downstream branches a_up e^{-i k_up X} + a_dn e^{-i k_dn X}; amplitudes referred to blade 0's
    leading edge (normalised like LINSUB's Up / Down wave). Returns (up, down, residual)."""
    P, x, y = field['p'], field['x'], field['y']
    ky0 = run['ky0']
    phased=P * np.exp(1j * ky0 * y)[:, None]
    A = (np.average(phased,axis=0,weights=field["y_widths"]) if "y_widths" in field else phased.mean(axis=0))
    sel = (x >= region[0]) & (x <= region[1])
    k_up, k_dn = ref_kx
    M = np.column_stack((np.exp(-1j * k_up * x[sel]), np.exp(-1j * k_dn * x[sel])))
    target=A[sel]
    if "x_widths" in field:
        w=np.sqrt(np.asarray(field["x_widths"])[sel])
        M=M*w[:,None]
        target=target*w
    coef, *_ = np.linalg.lstsq(M, target, rcond=None)
    resid = float(np.linalg.norm(M @ coef - target) / max(np.linalg.norm(target), 1e-300))
    le0 = np.asarray(run['blade_leading_edges'][0])
    factor = np.exp(-1j * ky0 * le0[1])
    up = coef[0] * np.exp(-1j * k_up * 0) * factor * np.exp(1j * k_up * le0[0])
    dn = coef[1] * factor * np.exp(1j * k_dn * le0[0])
    return up, dn, resid
