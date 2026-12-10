"""Uniform-flow Euler plane-wave amplitudes shared by the planar and spatial solvers."""
import numpy as np


def vortical_gust(mean_velocity, wavevector, velocity_amplitude):
    """A convected vortical gust: zero pressure and density perturbation, velocity amplitude (complex 3-vector)
    normal to the wavevector (solenoidal); omega = U . k (frozen convection). Returns (omega, k, a)."""
    k = np.asarray(wavevector, dtype=np.float64)
    a = np.asarray(velocity_amplitude, dtype=np.complex128)
    if abs(np.dot(k, a)) > 1e-12 * max(1.0, float(np.linalg.norm(k) * np.linalg.norm(a))):
        raise ValueError("a vortical gust's velocity amplitude must be normal to its wavevector")
    omega = float(np.dot(np.asarray(mean_velocity, dtype=np.float64), k))
    return omega, k, np.concatenate(([0j], a, [0j]))


def acoustic_wave(mean_velocity, omega, wavevector, pressure_amplitude, *, rho0=1.0, c0=1.0, check=True):
    """An acoustic plane wave of the convected wave equation about a uniform mean flow (rho0, U, c0):
    rho' = p' / c0^2, u' = k p' / (rho0 (omega - U . k)); requires (omega - U . k)^2 = c0^2 |k|^2."""
    k = np.asarray(wavevector, dtype=np.float64)
    doppler = omega - float(np.dot(np.asarray(mean_velocity, dtype=np.float64), k))
    if doppler == 0:
        raise ValueError("An acoustic wave needs a nonzero intrinsic frequency")
    if check and abs(doppler * doppler - c0 * c0 * float(np.dot(k, k))) > 1e-9 * max(1.0, doppler * doppler):
        raise ValueError("the wavevector does not satisfy the acoustic dispersion relation")
    p = complex(pressure_amplitude)
    velocity = k * p / (rho0 * doppler)
    return float(omega), k, np.concatenate(([p / (c0 * c0)], velocity.astype(np.complex128), [p]))
