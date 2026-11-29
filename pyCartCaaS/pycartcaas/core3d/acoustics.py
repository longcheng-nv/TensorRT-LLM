"""Auditable analysis of pressure sampled directly from compressible 3D flow.

The default units are rho_inf=c_inf=L_ref=1. No dimensional SPL is inferred
without an explicit pressure scale. A pressure probe contains hydrodynamic as
well as acoustic pressure; source separation is a separate validation step.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend, periodogram


def pressure_spectrum(time, pressure, *, discard_fraction=0.5,
                      pressure_scale_pa=None, reference_pressure_pa=20e-6):
    """Return a Hann periodogram on a uniform interpolation of the saved data.

    Adaptively stepped histories are resampled at their median sample interval.
    PSD integrates to the detrended variance up to window weighting, and has
    units of nondimensional pressure squared per nondimensional frequency.
    """
    t = np.asarray(time, dtype=float)
    p = np.asarray(pressure, dtype=float)
    if t.ndim != 1 or p.ndim not in (1, 2) or p.shape[0] != len(t):
        raise ValueError("Expected time[n] and pressure[n] or pressure[n,probe]")
    if not 0 <= discard_fraction < 1 or len(t) < 2:
        raise ValueError("Need >=2 samples and discard_fraction in [0,1)")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)) or np.any(np.diff(t) <= 0):
        raise ValueError("Samples must be finite with strictly increasing time")
    if pressure_scale_pa is not None and (not np.isfinite(pressure_scale_pa) or pressure_scale_pa <= 0):
        raise ValueError("pressure_scale_pa must be positive and finite")
    if not np.isfinite(reference_pressure_pa) or reference_pressure_pa <= 0:
        raise ValueError("reference_pressure_pa must be positive and finite")
    if p.ndim == 1:
        p = p[:, None]
    first = int(discard_fraction * len(t))
    t, p = t[first:], p[first:]
    if len(t) < 8:
        return {"status": "insufficient_samples", "samples": len(t),
                "frequency": [], "psd": [], "pressure_rms": []}
    dt = float(np.median(np.diff(t)))
    n = int(np.floor((t[-1]-t[0])/dt + 1e-9)) + 1
    tu = np.linspace(t[0], t[-1], max(n, 8))
    pu = np.column_stack([np.interp(tu, t, p[:, j]) for j in range(p.shape[1])])
    fluct = detrend(pu, axis=0, type="linear")
    freq, psd = periodogram(fluct, fs=1/(tu[1]-tu[0]), window="hann",
                            detrend=False, scaling="density", axis=0)
    peak = np.argmax(psd[1:], axis=0)+1
    rms = np.sqrt(np.mean(fluct**2, axis=0))
    result = {"status": "computed", "samples": len(tu),
              "window_start": float(tu[0]), "window_end": float(tu[-1]),
              "window_duration": float(tu[-1]-tu[0]),
              "sample_interval": float(tu[1]-tu[0]),
              "frequency_resolution": float(freq[1]-freq[0]),
              "frequency": freq.tolist(), "psd": psd.tolist(),
              "pressure_rms": rms.tolist(),
              "peak_frequency": freq[peak].tolist(),
              "peak_cycles_in_window": (freq[peak]*(tu[-1]-tu[0])).tolist(),
              "meaning": "direct static-pressure fluctuation; acoustic purity not established"}
    if pressure_scale_pa is not None:
        result["pressure_scale_pa"] = float(pressure_scale_pa)
        result["reference_pressure_pa"] = float(reference_pressure_pa)
        result["spl_db"] = (20*np.log10(np.maximum(rms*pressure_scale_pa,
                                    np.finfo(float).tiny)/reference_pressure_pa)).tolist()
    return result


def stationary_window_check(time, values, discard_fraction=0.5):
    """Compare two late windows; report evidence, without declaring convergence."""
    t, v = np.asarray(time), np.asarray(values)
    first = int(len(t)*discard_fraction)
    v = v[first:]
    if len(v) < 16:
        return {"status": "insufficient_samples"}
    a, b = np.array_split(v, 2)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    ra, rb = a.std(axis=0), b.std(axis=0)
    scale = np.maximum(np.maximum(abs(ma), abs(mb)), np.maximum(ra, rb))
    scale = np.maximum(scale, 1e-15)
    return {"status": "computed", "mean_early": ma.tolist(), "mean_late": mb.tolist(),
            "rms_early": ra.tolist(), "rms_late": rb.tolist(),
            "relative_mean_change": (abs(mb-ma)/scale).tolist(),
            "relative_rms_change": (abs(rb-ra)/np.maximum(np.maximum(ra, rb), 1e-15)).tolist()}


def harmonic_fit(time,values,fundamental,*,harmonics=3,discard_fraction=.5):
    """Fit known rotor harmonics at native times, together with offset/drift.

    This measures the actual CFD pressure at BPF; it never replaces the signal
    with a synthetic blade-noise source. Amplitudes are peak (not RMS).
    """
    t=np.asarray(time,float);p=np.asarray(values,float)
    if p.ndim==1:p=p[:,None]
    if (t.ndim!=1 or p.ndim!=2 or len(p)!=len(t) or len(t)<2
            or not np.isfinite(t).all() or not np.isfinite(p).all()
            or np.any(np.diff(t)<=0) or not np.isfinite(fundamental) or fundamental<=0
            or not isinstance(harmonics,int) or harmonics<1 or not 0<=discard_fraction<1):
        raise ValueError('Invalid harmonic-fit samples, fundamental, or harmonic count')
    start=int(len(t)*discard_fraction);t,p=t[start:],p[start:]
    if len(t)<2*harmonics+4:return {'status':'insufficient_samples'}
    fundamental=float(fundamental)
    duration=float(t[-1]-t[0]);tau=(t-t.mean())/duration
    columns=[np.ones(len(t)),tau]
    for n in range(1,harmonics+1):
        columns.extend([np.cos(2*np.pi*n*fundamental*t),np.sin(2*np.pi*n*fundamental*t)])
    design=np.column_stack(columns)
    coef,_,rank,_=np.linalg.lstsq(design,p,rcond=None)
    if rank!=design.shape[1]:raise ValueError('Harmonic fit is rank deficient; increase sampled duration')
    residual=p-design@coef
    coscoef,sincoef=coef[2::2],coef[3::2]
    amplitude=np.sqrt(coscoef*coscoef+sincoef*sincoef)
    return {'status':'computed','fundamental':float(fundamental),
            'harmonic_frequencies':(np.arange(1,harmonics+1)*fundamental).tolist(),
            'amplitude_peak':amplitude.T.tolist(),
            'phase_radians':np.arctan2(-sincoef,coscoef).T.tolist(),
            'residual_rms':np.sqrt(np.mean(residual**2,axis=0)).tolist(),
            'window_start':float(t[0]),'window_end':float(t[-1]),
            'fundamental_cycles_in_window':duration*fundamental,
            'sufficient_cycles_for_tone_estimate':bool(duration*fundamental>=3),
            'meaning':'least-squares measured pressure harmonics with independently fitted constant and linear drift; acoustic purity and stationarity unestablished'}
