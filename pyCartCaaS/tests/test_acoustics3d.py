import numpy as np
import pytest

from pycartcaas.core3d.acoustics import pressure_spectrum, stationary_window_check,harmonic_fit


def test_spectrum_detects_tone_on_adaptive_samples_and_psd_power():
    rng = np.random.default_rng(7)
    t = np.cumsum(0.008 + rng.uniform(0, 0.004, 10000))
    p = .7 + .02*np.sin(2*np.pi*1.25*t)
    s = pressure_spectrum(t, p, discard_fraction=.1, pressure_scale_pa=100)
    assert abs(s['peak_frequency'][0]-1.25) < 2*s['frequency_resolution']
    assert s['pressure_rms'][0] == pytest.approx(.02/np.sqrt(2), rel=.012)
    power = np.trapezoid(np.array(s['psd'])[:, 0], s['frequency'])
    assert power == pytest.approx(.02**2/2, rel=.012)
    assert s['spl_db'][0] == pytest.approx(20*np.log10(np.sqrt(power)*100/20e-6), abs=.1)


def test_short_and_invalid_histories_are_explicit():
    assert pressure_spectrum(np.arange(10.), np.ones(10))['status'] == 'insufficient_samples'
    with pytest.raises(ValueError):
        pressure_spectrum([0, 1, 1], [0, 0, 0])
    with pytest.raises(ValueError):
        pressure_spectrum(np.arange(20.), np.ones(20), pressure_scale_pa=-1)
    assert stationary_window_check(np.arange(10.), np.ones((10, 3)))['status'] == 'insufficient_samples'


def test_known_harmonics_are_measured_at_native_nonuniform_times():
    rng=np.random.default_rng(44)
    t=np.cumsum(.02+rng.uniform(0,.005,3000))
    p=.7+.003*t+.04*np.cos(2*np.pi*.12*t+.3)+.01*np.sin(2*np.pi*.24*t)
    fit=harmonic_fit(t,p,.12,discard_fraction=.1)
    np.testing.assert_allclose(fit['amplitude_peak'][0],[.04,.01,0],atol=1e-14)
    assert fit['phase_radians'][0][0] == pytest.approx(.3,abs=1e-13)
    assert fit['sufficient_cycles_for_tone_estimate']
    assert fit['residual_rms'][0]<1e-14
