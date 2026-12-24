"""Every match maximises over a continuous time shift, exactly.

The correlation of two band-limited series is band-limited and periodic, so its
DFT interpolant is its value at any fractional lag.  ``_band_limited_peak``
maximises that interpolant, for every match; the per-mode one takes its
correlation from pycbc's filter.  A parabola through three samples (pycbc's
``subsample_interpolation``, and this package's helper before) left
SXS:BBH:1155's (2,2) against NRSur7dq4 at M = 40 2.4% high at 16384 Hz (findings
5bj in the catalog-comparison-paper repo).

Each test shifts a synthetic chirp by a known fraction of a sample, exactly, in
the frequency domain, and asks for a match of one to the floor set by the
analysis window's edges (a few 1e-8 here); the parabola misses by 1e-5 to 1e-3.
"""

import os
import sys

import numpy as np
import pytest
from pycbc.types import FrequencySeries, TimeSeries

sys.path.insert(0, os.path.dirname(__file__))

from nrcats.waveform import matching as M  # noqa: E402
from nrcats.waveform import modes_worker as W  # noqa: E402
from test_match_consolidation import (  # noqa: E402
    DT,
    F_LOWER,
    M_TOT,
    _chirp_wfm,
    _mode_dict,
)


def _shift(x, frac):
    """x delayed by ``frac`` samples, exactly, by a phase ramp on a padded FFT."""
    x = np.asarray(x)
    n = x.shape[0]
    npad = 2 * n
    pad = np.zeros((npad - n,) + x.shape[1:], dtype=complex)
    X = np.fft.fft(np.concatenate([x, pad]), axis=0)
    k = np.fft.fftfreq(npad) * npad
    k = k.reshape((-1,) + (1,) * (x.ndim - 1))
    return np.fft.ifft(X * np.exp(-2j * np.pi * k * frac / npad), axis=0)[:n]


@pytest.mark.parametrize("part", ["abs", "real"])
@pytest.mark.parametrize("delay", [0.0, 0.13, 0.5, -0.37])
def test_band_limited_peak_is_exact(part, delay):
    """All spectral weights real and positive: the continuous maximum is their
    sum, at a lag of exactly ``delay``."""
    n = 1024
    k = np.arange(5, 60)
    S = np.zeros(n, dtype=complex)
    S[k] = np.exp(-(((k - 30) / 12.0) ** 2))
    q = n * np.fft.ifft(S * np.exp(-2j * np.pi * (np.fft.fftfreq(n) * n) * delay / n))
    truth = S.real.sum()
    got, lag = W._band_limited_peak(q, part)
    assert got == pytest.approx(truth, rel=1e-12)
    assert (lag - delay + n / 2) % n - n / 2 == pytest.approx(0.0, abs=1e-6)
    if delay not in (0.0,):
        # the parabola cannot do this; if it could, the test would not discriminate
        para = W._parabolic_peak(np.abs(q) if part == "abs" else q.real)
        assert abs(para - truth) / truth > 1e-9


@pytest.mark.parametrize("samples_per_cycle", [4.6, 8.3])
def test_real_peak_is_found_in_the_right_carrier_cycle(samples_per_cycle):
    """At fixed phase the correlation peaks once a carrier cycle, and the
    largest sample need not lie in the highest cycle.  Checked against a 32-fold
    oversampled correlation; refining the largest sample's cycle alone was up to
    18% low at 4.6 samples a cycle and 4% at 8.3."""
    n, over = 512, 32
    k = np.arange(1, n // 2)
    k0 = n / samples_per_cycle
    rng = np.random.default_rng(3)
    missed = 0
    for _ in range(200):
        S = np.zeros(n, dtype=complex)
        lag, phase = rng.uniform(-20, 20), rng.uniform(0, 2 * np.pi)
        S[k] = np.exp(-(((k - k0) / (0.1 * k0)) ** 2) / 2)
        S[k] *= np.exp(1j * phase - 2j * np.pi * k * lag / n)
        q = n * np.fft.ifft(S)
        dense = n * over * np.fft.ifft(np.concatenate([S, np.zeros(n * (over - 1))]))
        got, _ = W._band_limited_peak(q, "real")
        assert got >= dense.real.max() * (1 - 1e-12)
        i = int(np.argmax(q.real))
        near = np.arange(i * over - over, i * over + over + 1) % (n * over)
        missed += dense.real[near].max() < got * (1 - 1e-4)
    assert missed > 0  # else the test would not discriminate


@pytest.mark.parametrize("part", ["abs", "real"])
def test_peak_is_found_when_the_band_reaches_nyquist(part):
    """White noise in every bin, of both signs: the correlation changes
    completely from one sample to the next.  Starting from the samples alone
    missed the highest peak in 25 of these 100 for the modulus and 5 for the
    real part, by up to 24%."""
    rng = np.random.default_rng(1)
    n, over = 512, 64
    for _ in range(100):
        S = rng.normal(size=n) + 1j * rng.normal(size=n)
        S[n // 2] = 0.0
        pad = np.zeros(n * (over - 1))
        dense = n * over * np.fft.ifft(np.concatenate([S[: n // 2], pad, S[n // 2 :]]))
        top = (np.abs(dense) if part == "abs" else dense.real).max()
        got, _ = W._band_limited_peak(n * np.fft.ifft(S), part)
        assert top * (1 - 1e-12) <= got <= top * (1 + 1e-2)


def test_band_limited_peak_is_never_below_the_largest_sample():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = rng.normal(size=64) + 1j * rng.normal(size=64)
        assert W._interpolated_peak_abs(q) >= np.abs(q).max() - 1e-12
        assert W._interpolated_peak_real(q) >= q.real.max() - 1e-12


def _chirp(n=1 << 14, dt=1.0 / 4096):
    t = np.arange(n) * dt
    tc = 0.85 * t[-1]
    tau = np.maximum(tc - t, 1e-3)
    phase = -2 * np.pi * 200 * tau ** (5 / 8)
    env = (tau + 0.002) ** (-0.25) * np.exp(-np.maximum(t - tc, 0) / 0.004)
    return env / env.max() * np.exp(-1j * phase)


@pytest.mark.parametrize("frac", [0.25, 0.5])
def test_mode_match_finds_a_fractional_shift(frac):
    """Measured: 1.4e-8 at a quarter sample; the parabola left 3.1e-4."""
    h = _chirp()
    a = TimeSeries(h, delta_t=1.0 / 4096)
    b = TimeSeries(_shift(h, frac), delta_t=1.0 / 4096)
    assert 1.0 - M.compute_mode_match(a, b, 20.0) < 1e-7


def test_mode_match_equals_pycbcs_optimized_match(monkeypatch):
    """Where pycbc's search stays on the peak it starts on, the two agree."""
    import pycbc.filter

    core, seen = pycbc.filter.matched_filter_core, []

    def record(a, b, **kw):
        seen.append((a, b, kw))
        return core(a, b, **kw)

    monkeypatch.setattr(pycbc.filter, "matched_filter_core", record)
    h = _chirp()
    detuned = _shift(h * np.exp(0.3j * np.linspace(-1, 1, h.size) ** 2), 0.4)
    a, b = (TimeSeries(x, delta_t=1.0 / 4096) for x in (h, detuned))
    got = M.compute_mode_match(a, b, 20.0)
    ((a, b, kw),) = seen
    want, _ = pycbc.filter.optimized_match(a, b, **kw)
    assert got == pytest.approx(want, abs=1e-11)
    assert 1.0 - want > 1e-4


@pytest.mark.parametrize("frac", [0.25, 0.5, -0.37])
@pytest.mark.parametrize("inclination", [0.3, 2.0])
def test_strain_match_finds_a_fractional_shift(frac, inclination):
    """t_c and beta are nearly degenerate, so beta must not absorb the shift:
    the match equals the beta = 0 one and the shift is recovered."""
    md = _mode_dict(_chirp_wfm(n_times=4096, ell_max=3, ringdown=40))
    ms = {k: TimeSeries(_shift(v, frac), delta_t=v.delta_t) for k, v in md.items()}
    r = M.compute_strain_match(md, ms, DT, inclination=inclination, f_lower=F_LOWER)
    assert 1.0 - r.match < 1e-7
    assert r.match >= r.match_at_zero_beta - 1e-12
    residual = r.time_shift / DT - frac
    assert abs(residual - round(residual)) < 1e-3


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_strain_match_finds_the_highest_of_many_peaks(seed):
    """Several (beta, t_c) match almost equally well here, as beta and beta + pi
    do for a binary with weak odd-m modes.  Refining only the grid's best point
    was 5-8% low on these three seeds.  Checked against the exact time
    maximisation at fixed beta, over a grid of rotations of the first argument."""
    rng = np.random.default_rng(seed)
    n = 256

    def noise():
        amplitude = {(2, 2): 1.0, (2, 1): 0.3, (2, -2): 1.0, (3, 3): 0.2}
        return {
            lm: a
            * np.hanning(n)
            * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            for lm, a in amplitude.items()
        }

    a, b = noise(), noise()
    flat = FrequencySeries(np.ones(2049), delta_f=1.0)
    kw = dict(inclination=np.pi / 3, f_lower=20.0, psd=flat, symmetrize=False)

    def match(beta):
        rotated = {lm: h * np.exp(1j * lm[1] * beta) for lm, h in a.items()}
        return M.compute_strain_match(rotated, b, 1.0 / 4096, **kw)

    r = match(0.0)
    fixed = [match(x).match_at_zero_beta for x in np.linspace(0, 2 * np.pi, 120)]
    assert max(fixed) <= r.match + 1e-12
    assert max(fixed) == pytest.approx(r.match, rel=1e-3)
    # and it does not depend on the frame the first argument is given in
    assert match(1.234).match == pytest.approx(r.match, rel=1e-12)


def test_polarization_match_finds_a_fractional_shift():
    md = _mode_dict(_chirp_wfm(n_times=4096, ell_max=3, ringdown=40))
    ms = {k: TimeSeries(_shift(v, 0.25), delta_t=v.delta_t) for k, v in md.items()}
    r = M.compute_polarization_match(md, ms, DT, inclination=1.0, f_lower=F_LOWER)
    assert 1.0 - r.match_plus < 1e-7
    assert 1.0 - r.match_cross < 1e-7


def test_sphere_averaged_match_reports_the_exact_peak():
    """Measured on a 0.3-step shift of the chirp's own grid: 4.8e-7 exact
    against 2.1e-5 with the parabola; the remainder is resampling."""
    w = _chirp_wfm(n_times=4096, ell_max=3, ringdown=40)
    v = w.copy()
    v.data[...] = _shift(np.asarray(w.data), 0.3)
    kw = dict(delta_t=DT, total_mass=M_TOT, distance=1.0)
    np.random.seed(0)
    exact = 1.0 - w.match_sphere_averaged(v, None, F_LOWER, **kw)
    assert exact < 2e-6


def test_sphere_averaged_rotation_is_fitted_to_the_exact_peak(monkeypatch):
    """The rotation search starts on the parabola and must still end where a
    search on the exact peak throughout does, 4.338e-6 here.  Ending it on the
    parabola fitted that estimate's error too, and left the mismatch 1.7% high."""
    w = _chirp_wfm(n_times=4096, ell_max=3, ringdown=40)
    data, m = np.asarray(w.data), np.asarray(w.LM)[:, 1]
    t = np.arange(len(data)) / len(data)
    v = w.copy()
    v.data[...] = _shift(data, 0.3) * (1 + 0.02 * np.sin(3 * t))[:, None]
    v.data[...] *= np.exp(0.02j * m * np.cos(4 * t)[:, None])
    kw = dict(delta_t=DT, total_mass=M_TOT, distance=1.0)
    np.random.seed(0)
    default = 1.0 - w.match_sphere_averaged(v, None, F_LOWER, **kw)
    monkeypatch.setattr(W, "_parabolic_peak_abs", W._interpolated_peak_abs)
    np.random.seed(0)
    exact = 1.0 - w.match_sphere_averaged(v, None, F_LOWER, **kw)
    assert default == pytest.approx(exact, rel=1e-3)
