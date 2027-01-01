"""generate_modes returns h_lm in the convention of the catalogs."""

import sys
import types

import numpy as np
import pytest
from pycbc.types import TimeSeries

from nrcats import approximants

DELTA_T = 1.0 / 4096
PARAMS = dict(mass1=24.0, mass2=16.0, f_lower=20.0)
PARAMS.update({f"spin{i}{x}": 0.0 for i in (1, 2) for x in "xyz"})


def _mode(em):
    """h_lm = A exp(-i m phi), as in h_+ - i h_x = sum h_lm Y_lm."""
    time = np.arange(0.0, 1.0, DELTA_T)
    amplitude = np.exp(-0.5 * ((time - 0.8) / 0.05) ** 2)
    phase = 2 * np.pi * (15.0 * time + 20.0 * time**2)
    return amplitude * np.exp(-1j * em * phase)


@pytest.mark.parametrize("time_bounds", [None, (-0.5, 0.1)])
def test_modes_are_h_lm_and_not_its_conjugate(monkeypatch, time_bounds):
    """PyCBC returns (Re h_lm, Im h_lm); the pair was joined as Re - i Im."""

    def fake(**kwargs):
        return {
            (2, em): tuple(
                TimeSeries(part, delta_t=DELTA_T, epoch=-0.8)
                for part in (_mode(em).real, _mode(em).imag)
            )
            for em in (2, 1, -2)
        }

    monkeypatch.setattr(approximants, "get_td_waveform_modes", fake)
    modes, _ = approximants.generate_modes(
        PARAMS, 40.0, delta_t_seconds=DELTA_T, time_bounds=time_bounds
    )
    for (_, em), got in modes.items():
        start = int(round((float(got.start_time) + 0.8) / DELTA_T))
        want = _mode(em)[start : start + len(got)]
        assert np.asarray(got) == pytest.approx(want, abs=1e-3)


def test_the_old_names_still_work():
    """The module was nrcats.lalsim_interface and the function generate_lalsim_modes."""
    from nrcats import lalsim_interface

    assert lalsim_interface.generate_lalsim_modes is approximants.generate_modes
    assert (
        lalsim_interface.lalsim_dict_to_waveform_modes
        is approximants.lalsim_dict_to_waveform_modes
    )


def test_seobnrv5_goes_to_pyseobnr(monkeypatch):
    """PyCBC has no modes for SEOBNRv5; pyseobnr's own h_lm come back unchanged."""
    asked = {}

    class FakeGenerateWaveform:
        def __init__(self, parameters):
            asked.update(parameters)

        def generate_td_modes(self):
            times = np.arange(len(_mode(2))) * DELTA_T - 0.8
            return times, {(2, em): _mode(em) for em in (2, 1, -2)}

    module = types.ModuleType("pyseobnr.generate_waveform")
    module.GenerateWaveform = FakeGenerateWaveform
    monkeypatch.setitem(sys.modules, "pyseobnr", types.ModuleType("pyseobnr"))
    monkeypatch.setitem(sys.modules, "pyseobnr.generate_waveform", module)

    params = dict(PARAMS, spin1x=0.1, spin2z=-0.2)
    modes, f_lower = approximants.generate_modes(
        params,
        40.0,
        distance=100.0,
        delta_t_seconds=DELTA_T,
        approximant="SEOBNRv5PHM",
        f_lower_override=25.0,
    )
    assert f_lower == 25.0
    params.pop("f_lower")
    assert asked == dict(
        params, approximant="SEOBNRv5PHM", f22_start=25.0, deltaT=DELTA_T, distance=100
    )
    for (_, em), got in modes.items():
        assert np.array_equal(np.asarray(got), _mode(em))
        assert got.delta_t == DELTA_T
        assert abs(got.sample_times[np.argmax(abs(_mode(2)))]) < 1e-8


@pytest.mark.parametrize("approximant", ["SEOBNRv5HM", "SEOBNRv5PHM"])
def test_seobnrv5_without_pyseobnr_says_what_to_install(monkeypatch, approximant):
    monkeypatch.setitem(sys.modules, "pyseobnr", None)
    monkeypatch.setitem(sys.modules, "pyseobnr.generate_waveform", None)
    with pytest.raises(ImportError, match="pip install pyseobnr"):
        approximants.generate_modes(PARAMS, 40.0, approximant=approximant)


@pytest.mark.parametrize(
    "binary",
    [
        dict(mass1=24.0, mass2=16.0, spin1z=0.3, spin2z=-0.2),
        dict(mass1=16.0, mass2=24.0, spin1z=-0.2, spin2z=0.3),
        dict(mass1=26.0, mass2=14.0, spin1x=0.4, spin1z=0.2, spin2y=0.3),
        dict(mass1=14.0, mass2=26.0, spin1y=0.3, spin2x=0.4, spin2z=0.2),
    ],
    ids=["aligned", "aligned-swapped", "precessing", "precessing-swapped"],
)
def test_seobnrv5_and_v4_share_a_frame_and_a_convention(binary):
    """Overlaps with nothing maximised, so a sign, a conjugate or a turn shows.

    Any of those takes one of these below 0.1; the models' own dephasing over
    the last half second leaves 0.73 or more.
    """
    models = []
    for approximant in ("SEOBNRv4PHM", "SEOBNRv5PHM"):
        try:
            modes, _ = approximants.generate_modes(
                dict(PARAMS, f_lower=30.0, **binary),
                40.0,
                delta_t_seconds=DELTA_T,
                approximant=approximant,
                time_bounds=(-0.5, 0.02),
            )
        except Exception as exc:  # the model or its data is not installed
            pytest.skip(f"needs {approximant}: {exc}")
        models.append(modes)
    for key in [(2, 2), (2, 1), (2, -1), (2, -2)]:
        v4, v5 = (np.asarray(modes[key]) for modes in models)
        overlap = np.vdot(v4, v5) / (np.linalg.norm(v4) * np.linalg.norm(v5))
        assert overlap.real > 0.5, key


@pytest.mark.parametrize("approximant", ["SEOBNRv4PHM", "SEOBNRv5PHM"])
def test_a_model_matches_the_surrogate_in_its_own_convention(approximant):
    """The strain match, which sees the sense of rotation, on the real model."""
    from nrcats.surrogate import generate_surrogate_modes, load_nrsur7dq4
    from nrcats.waveform.matching import compute_strain_match

    params = dict(PARAMS, spin1z=0.3, spin2z=-0.2, f_lower=30.0)
    try:
        load_nrsur7dq4()
        lal_modes, _ = approximants.generate_modes(
            params, 40.0, delta_t_seconds=DELTA_T, approximant=approximant
        )
    except Exception as exc:  # the model or its data is not installed
        pytest.skip(f"needs NRSur7dq4 and {approximant}: {exc}")
    surrogate, f_lower = generate_surrogate_modes(
        params, 40.0, delta_t_seconds=DELTA_T, modes="all"
    )
    result = compute_strain_match(
        surrogate, lal_modes, delta_t=DELTA_T, inclination=0.0, f_lower=max(f_lower, 30)
    )
    assert result.match > 0.98
