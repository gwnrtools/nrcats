"""generate_modes returns h_lm in the convention of the catalogs."""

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


def test_a_model_matches_the_surrogate_in_its_own_convention():
    """The strain match, which sees the sense of rotation, on the real model."""
    from nrcats.surrogate import generate_surrogate_modes, load_nrsur7dq4
    from nrcats.waveform.matching import compute_strain_match

    params = dict(PARAMS, spin1z=0.3, spin2z=-0.2, f_lower=30.0)
    try:
        load_nrsur7dq4()
        lal_modes, _ = approximants.generate_modes(
            params, 40.0, delta_t_seconds=DELTA_T
        )
    except Exception as exc:  # the model or its data is not installed
        pytest.skip(f"needs NRSur7dq4 and SEOBNRv4PHM: {exc}")
    surrogate, f_lower = generate_surrogate_modes(
        params, 40.0, delta_t_seconds=DELTA_T, modes="all"
    )
    result = compute_strain_match(
        surrogate, lal_modes, delta_t=DELTA_T, inclination=0.0, f_lower=max(f_lower, 30)
    )
    assert result.match > 0.98
