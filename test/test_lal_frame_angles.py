"""The strain at a LAL (inclination, phi_ref) cannot depend on the frame the modes are stored in."""

import warnings

import h5py
import numpy as np
import pytest
import quaternionic

from nrcats.lvc import get_nr_to_lal_rotation_angles
from nrcats.waveform.modes import WaveformModes

ELL_MAX = 4
ALIGNED = dict(LNhatx=0.0, LNhaty=0.0, LNhatz=1.0, nhatx=1.0, nhaty=0.0, nhatz=0.0)


def _random_modes(rng):
    n_modes = (ELL_MAX + 1) ** 2 - 4
    data = rng.normal(size=(4, n_modes)) + 1j * rng.normal(size=(4, n_modes))
    return WaveformModes(
        data,
        time=np.arange(4.0),
        time_axis=0,
        modes_axis=1,
        ell_min=2,
        ell_max=ELL_MAX,
        spin_weight=-2,
    )


def _strain(wfm, frame, inclination, phi_ref):
    angles = get_nr_to_lal_rotation_angles(frame, frame, inclination, phi_ref)
    return np.asarray(wfm.evaluate([angles["theta"], angles["psi"], angles["alpha"]]))


def _tilted_frame(rotor):
    n_hat, _, ln_hat = rotor.to_rotation_matrix.T
    return dict(zip(ALIGNED, [*ln_hat, *n_hat]))


@pytest.mark.parametrize("tilt", [0.05, 0.3, None])
def test_strain_is_independent_of_the_frame_of_the_modes(tilt):
    """Modes in a frame tilted from the orbital frame (n, LN x n, LN), and the same
    field with its modes rotated into that frame, give one strain.

    In the orbital frame the polarisation angle is +-pi and drops out, so this
    fixes its sign and quadrant in the tilted frame.  ``tilt`` is the size of the
    rotation in radians; None is a random rotation.
    """
    rng = np.random.default_rng(3)
    wfm = _random_modes(rng)
    scale = np.max(np.abs(wfm.data))
    signs = set()
    for _ in range(10):
        if tilt is None:
            rotor = quaternionic.array.random().normalized
        else:
            axis = rng.normal(size=3)
            rotor = quaternionic.array.from_rotation_vector(
                tilt * axis / np.linalg.norm(axis)
            )
        tilted = _tilted_frame(rotor)
        in_orbital_frame = wfm.rotate(rotor)
        for inclination in (0.4, 1.3, 2.5):
            for phi_ref in (0.3, 1.9, 3.7, 5.5):
                alpha = get_nr_to_lal_rotation_angles(
                    tilted, tilted, inclination, phi_ref
                )["alpha"]
                signs.add(np.sign(np.sin(alpha)))
                np.testing.assert_allclose(
                    _strain(wfm, tilted, inclination, phi_ref),
                    _strain(in_orbital_frame, ALIGNED, inclination, phi_ref),
                    rtol=0,
                    atol=1e-10 * scale,
                )
    assert signs == {-1.0, 1.0}  # both signs of sin(alpha) were exercised


@pytest.mark.parametrize("inclination", [0.0, np.pi])
def test_reference_phase_rotates_the_strain_seen_along_the_orbital_axis(inclination):
    """Along the orbital axis only the m = 2 (face-on) or m = -2 (face-off) modes
    are seen, so a change of phi_ref by d multiplies the strain by exp(-+2i d).

    There the polarisation angle takes every value, not only +-pi: its sign
    matters for non-precessing binaries too.
    """
    wfm = _random_modes(np.random.default_rng(4))
    reference = _strain(wfm, ALIGNED, inclination, 0.0)
    step = None
    for phi_ref in np.linspace(0.0, 2 * np.pi, 16, endpoint=False)[1:]:
        ratio = _strain(wfm, ALIGNED, inclination, phi_ref) / reference
        np.testing.assert_allclose(np.abs(ratio), 1.0, rtol=1e-10)
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-10)
        if step is None:
            step = ratio[0]  # exp(-+2i * 2 pi / 16), the same for every later step
            assert abs(abs(np.angle(step)) - 2 * phi_ref) < 1e-10
        np.testing.assert_allclose(
            ratio[0], step ** (phi_ref / (2 * np.pi / 16)), rtol=0, atol=1e-9
        )


def _orientation_seeing(direction, frame):
    """The (inclination, phi_ref) whose line of sight is ``direction``, a unit
    vector in the frame of the modes."""
    ln_hat = np.array([frame["LNhatx"], frame["LNhaty"], frame["LNhatz"]])
    n_hat = np.array([frame["nhatx"], frame["nhaty"], frame["nhatz"]])
    along_n, along_ln_cross_n = direction @ n_hat, direction @ np.cross(ln_hat, n_hat)
    inclination = np.arctan2(np.hypot(along_n, along_ln_cross_n), direction @ ln_hat)
    return inclination, np.arctan2(along_n, along_ln_cross_n)


@pytest.mark.parametrize("offset", [0.0, 1e-12, 1e-8, 1e-5, 1e-3])
@pytest.mark.parametrize("pole", [1.0, -1.0])
def test_strain_seen_along_the_z_axis_of_the_frame_of_the_modes(pole, offset):
    """Lines of sight on and next to the poles of the frame the modes are stored
    in, where theta = arccos(Z_z) and psi = arccos(Z_x / sin(theta)) lose their
    digits. ``offset`` is the angle from the pole in radians.
    """
    rng = np.random.default_rng(5)
    wfm = _random_modes(rng)
    scale = np.max(np.abs(wfm.data))
    for _ in range(20):
        rotor = quaternionic.array.random().normalized
        tilted = _tilted_frame(rotor)
        azimuth = rng.uniform(0.0, 2 * np.pi)
        direction = np.array(
            [
                np.sin(offset) * np.cos(azimuth),
                np.sin(offset) * np.sin(azimuth),
                pole * np.cos(offset),
            ]
        )
        inclination, phi_ref = _orientation_seeing(direction, tilted)
        np.testing.assert_allclose(
            _strain(wfm, tilted, inclination, phi_ref),
            _strain(wfm.rotate(rotor), ALIGNED, inclination, phi_ref),
            rtol=0,
            atol=1e-10 * scale,
        )


@pytest.mark.parametrize("tilt", [1e-12, 1e-9, 1e-7])
@pytest.mark.parametrize("inclination", [0.0, np.pi])
def test_orbital_axis_of_a_frame_tilted_by_rounding(inclination, tilt):
    """Files of non-precessing binaries store an LNhat that is z up to rounding.
    Seen face-on or face-off, the line of sight then falls next to a pole.
    """
    rng = np.random.default_rng(6)
    wfm = _random_modes(rng)
    scale = np.max(np.abs(wfm.data))
    for _ in range(20):
        axis = rng.normal(size=3)
        rotor = quaternionic.array.from_rotation_vector(
            tilt * axis / np.linalg.norm(axis)
        )
        tilted = _tilted_frame(rotor)
        for phi_ref in (0.3, 1.9, 3.7, 5.5):
            np.testing.assert_allclose(
                _strain(wfm, tilted, inclination, phi_ref),
                _strain(wfm.rotate(rotor), ALIGNED, inclination, phi_ref),
                rtol=0,
                atol=1e-10 * scale,
            )


@pytest.mark.parametrize(
    "name",
    [
        "get_nr_to_lal_rotation_angles",
        "get_angles",
        "get_polarizations",
        "get_td_waveform",
    ],
)
def test_tol_is_deprecated_and_changes_nothing(name, tmp_path, monkeypatch):
    """Every function that accepts ``tol`` warns once when it is passed, at the line
    that passed it, and returns what it returns without it.  Without it, no warning.
    """
    frame = _tilted_frame(quaternionic.array.from_rotation_vector([0.3, -0.2, 0.1]))
    path = tmp_path / "frame.h5"
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs.update(frame)
    wfm = _random_modes(np.random.default_rng(7))
    wfm._filepath = str(path)
    wfm._metadata["metadata"] = frame
    # The reference phase is read off the (2, 2) mode of a simulation.
    monkeypatch.setattr(
        WaveformModes,
        "get_obs_phi_ref_from_obs_coa_phase",
        lambda self, coa_phase, t_ref=None, f_ref=None: coa_phase,
    )

    def call(**kwargs):
        if name == "get_nr_to_lal_rotation_angles":
            return get_nr_to_lal_rotation_angles(frame, frame, 0.7, 0.3, **kwargs)
        if name == "get_td_waveform":
            return np.asarray(
                wfm.get_td_waveform(50.0, 100.0, 0.7, 0.3, delta_t_Msun=0.5, **kwargs)
            )
        return getattr(wfm, name)(0.7, 0.3, **kwargs)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*`tol` parameter")
        expected = call()
    with pytest.warns(DeprecationWarning, match="`tol` parameter") as record:
        returned = call(tol=1e-6)
    about_tol = [w for w in record if "`tol` parameter" in str(w.message)]
    assert len(about_tol) == 1
    assert about_tol[0].filename == __file__
    if isinstance(expected, dict):
        assert returned == expected
    else:
        np.testing.assert_array_equal(np.asarray(returned), np.asarray(expected))
