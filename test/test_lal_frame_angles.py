"""The strain at a LAL (inclination, phi_ref) cannot depend on the frame the modes are stored in."""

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
        n_hat, _, ln_hat = rotor.to_rotation_matrix.T
        tilted = dict(zip(ALIGNED, [*ln_hat, *n_hat]))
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
