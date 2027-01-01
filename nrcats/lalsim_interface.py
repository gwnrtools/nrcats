"""The old name of :mod:`nrcats.approximants`, kept so that existing imports work."""

from .approximants import generate_modes, lalsim_dict_to_waveform_modes  # noqa: F401

#: The old name of :func:`nrcats.approximants.generate_modes`.
generate_lalsim_modes = generate_modes
