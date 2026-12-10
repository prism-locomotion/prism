"""Per-part phase map: one Fourier phase, amplitude and offset per limb and for the torso, with a shared stride frequency."""
from .signals import PART_NAMES, LEG_NAMES, PartSignalBuilder, build_part_signals, feet_fk_torch
from .harmonic import (HarmonicExtractor, pairwise_phase_features, aligned_relative_phase, template_from_windows,
                       resultant_length, wrap)
