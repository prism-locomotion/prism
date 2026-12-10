"""Gait templates of the retargeted dog motion capture, as reported in the paper (rounded to two decimals).

Touchdown phases are in stride cycles relative to the front-left foot, in the order FL, FR, RL, RR.  The stride
frequency of a gait follows f(v) = a + b v with the forward speed v in m/s.
"""
from .labeling import GaitTemplate

GAITS = ["walk", "pace", "trot"]

# strides, touchdown phases, their standard deviations, duty factor (fore, hind), (a, b) of f(v), speed range in m/s
_DOG = {
    "walk": (733, [0.0, 0.50, 0.78, 0.28], [0.0, 0.05, 0.08, 0.10], (0.61, 0.54), (0.77, 0.88), (0.23, 1.11)),
    "pace": (956, [0.0, 0.50, 0.95, 0.44], [0.0, 0.03, 0.04, 0.06], (0.59, 0.51), (0.85, 0.71), (0.36, 1.12)),
    "trot": (314, [0.0, 0.50, 0.55, 0.07], [0.0, 0.04, 0.05, 0.07], (0.45, 0.40), (1.41, 0.35), (0.60, 1.97)),
}


def dog_template(gait: str) -> GaitTemplate:
    """Template of the walk, the pace or the trot of the dogs."""
    n, touchdown, std, (fore, hind), fit, speeds = _DOG[gait]
    return GaitTemplate(name=gait, touchdown=list(touchdown), touchdown_std=list(std), duty=[fore, fore, hind, hind],
                        num_strides=n, speed_range=list(speeds), freq_fit=list(fit))


def stride_frequency(gait: str, speed: float) -> float:
    """Stride frequency in Hz of the dogs at this gait and forward speed (m/s)."""
    a, b = _DOG[gait][4]
    return a + b * speed
