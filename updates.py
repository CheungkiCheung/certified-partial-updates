"""Certified mixtures for squared loss. No third-party dependencies."""
from math import isfinite, sqrt
from typing import NamedTuple


class Decision(NamedTuple):
    cap: float
    weight: float
    guaranteed_gain: float


def gain(w: float, delta: float, D: float) -> float:
    """Loss before the update minus loss after mixing with weight w."""
    return w * (delta + (1 - w) * D)


def certify(D: float, lower: float, upper: float) -> Decision:
    """Return the safe cap, minimax-regret weight and gain on coverage.

    D is squared endpoint distance. The interval covers old loss minus
    proposed loss. Identical endpoints are represented by retention.
    """
    if not all(map(isfinite, (D, lower, upper))) or D < 0 or upper < lower:
        raise ValueError('Expected finite D >= 0 and lower <= upper')
    if D == 0 or lower <= -D:
        return Decision(0., 0., 0.)
    if lower >= D:
        return Decision(1., 1., lower)

    cap = min(1., (D + lower) / D)
    # F'(z) is the clipped oracle weight. Average it over the interval
    # instead of subtracting nearly equal oracle gains. At a point this
    # formula reduces to the oracle weight itself.
    end = min(upper, D)
    slope = ((D + lower) / D + (D + end) / D) / 4
    if upper > D:
        slope += (1 - slope) * ((upper - D) / (upper - lower))
    w = min(cap, slope)
    return Decision(cap, w, 0. if w == cap and lower <= 0 else gain(w, lower, D))


def gain_threshold(D: float, g: float) -> tuple[float, float]:
    """Fixed weight and minimum contrast for a prescribed positive gain."""
    if not (0 < D < float('inf') and 0 < g < float('inf')):
        raise ValueError('D and g must be finite and positive')
    if g >= D:
        return 1., g
    w = sqrt(g / D)
    return w, D * (2 * w - 1)
