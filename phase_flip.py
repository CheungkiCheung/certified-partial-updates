"""Exact phase-flip calculations for selected results in Figure 3."""
import numpy as np
from scipy.stats import binom

from updates import gain_threshold


def boundaries():
    """Map the two contrast thresholds to flip probabilities."""
    p, q = 0.06, 0.14
    d, midpoint = q - p, (p + q) / 2
    D = 2 * d**2
    g = D / 4
    _, partial = gain_threshold(D, g)
    return {'full': midpoint + g / (4 * d), 'half': midpoint + partial / (4 * d)}


def cutoff(n, boundary, alpha):
    """Reject above k, and with probability rho at k, for exact size alpha."""
    k = int(binom.isf(alpha, n, boundary))
    rho = (alpha - binom.sf(k, n, boundary)) / binom.pmf(k, n, boundary)
    if not -1e-7 <= rho <= 1 + 1e-7:
        raise ArithmeticError('Unstable binomial cutoff')
    return k, float(np.clip(rho, 0, 1))


def power(n, boundary, theta, alpha=0.05):
    """Rejection probability, not success probability below the boundary."""
    k, rho = cutoff(n, boundary, alpha)
    return binom.sf(k, n, theta) + rho * binom.pmf(k, n, theta)


def minimum_shots(boundary, theta, target=0.9, alpha=0.05):
    """First integer budget reaching target power for an interior alternative."""
    if not (0 < boundary < theta < 1 and 0 < alpha < target < 1):
        raise ValueError('Require 0 < boundary < theta < 1 and 0 < alpha < target < 1')
    lo, hi = 0, 1
    while power(hi, boundary, theta, alpha) < target:
        lo, hi = hi, 2 * hi
        if hi > 2**40:
            raise OverflowError('Budget exceeds the supported search range')
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if power(mid, boundary, theta, alpha) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def ramp(boundary):
    """Cumulative first-move and successful first-move probabilities by look."""
    looks, batch = 32, 256
    remaining = np.array([1.])  # count mass on paths that have not moved
    events = []
    for t in range(1, looks + 1):
        theta = 0.111 - 0.004 * (1 - t / looks)
        counts = binom.pmf(np.arange(batch + 1), batch, theta)
        mass = np.convolve(remaining, counts)
        k, rho = cutoff(t * batch, boundary, 0.05 / looks)
        move = mass[k + 1:].sum() + rho * mass[k]
        # Equality counts as success. At look 24 the exact rate is 0.110;
        # the two floating-point expressions can differ by one ulp.
        meets_gain = theta >= boundary - 1e-14
        events.append((move, move if meets_gain else 0.))
        remaining = mass[:k + 1]
        remaining[k] *= 1 - rho
    return np.cumsum(events, axis=0)


if __name__ == '__main__':
    for action, b in boundaries().items():
        print(f'{action} step (boundary {b:.3f})')
        for rate in (0.111, 0.120):
            print(f'  theta={rate:.3f}: {minimum_shots(b, rate):,} shots')
        print(f'  power at 8192 shots, theta=0.111: {power(8192, b, 0.111):.3f}')
        moved, success = ramp(b)[-1]
        print(f'  ramp: moved={moved:.3%}, achieved gain={success:.3%}')
