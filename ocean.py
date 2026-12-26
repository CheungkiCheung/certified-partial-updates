"""Two weeks of OISST reconstruction using a fixed spatial basis."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from updates import certify


def lower_bound(v):
    # Invert a half-stake bounded-mean test on [0, 1].
    def objective(m):
        return np.log(.5 + .5 * v / m).sum() - np.log(40.)
    if objective(1e-15) <= 0:
        return 0.
    return max(0., brentq(objective, 1e-15, 1., xtol=1e-14) - 2e-14)


def interval(p, q, x, draws):
    d, mid = q - p, (q + p) / 2
    cdf = np.cumsum(abs(d))
    if not cdf[-1]:
        return 0., 0.
    j = np.searchsorted(cdf, draws * cdf[-1], side='right')
    sign = np.sign(d)
    z = sign[j] * (x[j] - mid[j])
    endpoints = np.stack((sign * (-3 - mid), sign * (45 - mid)))
    lo, hi = endpoints.min(), endpoints.max()
    v = np.clip((z - lo) / (hi - lo), 0, 1)
    scale = 2 * abs(d).mean()
    return (scale * (lo + (hi - lo) * lower_bound(v)),
            scale * (hi - (hi - lo) * lower_bound(1 - v)))


def run():
    with np.load(Path(__file__).parent / 'data/examples.npz') as data:
        base, V, fields = data['baseline'], data['basis'], data['sst'].astype(float)
    states = dict.fromkeys('BM', base)
    errors = {'B': [], 'M': []}
    for day, x in enumerate(fields):
        rng = np.random.default_rng([28631, 2021, 0, day])
        sites = rng.choice(len(x), 96, replace=False)
        A = V[sites]
        coef = np.linalg.solve(A.T @ A + .002 * np.eye(V.shape[1]), A.T @ (x[sites] - base[sites]))
        q = np.clip(base + V @ coef, -3, 45)
        draws = rng.random(1024)
        for key, p in states.items():
            L, U = interval(p, q, x, draws)
            w = float(L >= 0) if key == 'B' else certify(np.mean((q - p)**2), L, U).weight
            states[key] = p + w * (q - p)
            errors[key].append(np.mean((states[key] - x)**2))
    return {k: float(np.mean(v)) for k, v in errors.items()}


if __name__ == '__main__':
    print('Mean field MSE (degrees Celsius squared):', run())
