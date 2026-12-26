"""Replay selective Pauli verification on twelve smooth-drift refits."""
from pathlib import Path
import numpy as np
from scipy.special import rel_entr
from updates import certify


def design():
    # Each column records anticommutation with a local Pauli generator.
    labels = (np.arange(4096)[:, None] >> (2 * np.arange(6))) & 3
    anti = (labels[:, :, None] != 0) & (labels[:, :, None] != np.arange(1, 4))
    pairs = anti[:, :-1, :, None] ^ anti[:, 1:, None, :]
    return -2.0 * np.column_stack((anti.reshape(4096, 18), pairs.reshape(4096, 45)))


def interval(p, q, truth, step):
    groups = []
    for sign in (-1, 1):
        mass = np.maximum(sign * (q - p), 0)
        if mass.sum():
            prob = mass / mass.sum()
            groups.append((2 * sign * mass.mean(), prob @ ((p + q) / 2), prob @ truth))
    if not groups:
        return 0., 0.
    g, mid, response = np.array(groups).T
    allocation = abs(g) * np.sqrt(np.maximum(1 - mid**2, 1e-4))
    first = int(8192 * np.clip(allocation[0] / allocation.sum(), .05, .95))
    n = np.array([first, 8192 - first] if len(g) == 2 else [8192])
    rng = np.random.default_rng([40120001, 17, 0, step, 0])
    f = rng.binomial(n, np.clip((1 - response) / 2, 0, 1)) / n

    def endpoint(left):
        lo, hi = (np.zeros_like(f), f) if left else (f, np.ones_like(f))
        for _ in range(48):
            m = (lo + hi) / 2
            outside = n * (rel_entr(f, m) + rel_entr(1 - f, 1 - m)) > np.log(40 * len(g))
            lo, hi = np.where(outside == left, m, lo), np.where(outside == left, hi, m)
        return g * (1 - 2 * (lo if left else hi) - mid)

    a, b = endpoint(True), endpoint(False)
    return np.minimum(a, b).sum(), np.maximum(a, b).sum()


def run():
    with np.load(Path(__file__).parent / 'data/examples.npz') as data:
        prior, fits = data['prior'], data['refits']
    A = design()
    states = dict.fromkeys('BM', np.exp(A @ prior))
    losses = {'B': [], 'M': []}
    for i, fit in enumerate(fits):
        truth = np.exp(A @ (prior * (1 + .4 * np.sin(2 * np.pi * i / 45))))
        q = np.exp(A @ fit)
        for key, p in states.items():
            L, U = interval(p, q, truth, i)
            w = float(L > 0) if key == 'B' else certify(np.mean((p - q)**2), L, U).weight
            states[key] = p + w * (q - p)
            losses[key].append(np.mean((states[key] - truth)**2))
    return {k: float(np.mean(v)) for k, v in losses.items()}


if __name__ == '__main__':
    print('Mean spectral loss:', run())
