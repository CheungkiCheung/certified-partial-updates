"""Chronological replay using counts per 30 passes and circuit."""
from pathlib import Path
import numpy as np
from updates import certify


def run():
    with np.load(Path(__file__).parent / 'data/examples.npz') as data:
        rates = data['ramsey'] / 30
    states = dict.fromkeys('BM', rates[:40].mean(axis=0))
    scores = {'B': [], 'M': []}
    moves = dict.fromkeys('BM', 0)
    for q, a, b, held in rates[40:].reshape(40, 4, 14):
        for key, p in states.items():
            d = q - p
            D = np.mean(d**2)
            delta = np.mean(d * (a + b - p - q))
            radius = np.sqrt(2 * D * np.log(40) / (14 * 60))
            L, U = delta - radius, delta + radius
            w = float(L >= 0 and D > 0) if key == 'B' else certify(D, L, U).weight
            pred = p + w * d
            states[key] = pred
            moves[key] += int(w > 0)
            # Average individual binary scores, not squared error of the mean.
            scores[key].append(np.mean(held * (1 - pred)**2 + (1 - held) * pred**2))
    return {k: (float(np.mean(v)), moves[k]) for k, v in scores.items()}


if __name__ == '__main__':
    print('Mean held-out Brier score and moves:', run())
