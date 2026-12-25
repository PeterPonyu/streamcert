"""What the labels of the prefix decide: the score threshold and the forecast of the losses. Neither affects the validity of a claim."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom

from .certificates import DELTA, LIMIT


def p_value(mean, n, limit=LIMIT):
    """Hoeffding-Bentkus p-value for "the expected loss is at least `limit`", given the mean of n losses (Bates et al. 2021)."""
    mean = np.clip(mean, 0.0, 1.0)
    low = np.minimum(mean, limit)
    with np.errstate(divide="ignore", invalid="ignore"):
        divergence = np.where(low > 0, low * np.log(low / limit), 0.0) + (1 - low) * np.log((1 - low) / (1 - limit))
    return np.minimum(1.0, np.minimum(np.exp(-n * divergence), np.e * binom.cdf(np.ceil(n * mean), n, limit)))


def choose_threshold(table, scenes, calibration_labels, limit=LIMIT, delta=DELTA):
    """Number of the score threshold that promises the smallest radius, judged on the labelled `scenes` of a MatchingTable.

    For each threshold: the radius that the Hoeffding-Bentkus test would report at level delta / 5 if the mean losses on `scenes`
    were those of `calibration_labels` scenes. Ties go to the smaller of the two worst risks at an unlimited radius, then to the
    higher threshold.
    """
    radius, worst = [], []
    for steps, fdp, fnr in table.mean_losses(scenes):
        failed = np.flatnonzero(np.maximum(p_value(fdp, calibration_labels, limit), p_value(fnr, calibration_labels, limit)) > delta / 5)
        first = failed[-1] + 1 if failed.size else 0
        radius.append(np.inf if first == len(fdp) else steps[first - 1] if first else 0.0)
        worst.append(max(fdp[-1], fnr[-1]))
    return int(np.lexsort((-table.thresholds, worst, radius))[0])


class Forecast:
    """Ridge regression from the number of detections at every threshold to losses. Forecasts are clipped to [0, 1].

    counts: scenes x thresholds, mean number of detections per image; losses: scenes x outputs. The features are log(1 + count),
    standardised; the intercept is not penalised. Without scenes every forecast is 0.
    """

    def __init__(self, counts, losses, penalty=3.0):
        x, y = np.log1p(np.asarray(counts, dtype=float)), np.asarray(losses, dtype=float)
        self.outputs = y.shape[1]
        self.fitted = len(x) > 0
        if not self.fitted:
            return
        self.centre, variance, self.mean = x.mean(axis=0), x.var(axis=0), y.mean(axis=0)
        self.use = variance > 1e-12 * max(1.0, np.abs(self.centre).max() ** 2)               # constant features are left out
        self.scale = np.sqrt(variance[self.use])
        z = self._features(x)
        self.slope = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - self.mean))

    def _features(self, x):
        return (x - self.centre)[:, self.use] / self.scale

    def __call__(self, counts):
        x = np.log1p(np.asarray(counts, dtype=float))
        if not self.fitted:
            return np.zeros((len(x), self.outputs))
        return np.clip(self.mean + self._features(x) @ self.slope, 0.0, 1.0)
