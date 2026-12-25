"""Certificates for two mean losses that fall as a radius grows.

Losses are arrays scenes x radii with values in [0, 1], one for the false discovery proportion (`fdp`) and one for the false negative
rate (`fnr`); the radii ascend. A claim at a radius says that both mean losses are below `limit`. Claims are given as column numbers.

For a random sample of scenes:              certify_sample
For a stream whose labels a coin chooses:   held_radius, with one of the weights below
"""
from __future__ import annotations

import numpy as np

LIMIT, DELTA = 0.25, 0.05
STAKES = np.linspace(0.05, 0.98, 12)
LARGEST = 600.0                                   # logarithms of the wealth are cut here, far above every bar, to avoid overflow
BLOCK = 128                                       # scenes that are computed together; no influence on the results


# ------------------------------------------------------------------ a random sample
def betting_test(losses, limit=LIMIT, delta=DELTA):
    """The betting test of Waudby-Smith and Ramdas (2024): is "the mean loss is at least `limit`" rejected? One answer per column.

    The rows are independent scenes, or scenes drawn at random, in random order.
    """
    y, n = np.asarray(losses, dtype=float), len(losses)
    seen, bar = np.arange(2, n + 2)[:, None], np.log(1 / delta)
    mean = np.minimum((0.5 + np.cumsum(y, axis=0)) / seen, 1.0)
    variance = (0.25 + np.cumsum((y - mean) ** 2, axis=0)) / seen
    before = np.vstack([np.full((1, y.shape[1]), 0.25), variance[:-1]])
    bet = np.minimum(0.75 / (1 - limit), np.sqrt(2 * bar / (n * before)))
    return np.cumsum(np.log1p(bet * (limit - y)), axis=0).max(axis=0) >= bar


def certify_sample(fdp, fnr, limit=LIMIT, delta=DELTA):
    """Smallest radius certified by a random sample of scenes (its column), or None.

    Walks down from the largest radius while both risks are rejected at level delta. The reported claim is false with probability at
    most delta if the scenes are independent draws, or drawn at random from the set that the claim is about. It is not valid for one
    contiguous stretch of a video or of a file list.
    """
    fdp, fnr = np.asarray(fdp), np.asarray(fnr)
    first = fdp.shape[1]
    for start in range((first - 1) // 32 * 32, -1, -32):                          # 32 radii at a time: most walks end early
        at = slice(start, first)
        failed = np.flatnonzero(~(betting_test(fdp[:, at], limit, delta) & betting_test(fnr[:, at], limit, delta)))
        first = start + int(failed[-1]) + 1 if failed.size else start
        if failed.size:
            break
    return first if first < fdp.shape[1] else None


# ------------------------------------------------------------------ a stream with labels chosen by a coin
def bets(p, limit=LIMIT):
    """Bet of every stake and the floor on its forecast. With the floor, no factor of the wealth falls below 0.02."""
    bet = STAKES * p / (1 - limit)
    floor = (1 - p * limit - 0.98 * p / bet) / (1 - p) if p < 1 else np.zeros(STAKES.size)
    return bet, np.where(floor > 1e-12, floor, 0.0)


def log_factors(losses, labelled, forecast, p, limit, bet, floor):
    """Logarithms of the factors by which the scenes multiply the wealth of one stake. Losses of unlabelled scenes are not used."""
    h = np.maximum(forecast, floor)
    estimate = np.where(np.asarray(labelled)[:, None], h + (losses - h) / p, h)
    return np.log1p(bet * (limit - estimate))


def held_radius(fdp, fnr, labelled, forecast_fdp, forecast_fnr, p, weights, limit=LIMIT, delta=DELTA, union=()):
    """Smallest radius held after every scene of a stream (its column; the number of radii where no claim is held).

    labelled      the coins: which scenes were labelled, each independently with probability p
    forecast_*    forecasts of the two losses, scenes x radii, made before the coin of the scene is tossed
    weights       2 x stakes x radii, with a total of at most 1, fixed before the first coin; see the functions below.
                  A dictionary of such arrays gives a dictionary of results.
    union         names in the dictionary for which a radius does not use the wealth at smaller radii (a union bound over the radii)

    With probability at least 1 - delta over the coins, every claim held at any time is true of the scenes up to that time.
    """
    if not isinstance(weights, dict):
        return held_radius(fdp, fnr, labelled, forecast_fdp, forecast_fnr, p, {0: weights}, limit, delta)[0]
    data = [np.asarray(x) for x in (fdp, forecast_fdp, fnr, forecast_fnr)]
    log_wealth, held = np.zeros((2, STAKES.size, data[0].shape[1])), {name: [] for name in weights}
    for start in range(0, len(labelled), BLOCK):
        at = slice(start, start + BLOCK)
        coins, ok = np.asarray(labelled[at], dtype=bool), dict.fromkeys(weights, True)
        for risk in (0, 1):
            losses, forecast = (x[at] for x in data[2 * risk:2 * risk + 2])
            total = {name: np.zeros(losses.shape) for name in weights}
            for j, (bet, floor) in enumerate(zip(*bets(p, limit))):
                step = log_factors(losses, coins, forecast, p, limit, bet, floor)
                step[0] += log_wealth[risk, j]
                path = np.cumsum(step, axis=0)
                log_wealth[risk, j] = path[-1]
                wealth = np.exp(np.minimum(path, LARGEST))
                for name, w in weights.items():
                    total[name] += w[risk, j] * wealth
            for name in weights:
                ok[name] = ok[name] & ((total[name] if name in union else np.cumsum(total[name], axis=1)) >= 1 / delta)
        for name in weights:
            held[name].append(_first(ok[name]))
    return {name: np.concatenate(parts) for name, parts in held.items()}


def _first(ok):
    """First column that is true in every row; the number of columns where there is none."""
    return np.where(ok.any(axis=1), ok.argmax(axis=1), ok.shape[1])


def true_radius(fdp, fnr, limit=LIMIT):
    """Smallest radius at which both running means are below the limit, after every scene. A smaller held radius is a false claim."""
    seen = np.arange(1, len(fdp) + 1)[:, None]
    return _first((np.cumsum(fdp, axis=0) / seen < limit) & (np.cumsum(fnr, axis=0) / seen < limit))


# ------------------------------------------------------------------ weights
def _per_radius(weight):
    """The same weight for both risks and all stakes."""
    return np.broadcast_to(weight / (2 * STAKES.size), (2, STAKES.size, weight.size)).copy()


def one_radius(column, radii=301):
    """All weight on one radius named in advance. The claim is then held while the mean wealth there is at least 2 / delta."""
    return _per_radius((np.arange(radii) == column).astype(float))


def equal_weights(radii=301):
    return _per_radius(np.full(radii, 1.0 / radii))


def centred_weights(column, radii=301, decay=0.8):
    """Half of the weight on a radius named in advance, the rest falling by the factor `decay` per step on either side."""
    distance = np.abs(np.arange(radii) - column)
    tail = np.where(distance > 0, decay ** (distance - 1.0), 0.0)
    return _per_radius(0.5 * (distance == 0) + 0.5 * tail / tail.sum())


def growth(losses, limit=LIMIT):
    """Logarithm of the factor by which a labelled scene multiplies the wealth if the forecast is `limit` (scenes x radii x stakes)."""
    return np.log1p(STAKES * (limit - np.asarray(losses, dtype=float)[:, :, None]) / (1 - limit))


def learned_weights(fdp, fnr, limit=LIMIT, delta=DELTA, seed=0, step=3, resamples=40, sizes=8, smallest=30, largest=480):
    """Weights learned from the labelled scenes of a prefix, with their losses at the chosen threshold. They need no named radius.

    The labelled scenes are resampled to `sizes` sample sizes between `smallest` and `largest`. On each resample, every radius and
    stake gets its share in the wealth at the smallest radius that equal weights would hold. The average share is the learned weight;
    it is mixed with one tenth of equal weights.
    """
    n, radii = np.shape(fdp)
    equal = equal_weights(radii)
    if n < 5:
        return equal
    used = np.arange(0, radii, step)
    rng = np.random.default_rng(seed)
    count = [rng.multinomial(size, np.full(n, 1 / n)) for size in np.unique(np.round(np.geomspace(smallest, largest, sizes)).astype(int))
             for _ in range(resamples)]
    # wealth of every stake on every resample (resamples x radii x stakes), with weights that are equal within a risk
    wealth = [np.exp(np.tensordot(np.array(count, dtype=float), growth(x[:, used], limit), axes=1)) / (used.size * STAKES.size)
              for x in (np.asarray(fdp), np.asarray(fnr))]
    held = [np.cumsum(w.sum(axis=2), axis=1) for w in wealth]
    shares = np.arange(1, 10) / 10                                                # of the FDP in the total weight
    position = [_first((held[0] * s >= 1 / delta) & (held[1] * (1 - s) >= 1 / delta)) for s in shares]
    best = int(np.argmin([x.sum() for x in position]))
    column, claims = position[best], position[best] < used.size
    if not claims.any():
        return equal
    reached = (np.arange(used.size) <= column[claims, None])[:, :, None]
    learned = np.zeros_like(equal)
    for risk, share in enumerate((shares[best], 1 - shares[best])):
        part = (wealth[risk][claims] * reached / held[risk][claims, column[claims]][:, None, None]).mean(axis=0)
        fine = np.repeat(part, step, axis=0)[:radii].T
        learned[risk] = share * fine / fine.sum()
    return 0.9 * learned + 0.1 * equal
