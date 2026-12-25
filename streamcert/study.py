"""The experiments of the study on a MatchingTable: streams, random samples, contiguous stretches, runs of images and built streams.

Every function takes the seed or the generator that it uses, so that a recorded result can be repeated exactly.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammainc, gammaln, hyp1f1

from .certificates import (DELTA, LARGEST, LIMIT, STAKES, _first, bets, centred_weights, certify_sample, equal_weights, growth, held_radius,
                           learned_weights, log_factors, one_radius, true_radius)
from .matching import RADII
from .tuning import Forecast, choose_threshold, p_value

CERTIFICATES = ("one_radius", "centred", "learned", "union_bound")
OTHER_WEIGHTS = ("equal", "union_bound_equal", "centred_predicted", "union_bound_predicted")
ONE_RISK = ("plain_bets", "plain_bets_forecast", "larger_bets", "larger_bets_reference")
WEIGHT_SEED = (14001, 1)                          # of the resamples in the learned weights


# ------------------------------------------------------------------ streams
class Pass:
    """One pass over a stored data set as a stream, from the scene `start` on and around the end.

    The scenes up to `prefix` (a quarter of all by default) serve for tuning; the losses of the later ones are what a claim is about.
    """

    def __init__(self, table, start, coins, p, limit=LIMIT, prefix=None):
        n = table.n_scenes
        prefix = math.ceil(n / 4) if prefix is None else prefix
        order = (start + np.arange(n)) % n
        self.p, self.limit, self.coins = p, limit, coins[prefix:]
        self.tuning, later = order[:prefix][coins[:prefix]], order[prefix:]
        if not self.tuning.size:
            return                                                                          # nothing to tune on: no claim is made
        self.threshold = choose_threshold(table, self.tuning, round(p * (n - prefix)), limit)
        losses = np.hstack(table.losses(self.threshold))
        self.tuning_fdp, self.tuning_fnr = np.hsplit(losses[self.tuning], 2)
        self.fdp, self.fnr = np.hsplit(losses[later], 2)
        self.forecast_fdp, self.forecast_fnr = np.hsplit(Forecast(table.counts[self.tuning], losses[self.tuning])(table.counts[later]), 2)
        self.truth = true_radius(self.fdp, self.fnr, limit)

    @classmethod
    def drawn(cls, table, p, seed, limit=LIMIT, prefix=None):
        """A pass from a random starting point with independent coins."""
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, table.n_scenes))
        return cls(table, start, rng.random(table.n_scenes) < p, p, limit, prefix)

    def held(self, reference, names=CERTIFICATES, delta=DELTA):
        """Column of the smallest radius held after every scene, for the named certificates. `reference`: column of the named radius."""
        make = {"one_radius": lambda: one_radius(reference), "centred": lambda: centred_weights(reference),
                "learned": lambda: learned_weights(self.tuning_fdp, self.tuning_fnr, self.limit, delta, WEIGHT_SEED),
                "equal": equal_weights, "centred_predicted": lambda: centred_weights(self.predicted_radius(delta)),
                "union_bound": lambda: centred_weights(reference), "union_bound_equal": equal_weights,
                "union_bound_predicted": lambda: centred_weights(self.predicted_radius(delta))}
        return held_radius(self.fdp, self.fnr, self.coins, self.forecast_fdp, self.forecast_fnr, self.p, {name: make[name]() for name in names},
                           self.limit, delta, union=[name for name in names if name.startswith("union")])

    def predicted_radius(self, delta=DELTA):
        """The smallest radius that the labels of the prefix predict to be within reach of the stream."""
        labels = round(self.p * len(self.fdp))
        gain = [growth(x, self.limit).mean(axis=0).max(axis=1) for x in (self.tuning_fdp, self.tuning_fnr)]
        within = labels * np.minimum(*gain) >= math.log(4 / delta)
        return int(within.argmax()) if within.any() else RADII.size - 1

    def held_one_risk(self, reference, delta=DELTA):
        """The four certificates with the bar 1 / delta, each valid for one radius and one risk. The first three walk down the radii."""
        n, zero, held = len(self.fdp), np.zeros_like(self.fdp), {}
        plain = STAKES * self.p / (1 - self.p * self.limit), np.zeros(STAKES.size)
        larger = bets(self.p, self.limit)
        for name, (bet, floor), forecasts in (("plain_bets", plain, (zero, zero)), ("plain_bets_forecast", plain, (self.forecast_fdp, self.forecast_fnr)),
                                              ("larger_bets", larger, (self.forecast_fdp, self.forecast_fnr))):
            ok = np.ones((n, RADII.size), dtype=bool)
            for losses, forecast in zip((self.fdp, self.fnr), forecasts):
                total = np.zeros(losses.shape)
                for b, h in zip(bet, floor):
                    log_wealth = np.cumsum(log_factors(losses, self.coins, forecast, self.p, self.limit, b, h), axis=0)
                    total += np.exp(np.minimum(log_wealth, LARGEST))
                ok &= total / STAKES.size >= 1 / delta
            held[name] = RADII.size - np.logical_and.accumulate(ok[:, ::-1], axis=1).sum(axis=1)
        held["larger_bets_reference"] = np.where(ok[:, reference], reference, RADII.size)
        return held

    def outcome(self, held, reference):
        """(labels until a claim at the reference radius or less, labels until the first claim, column held at the end, false claim ever).

        Labels are counted after the prefix and are infinite if there is no such claim; the number of radii stands for no claim at the end.
        """
        labels = np.cumsum(self.coins)
        until = [int(labels[ok.argmax()]) if ok.any() else math.inf for ok in (held <= reference, held < RADII.size)]
        return *until, int(held[-1]), bool((held < self.truth).any())

    # ---- a published confidence sequence for the running mean
    def confidence_sequence(self, reference, cap=1.0, centre="forecast", rho=1.0, delta=DELTA):
        """Is the claim at the reference radius held after every scene, if each risk gets an empirical-Bernstein confidence sequence
        (Waudby-Smith et al. 2024, Theorem 2) at level delta / 2?

        cap     cap on the forecast of one minus the loss, as a share of the largest useful one; 0 means no forecast
        centre  the variance is measured around the "mean" of the earlier scenes or around the "forecast"
        rho     parameter of the gamma-exponential mixture
        """
        held = np.ones(len(self.fdp), dtype=bool)
        for loss, forecast in ((self.fdp[:, reference], self.forecast_fdp[:, reference]), (self.fnr[:, reference], self.forecast_fnr[:, reference])):
            y, t, widest = 1 - loss, np.arange(1, len(loss) + 1), cap * (1 / self.p - 1)
            c = np.minimum(1 - forecast, widest * self.p / (1 - self.p)) if cap else np.zeros_like(y)
            x = (c + self.coins * (y - c) / self.p) / (1 + widest)
            around = c / (1 + widest) if centre == "forecast" else np.minimum(np.append(0.5, np.cumsum(x)[:-1] / t[:-1]), 1 / (1 + widest))
            held &= log_mixture(np.cumsum(x) - t * (1 - self.limit) / (1 + widest), np.cumsum((x - around) ** 2), rho) >= math.log(2 / delta)
        return held


def log_mixture(total, variance, rho):
    """Logarithm of the integral of exp(u * total - psi(u) * variance) over u in (0, 1), psi(u) = -log(1 - u) - u, with a gamma law
    of shape and rate rho for 1 - u, truncated to (0, 1)."""
    b, x = variance + rho, total + variance + rho
    lead = rho * math.log(rho) - rho - gammaln(rho) - math.log(gammainc(rho, rho))
    with np.errstate(divide="ignore", invalid="ignore"):
        above = x - b * np.log(np.maximum(x, 1e-300)) + gammaln(b) + np.log(gammainc(b, np.maximum(x, 0.0)))
        below = np.log(np.maximum(hyp1f1(1.0, b + 1.0, np.minimum(x, 0.0)), 1e-300) / b)
    return lead + np.where(x > 0, above, below)


# ------------------------------------------------------------------ random sampling, the yardstick
def sample_sizes(largest):
    """14, 17, 20, ...: calibration sizes that grow by the factor 2 ** (1 / 4), and the largest one."""
    sizes, k = [], 0
    while round(14 * 2 ** (k / 4)) < largest:
        sizes.append(round(14 * 2 ** (k / 4)))
        k += 1
    return sizes + [largest] if largest >= 14 else []


def random_sample(table, tuning, sizes, seed, limit=LIMIT, delta=DELTA):
    """Draws scenes at random: `tuning` of them choose the threshold, the next m calibrate. Certified column for each m; the number of
    radii stands for no report."""
    order = np.random.default_rng(seed).permutation(table.n_scenes)
    threshold, rest = choose_threshold(table, order[:tuning], sizes[-1], limit), order[tuning:]
    fdp, fnr = (loss[rest[:sizes[-1]]] for loss in table.losses(threshold))
    columns = [certify_sample(fdp[:m], fnr[:m], limit, delta) for m in sizes]
    return [RADII.size if c is None else c for c in columns]


def size_at_half(sizes, share):
    """Sample size at which a share reaches one half, interpolated on the logarithm of the size; infinite if it never does."""
    for i, (m, s) in enumerate(zip(sizes, share)):
        if s >= 0.5:
            if i == 0:
                return float(m)
            before, low = sizes[i - 1], share[i - 1]
            return math.exp(math.log(before) + (0.5 - low) / (s - low) * (math.log(m) - math.log(before)))
    return math.inf


def reference_radius(sizes, reported):
    """The yardstick of a pair from its random samples (draws x sizes, as `random_sample` returns them).

    Returns the column of the reference radius, its need, and the need for a report at any radius. The reference radius is the median
    of the reported ones (the lower one of two) at the first size at which half of the draws report one.
    """
    reported = np.asarray(reported)
    any_radius = (reported < RADII.size).mean(axis=0)
    if any_radius.max() < 0.5:
        return None, math.inf, math.inf
    at = reported[:, (any_radius >= 0.5).argmax()]
    reference = int(np.percentile(at[at < RADII.size], 50, method="lower"))
    return reference, size_at_half(sizes, (reported <= reference).mean(axis=0)), size_at_half(sizes, any_radius)


# ------------------------------------------------------------------ one contiguous stretch
def split_sizes(n):
    """Scenes for tuning and for calibration: 15% and 45%."""
    return max(5, round(0.15 * n)), max(10, round(0.45 * n))


def stretch(table, order, start, limit=LIMIT):
    """Tunes on the 15% of the scenes from `start` on, calibrates on the next 45% and returns the certified column and where the claim
    is false: of the whole set, of the calibration scenes, of the scenes that were not read. None if there is no claim."""
    n = table.n_scenes
    tuning, calibration = split_sizes(n)
    read = order[(start + np.arange(tuning + calibration)) % n]
    losses = table.losses(choose_threshold(table, read[:tuning], calibration, limit))
    column = certify_sample(*(loss[read[tuning:]] for loss in losses), limit)
    if column is None:
        return None
    parts = np.arange(n), read[tuning:], np.setdiff1d(np.arange(n), read)
    return column, *(bool(max(loss[part, column].mean() for loss in losses) > limit) for part in parts)


def certify_means(fdp, fnr, limit=LIMIT, delta=DELTA):
    """Column of the smallest radius that a standard test certifies, or None: Learn then Test with the radii in a fixed order.

    It walks down the radii like `certify_sample`, but the Hoeffding-Bentkus test of each risk sees only the mean loss over the scenes.
    """
    failed = np.flatnonzero(np.maximum(*(p_value(loss.mean(axis=0), len(loss), limit) for loss in (fdp, fnr))) > delta)
    first = int(failed[-1]) + 1 if failed.size else 0
    return first if first < fdp.shape[1] else None


def calibrations(table, start, seed, limit=LIMIT, every=10):
    """Do other tests or other labels avoid the false claims of a contiguous stretch? Five calibrations that belong to one starting point.

    betting    as in `stretch`, in stored order: 15% of the scenes from `start` on tune, the next 45% calibrate
    means      the same threshold and scenes, but the standard test `certify_means`
    shuffled   the same threshold and scenes, but the calibration scenes in random order
    sparse     only every tenth scene of the stretch is labelled
    spread     every tenth scene of the whole set is labelled; a random quarter of them tunes, the others calibrate in random order

    Returns for each kind the number of the threshold and the certified column, or None.
    """
    n, rng = table.n_scenes, np.random.default_rng(seed)
    tuning, calibration = split_sizes(n)
    read = (start + np.arange(tuning + calibration)) % n
    tune, calibrate = read[:tuning], read[tuning:]

    def report(threshold, scenes, test=certify_sample):
        return threshold, test(*(loss[scenes] for loss in table.losses(threshold)), limit)

    def tuned(scenes, others):
        return report(choose_threshold(table, scenes, others.size, limit), others)

    threshold = choose_threshold(table, tune, calibration, limit)
    result = dict(betting=report(threshold, calibrate), means=report(threshold, calibrate, certify_means), shuffled=report(threshold, rng.permutation(calibrate)),
                  sparse=tuned(tune[::every], calibrate[::every]))
    labelled = rng.permutation(np.arange(int(rng.integers(every)), n, every))
    quarter = round(labelled.size / 4)
    return result | dict(spread=tuned(labelled[:quarter], labelled[quarter:]))


# ------------------------------------------------------------------ whole runs of images
def in_units(n, length):
    """Number of the unit of `length` consecutive images that each of n images belongs to; the last unit takes the remainder."""
    return np.minimum(np.arange(n) // length, max(1, n // length) - 1)


def draw_runs(table, run, units, seed, splits, limit=LIMIT):
    """Whole runs of `run` consecutive images are drawn at random, 15% of them for tuning and 45% for calibration, and the certificate
    counts units of consecutive images. One scene of the table must be one image.

    units: lengths of the units, divisors of `run`. For each: the certified column of every split, or None, and whether the claim is
    false of the whole set.
    """
    n = table.n_scenes
    of_run, in_unit = in_units(n, run), {b: in_units(n, b) for b in units}
    tables = {b: table.grouped(in_unit[b]) for b in units}
    draw, shuffle = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    tuning, calibration = split_sizes(of_run[-1] + 1)
    result = {b: [] for b in units}
    for _ in range(splits):
        order = draw.permutation(of_run[-1] + 1)
        tune, calibrate = (np.isin(of_run, part) for part in (order[:tuning], order[tuning:tuning + calibration]))
        for b in units:
            counted = np.unique(in_unit[b][calibrate])
            threshold = choose_threshold(tables[b], np.unique(in_unit[b][tune]), counted.size, limit)
            rows = shuffle.permutation(counted)
            column = certify_sample(*(loss[rows] for loss in tables[b].losses(threshold)), limit)
            false = column is not None and max(loss[:, column].mean() for loss in table.losses(threshold)) > limit
            result[b].append((column, bool(false)))
    return result


def dependence(table, limit=LIMIT, block=500):
    """(correlation of the losses of neighbouring images, variance of a mean over `block` consecutive images divided by that of a mean
    over as many random ones), for the risk that prevents a smaller radius, at the smallest radius at which the claim is true."""
    n = table.n_scenes
    losses = table.losses(choose_threshold(table, np.arange(n), split_sizes(n)[1], limit))
    means = np.array([loss.mean(axis=0) for loss in losses])
    column = int((means <= limit).all(axis=0).argmax())
    fdp, fnr = means[:, max(column - 1, 0)]
    y = losses[0 if fdp > fnr else 1][:, column]
    blocks = y[:n // block * block].reshape(-1, block)
    return float(np.corrcoef(y[:-1], y[1:])[0, 1]), float(block * blocks.mean(axis=1).var(ddof=1) / blocks.var(ddof=1))


# ------------------------------------------------------------------ streams built to keep the running mean at the limit
def built_stream(kind, scenes=1500, limit=LIMIT):
    """FDP (scenes x radii) of a stream whose running mean stays at or just above the limit at every radius below a boundary.

    "level": every loss there is the limit. "binary": every fourth scene has loss 1, the others 0. "moving": the same with a boundary
    that jumps twice. "slope": losses 0 or 1 whose mean falls by 0.002 per radius, through the limit. The FNR is 0 in all four.
    """
    column, scene = np.arange(RADII.size)[None, :], np.arange(scenes)[:, None]
    if kind == "level":
        return np.where(column < 150, limit, 0.0) * np.ones((scenes, 1))
    if kind == "slope":
        return (scene * 0.6180339887 % 1.0 < np.clip(limit + 0.002 * (150 - column), 0, 1)).astype(float)
    boundary = 150 if kind == "binary" else np.where(scene < scenes // 3, 60, np.where(scene < 2 * scenes // 3, 200, 120))
    return np.where((column < boundary) & (scene % 4 == 0), 1.0, 0.0)


def built_weights():
    """The four sets of weights that the built streams are read with: equal, centred on the boundary, on a radius below it, and centred
    just below it with 90% of the total on the FDP."""
    skewed = centred_weights(148) * np.array([1.8, 0.2])[:, None, None]
    return {"equal": equal_weights(), "centred on the 151st radius": centred_weights(150), "centred on the 121st radius": centred_weights(120),
            "centred on the 149th radius, 90% on the FDP": skewed}


def false_passes(kind, passes, seed, forecasts=(0.0, 0.5), p=0.1):
    """Number of passes over a built stream that ever hold a false claim, for each constant forecast and each set of weights."""
    fdp, weights = built_stream(kind), built_weights()
    fnr, rng = np.zeros_like(fdp), np.random.default_rng(seed)
    truth = _first(np.cumsum(fdp, axis=0) / np.arange(1, len(fdp) + 1)[:, None] < LIMIT - 1e-12)
    false = {(forecast, name): 0 for forecast in forecasts for name in weights}
    for forecast in forecasts:
        for _ in range(passes):
            held = held_radius(fdp, fnr, rng.random(len(fdp)) < p, np.full_like(fdp, forecast), fnr, p, weights)
            for name in weights:
                false[forecast, name] += int((held[name] < truth).any())
    return false
