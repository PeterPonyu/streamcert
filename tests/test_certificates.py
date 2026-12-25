import itertools

import numpy as np
import pytest

from streamcert import centred_weights, certify_sample, equal_weights, held_radius, learned_weights, one_radius, true_radius
from streamcert.certificates import STAKES, bets, betting_test, log_factors
from streamcert.study import false_passes


def falling(rng, scenes, radii=301):
    """Losses that fall with the radius."""
    return np.sort(rng.random((scenes, radii)) * rng.random((scenes, 1)), axis=1)[:, ::-1]


def test_betting_test_against_its_definition():
    rng = np.random.default_rng(0)
    for limit, delta in ((0.25, 0.05), (0.1, 0.01)):
        for _ in range(20):
            y = rng.beta(1, 9, 60)
            log_wealth, seen, squares, variance, rejected = 0.0, 0.5, 0.25, 0.25, False
            for t, x in enumerate(y, 1):
                bet = min(0.75 / (1 - limit), np.sqrt(2 * np.log(1 / delta) / (len(y) * variance)))
                log_wealth += np.log(1 + bet * (limit - x))
                rejected |= log_wealth >= np.log(1 / delta)
                seen += x
                squares += (x - seen / (t + 1)) ** 2
                variance = squares / (t + 1)
            assert betting_test(y[:, None], limit, delta)[0] == rejected


def test_a_sample_certifies_the_end_of_an_unbroken_walk():
    rng = np.random.default_rng(1)
    for _ in range(20):
        fdp, fnr = falling(rng, 80) * 0.6, falling(rng, 80) * 0.6
        ok, column = betting_test(fdp) & betting_test(fnr), 301
        while column > 0 and ok[column - 1]:
            column -= 1
        assert certify_sample(fdp, fnr) == (column if column < 301 else None)


def test_held_radius_against_the_wealth_written_out():
    rng, p = np.random.default_rng(2), 0.3
    fdp, fnr, h, g = (falling(rng, 150, 20) for _ in range(4))
    coins = rng.random(150) < p
    for weights, union in ((equal_weights(20), False), (centred_weights(7, 20), False), (one_radius(7, 20), False), (centred_weights(7, 20), True)):
        held = held_radius(fdp, fnr, coins, h, g, p, {"w": weights}, union=("w",) if union else ())["w"]
        wealth = np.ones((2, STAKES.size, 20))
        for t in range(150):
            for risk, (loss, forecast) in enumerate(((fdp, h), (fnr, g))):
                for j, c in enumerate(STAKES):
                    bet, floor = bets(p)[0][j], bets(p)[1][j]
                    f = np.maximum(forecast[t], floor)
                    estimate = f + (loss[t] - f) / p if coins[t] else f
                    wealth[risk, j] *= 1 + bet * (0.25 - estimate)
            total = (weights * wealth).sum(axis=1)
            enough = ((total if union else np.cumsum(total, axis=1)) >= 20).all(axis=0)
            assert held[t] == (np.flatnonzero(enough)[0] if enough.any() else 20)


@pytest.mark.parametrize("p", [0.1, 0.5])
def test_the_expected_wealth_of_a_stake_is_the_product_of_its_expected_factors(p):
    """The identity behind every guarantee, exactly: the mean over all 2^8 coin patterns."""
    rng = np.random.default_rng(3)
    loss, forecast = rng.random((8, 1)), rng.random((8, 1))
    for bet, floor in zip(*bets(p)):
        mean = 0.0
        for coins in itertools.product((False, True), repeat=8):
            factors = np.exp(log_factors(loss, coins, forecast, p, 0.25, bet, floor))
            assert factors.min() >= 0.02 - 1e-9
            mean += factors.prod() * p ** sum(coins) * (1 - p) ** (8 - sum(coins))
        assert mean == pytest.approx(np.prod(1 + bet * (0.25 - loss)))


def test_weights_have_total_one_and_beat_the_union_bound():
    rng = np.random.default_rng(4)
    fdp, fnr = falling(rng, 400) * 0.5, falling(rng, 400) * 0.5
    coins, zero = rng.random(400) < 0.2, np.zeros_like(fdp)
    learned = learned_weights(fdp[:40], fnr[:40])
    weights = {"learned": learned, "centred": centred_weights(100), "equal": equal_weights(), "one": one_radius(100)}
    for w in weights.values():
        assert w.min() >= 0 and w.sum() == pytest.approx(1)
    ours = held_radius(fdp, fnr, coins, zero, zero, 0.2, weights)
    union = held_radius(fdp, fnr, coins, zero, zero, 0.2, weights, union=tuple(weights))
    for name in weights:
        assert (ours[name] <= union[name]).all()
    assert (ours["learned"] < 301).any()


def test_a_certificate_errs_in_at_most_5_percent_of_the_passes():
    """A stream whose running mean never falls below the limit at the first 12 of 20 radii. Of 400 passes 20 may err on average; 36 or more have
    a probability below 0.1%."""
    scenes, passes, rng = 400, 400, np.random.default_rng(5)
    fdp = np.where((np.arange(20) < 12) & (np.arange(scenes)[:, None] % 4 == 0), 1.0, 0.0)
    fnr, forecast = np.zeros_like(fdp), np.full_like(fdp, 0.5)
    weights = {"equal": equal_weights(20), "centred": centred_weights(11, 20), "one": one_radius(11, 20)}
    false = dict.fromkeys(weights, 0)
    for _ in range(passes):
        held = held_radius(fdp, fnr, rng.random(scenes) < 0.2, forecast, forecast, 0.2, weights)
        for name in weights:
            false[name] += (held[name] < 12).any()
    assert 0 < max(false.values()) < 36


def test_the_built_streams_of_the_study():
    for kind in ("level", "binary", "moving", "slope"):
        assert max(false_passes(kind, 1, [5, 0], forecasts=(0.5,)).values()) <= 1


def test_true_radius():
    fdp = np.array([[0.4, 0.2, 0.0], [0.4, 0.4, 0.0]])
    assert true_radius(fdp, np.zeros_like(fdp)).tolist() == [1, 2]
    assert true_radius(np.ones((2, 3)), np.zeros((2, 3))).tolist() == [3, 3]
