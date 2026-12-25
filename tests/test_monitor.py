import numpy as np
import pytest

from streamcert import RADII, Forecast, MatchingTable, StreamMonitor, choose_threshold, held_radius, learned_weights, one_radius


def simulated_stream(rng, scenes, tiles=None):
    """Boxes of moving objects and of a detector that misses some and invents others."""
    def image():
        n = rng.poisson(3)
        true = np.column_stack([rng.uniform(0, 500, (n, 2)), rng.uniform(20, 40, (n, 2)), rng.uniform(-1, 1, n)])
        found = np.vstack([true[rng.random(n) < 0.95] + rng.normal(0, 1, 5) * [2, 2, 1, 1, 0.05], np.c_[rng.uniform(0, 500, (1, 2)), [[30, 30, 0]]]])
        scores = np.append(rng.uniform(0.4, 1, len(found) - 1), rng.uniform(0, 0.7))
        return (found, scores, np.zeros(len(found), int)), (true, np.zeros(n, int))
    if tiles is None:
        return [image() for _ in range(scenes)]
    split = [[image() for _ in range(tiles)] for _ in range(scenes)]
    return [([d for d, _ in scene], [o for _, o in scene]) for scene in split]


@pytest.mark.parametrize("radius, tiles", [(None, None), (0.3, None), (None, 2)])
def test_the_monitor_gives_the_claims_of_the_whole_stream_at_once(radius, tiles):
    rng, p, prefix = np.random.default_rng(6), 0.3, 100
    stream = simulated_stream(rng, 400, tiles)
    monitor, coins, online = StreamMonitor(p=p, radius=radius, seed=1), [], []
    for number, (detections, objects) in enumerate(stream):
        if number == prefix:
            monitor.start(later_scenes=300)
        coins.append(monitor.toss())
        claim = monitor.add(detections, objects if coins[-1] else None)
        online.append(claim.radius if claim else np.inf)

    images = stream if tiles is None else [tile for detections, objects in stream for tile in zip(detections, objects)]
    table = MatchingTable.from_images(images, None if tiles is None else np.repeat(np.arange(400), tiles))
    coins = np.array(coins)
    tuning, later = np.flatnonzero(coins[:prefix]), np.arange(prefix, 400)
    threshold = choose_threshold(table, tuning, round(p * 300))
    fdp, fnr = table.losses(threshold)
    forecast = np.hsplit(Forecast(table.counts[tuning], np.hstack([fdp, fnr])[tuning])(table.counts[later]), 2)
    weights = learned_weights(fdp[tuning], fnr[tuning]) if radius is None else one_radius(int(np.abs(RADII - radius).argmin()))
    held = held_radius(fdp[later], fnr[later], coins[later], *forecast, p, weights)
    assert online[:prefix] == [np.inf] * prefix
    assert np.array_equal(online[prefix:], np.append(RADII, np.inf)[held])
    assert np.isfinite(online).any()
    assert monitor.scenes == 300 and monitor.labels == coins[later].sum()
    if monitor.claim:
        assert monitor.claim.threshold == table.thresholds[threshold]


def test_the_monitor_refuses_labels_that_the_coin_did_not_choose():
    monitor, (detections, objects) = StreamMonitor(p=0.5, seed=0), simulated_stream(np.random.default_rng(7), 1)[0]
    with pytest.raises(RuntimeError):
        monitor.add(detections, objects)
    labelled = monitor.toss()
    with pytest.raises(ValueError):
        monitor.add(detections, None if labelled else objects)
    with pytest.raises(RuntimeError):
        monitor.toss()
