import math

import numpy as np
import pytest

from streamcert import RADII, MatchingTable, study


def easy_table(scenes=400):
    """One object and one detection per scene; three quarters are matched at radius 0, the others at 0.3 or 0.6."""
    rng = np.random.default_rng(8)
    radius = np.where(rng.random(scenes) < 0.75, 0.0, np.where(rng.random(scenes) < 0.5, 0.3, 0.6))
    number = np.arange(scenes)
    return MatchingTable(thresholds=[0.5], scene=number, objects=np.ones(scenes, int), detections=np.ones((1, scenes), int), image=number, radius=radius,
                         first=np.zeros(scenes, int), last=np.zeros(scenes, int))


def test_a_pass_repeats_from_its_seed_and_its_labels_count_after_the_prefix():
    table = easy_table()
    x, y = (study.Pass.drawn(table, 0.5, [1, 2]) for _ in range(2))
    assert x.tuning.size == y.tuning.size and np.array_equal(x.fdp, y.fdp) and len(x.fdp) == 300
    held = x.held(200)
    for name in study.CERTIFICATES:
        labels, first, column, false = x.outcome(held[name], 200)
        assert first <= labels <= x.coins.sum() and column <= 200 and not false
    assert set(x.held(200, study.OTHER_WEIGHTS)) == set(study.OTHER_WEIGHTS)


def test_one_risk_certificates_and_the_confidence_sequence_hold_after_enough_labels():
    x = study.Pass.drawn(easy_table(1200), 0.5, [3, 4])
    one = x.held_one_risk(240)
    assert set(one) == set(study.ONE_RISK) and all(held[-1] <= 240 for held in one.values())
    both = x.held(240, ("one_radius",))["one_radius"] <= 240
    sequence = x.confidence_sequence(240)
    assert sequence[-1] and both.argmax() <= sequence.argmax()


def test_the_yardstick():
    assert study.sample_sizes(30) == [14, 17, 20, 24, 28, 30] and study.sample_sizes(10) == []
    assert study.size_at_half([10, 40], [0.25, 0.75]) == pytest.approx(20)                    # half way on the logarithm
    assert study.size_at_half([10, 40], [0.1, 0.2]) == math.inf
    none = RADII.size
    draws = [[none, 90, 60], [none, 100, 70], [none, none, 80], [none, none, 90]]
    assert study.reference_radius([10, 20, 40], draws)[0] == 90
    assert study.reference_radius([10, 20, 40], np.full((4, 3), none)) == (None, math.inf, math.inf)


def test_a_stretch_misleads_where_the_stream_changes():
    """The first 60% of the scenes are perfect, the last 40% have no match below 1."""
    n = np.arange(500)
    table = MatchingTable(thresholds=[0.5], scene=n, objects=np.ones(500, int), detections=np.ones((1, 500), int), image=n,
                          radius=np.where(n < 300, 0.0, 1.0), first=np.zeros(500, int), last=np.zeros(500, int))
    column, whole, own, unread = study.stretch(table, n, 0)
    assert column == 0 and whole and unread and not own
    assert not study.stretch(table, np.random.default_rng(0).permutation(500), 0)[1]


def test_the_standard_test_agrees_with_the_mean_over_the_scenes_it_reads():
    losses = np.repeat([[0.9, 0.24, 0.2, 0.1, 0.0]], 200, axis=0)
    assert study.certify_means(losses, losses) == 3                                           # 0.2 is too close to the limit for 200 scenes
    assert study.certify_means(losses[:, :2], losses[:, :2]) is None


def test_only_labels_from_the_whole_set_avoid_the_false_claim_of_a_stretch():
    """The first 60% of the scenes are perfect, the last 40% have no match below 1."""
    n = np.arange(2000)
    table = MatchingTable(thresholds=[0.5], scene=n, objects=np.ones(2000, int), detections=np.ones((1, 2000), int), image=n,
                          radius=np.where(n < 1200, 0.0, 1.0), first=np.zeros(2000, int), last=np.zeros(2000, int))
    kinds = study.calibrations(table, 0, [5, 6])
    assert [kinds[k] for k in ("betting", "means", "shuffled", "sparse")] == [(0, 0)] * 4
    threshold, k = kinds["spread"]
    assert k is None or max(loss[:, k].mean() for loss in table.losses(threshold)) <= 0.25
    assert study.calibrations(table, 0, [5, 6]) == kinds


def test_runs_and_units():
    assert study.in_units(7, 3).tolist() == [0, 0, 0, 1, 1, 1, 1]
    result = study.draw_runs(easy_table(), 20, (1, 20), 9, 5)
    assert [len(v) for v in result.values()] == [5, 5] and not any(false for v in result.values() for _, false in v)
    correlation, ratio = study.dependence(easy_table(5000), block=50)
    assert abs(correlation) < 0.1 and 0.6 < ratio < 1.5
