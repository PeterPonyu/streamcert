import itertools

import numpy as np
import pytest
from scipy.linalg import sqrtm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from streamcert import RADII, MatchingTable, box_distance, matching_radii, pose_distance


def boxes(rng, n):
    return np.column_stack([rng.uniform(0, 100, (n, 2)), rng.uniform(5, 40, (n, 2)), rng.uniform(-3, 3, n)])


def largest_matching(allowed):
    return int((maximum_bipartite_matching(csr_matrix(allowed), perm_type="column") >= 0).sum())


def test_radii_give_the_size_of_the_largest_matching():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n, m = rng.integers(1, 9, 2)
        distance = np.round(rng.random((n, m)), 1)                                           # many ties
        radii = matching_radii(distance)
        assert (np.diff(radii) >= 0).all()
        for r in np.unique(distance):
            assert (radii <= r).sum() == largest_matching(distance <= r)


def test_box_distance_is_the_wasserstein_distance_of_two_gaussians():
    rng = np.random.default_rng(1)
    a, b = boxes(rng, 5), boxes(rng, 4)

    def gaussian(box):
        c, s = np.cos(box[4]), np.sin(box[4])
        turn = np.array([[c, -s], [s, c]])
        return box[:2], turn @ np.diag(box[2:4] ** 2 / 4) @ turn.T
    for i, j in itertools.product(range(5), range(4)):
        (p, u), (q, v) = gaussian(a[i]), gaussian(b[j])
        root = np.real(sqrtm(u))
        squared = ((p - q) ** 2).sum() + np.trace(u + v - 2 * np.real(sqrtm(root @ v @ root)))
        assert box_distance(a, b)[i, j] == pytest.approx(np.sqrt(squared) / np.sqrt(a[i, 2] * a[i, 3]))


def test_a_shifted_box_is_as_far_as_the_shift():
    box = np.array([[10, 20, 16, 4, 0.7]])
    assert box_distance(box + [[3, 4, 0, 0, 0]], box)[0, 0] == pytest.approx(5 / 8)


def test_pose_distance():
    pose = np.random.default_rng(2).uniform(0, 100, (1, 17, 2))
    truth = np.concatenate([pose, np.ones((1, 17, 1))], axis=2)
    truth[0, 5:, 2] = 0                                                                      # twelve keypoints without a label
    moved = pose.copy()
    moved[0, 5:] += 1000
    assert pose_distance(moved, truth, [900.0])[0, 0] == pytest.approx(0)
    assert pose_distance(moved + 1000, truth, [900.0])[0, 0] == pytest.approx(1)


def random_images(rng, count):
    images = []
    for _ in range(count):
        n, m = rng.integers(0, 7, 2)
        images.append(((boxes(rng, n), rng.random(n), rng.integers(0, 2, n)), (boxes(rng, m), rng.integers(0, 2, m))))
    return images


def test_losses_of_a_table(tmp_path):
    rng = np.random.default_rng(3)
    images, thresholds = random_images(rng, 40), np.array([0.1, 0.4, 0.8])
    table = MatchingTable.from_images(images, thresholds=thresholds)
    table.save(tmp_path / "table.npz")
    table = MatchingTable.load(tmp_path / "table.npz")
    for k, t in enumerate(thresholds):
        fdp, fnr = table.losses(k)
        steps, mean_fdp, mean_fnr = list(table.mean_losses(np.arange(40)))[k]
        for r in (0, 100, 200, 300):
            for i, ((found, scores, classes), (true, true_classes)) in enumerate(images):
                kept = scores >= t
                matched = sum(largest_matching(box_distance(found[kept & (classes == c)], true[true_classes == c]) <= RADII[r]) for c in (0, 1))
                assert fdp[i, r] == pytest.approx(1 - matched / kept.sum() if kept.any() else 0)
                assert fnr[i, r] == pytest.approx(1 - matched / len(true) if len(true) else 0)
            at = np.searchsorted(steps, RADII[r], side="right")
            assert mean_fdp[at] == pytest.approx(fdp[:, r].mean()) and mean_fnr[at] == pytest.approx(fnr[:, r].mean())


def test_a_scene_takes_the_mean_over_its_tiles():
    images = random_images(np.random.default_rng(4), 12)
    single = MatchingTable.from_images(images, thresholds=[0.3])
    tiled = single.grouped(np.arange(12) // 3)
    for one, three in zip(single.losses(0), tiled.losses(0)):
        assert np.allclose(one.reshape(4, 3, -1).mean(axis=1), three)
    assert np.allclose(tiled.counts[:, 0], single.counts[:, 0].reshape(4, 3).mean(axis=1))
