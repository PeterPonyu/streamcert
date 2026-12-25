"""A certificate for a running stream, scene by scene."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .certificates import DELTA, LARGEST, LIMIT, STAKES, bets, learned_weights, log_factors, one_radius
from .matching import RADII, THRESHOLDS, MatchingTable, box_distance
from .tuning import Forecast, choose_threshold


class Claim(NamedTuple):
    """Over the `scenes` scenes since the prefix, labelled or not, the mean FDP and the mean FNR of the detections with a score of at
    least `threshold` are both below the limit, if a detection may be `radius` away from its object."""

    radius: float
    threshold: float
    scenes: int
    labels: int


class StreamMonitor:
    """Certifies a detector on a stream of scenes of which a coin chooses the ones to label.

        monitor = StreamMonitor(p=0.1, seed=1)
        for number, scene in enumerate(stream):
            if number == 2000:
                monitor.start(later_scenes=6000)              # the first 2,000 scenes were the tuning prefix
            detections = detector(scene)                      # (boxes, scores, classes)
            objects = annotate(scene) if monitor.toss() else None      # (boxes, classes), only if the coin asks for them
            claim = monitor.add(detections, objects)          # None, or the claim that holds now

    With probability at least 1 - delta, no claim that is ever returned is false. For this the coin alone may decide which scenes
    are labelled. Everything else may depend on the past: when to look, when to stop, and even the scenes themselves.

    p           probability that a scene is labelled
    limit       limit for both mean losses
    radius      a radius named in advance (the nearest one of the grid is used). The claim is then about this radius only and comes
                earlier; by default it is about the smallest radius that can be certified
    distance    distance(boxes, boxes) -> detections x objects; the default takes rotated boxes (x, y, width, height, angle)
    A scene that is cut into tiles is given as two lists, one entry per tile; its losses are the means over the tiles.
    """

    def __init__(self, p=0.1, limit=LIMIT, delta=DELTA, radius=None, seed=None, thresholds=THRESHOLDS, distance=box_distance):
        self.p, self.limit, self.delta, self.radius = p, limit, delta, radius
        self.thresholds, self.distance = np.asarray(thresholds), distance
        self.scenes = self.labels = 0
        self.claim = None
        self._rng, self._coin, self._prefix, self._weights = np.random.default_rng(seed), None, [], None

    def toss(self):
        """Tosses the coin of the next scene; True means that it must be labelled."""
        if self._coin is not None:
            raise RuntimeError("the coin of this scene was tossed already; call add() first")
        self._coin = bool(self._rng.random() < self.p)
        return self._coin

    def add(self, detections, objects=None):
        """Takes the detections of the scene, and its objects if the coin asked for them. Returns the claim that holds now, or None."""
        if self._coin is None:
            raise RuntimeError("call toss() before add()")
        if self._coin != (objects is not None):
            raise ValueError("objects must be given exactly when toss() returned True")
        coin, self._coin = self._coin, None
        tiles = self._tiles(detections, objects)
        if self._weights is None:
            if coin:
                self._prefix.append(tiles)
            return None
        self.scenes += 1
        self.labels += coin
        forecast = self._forecast(self._counts(tiles))[0].reshape(2, -1)
        losses = np.stack(self._table([tiles], self.thresholds[[self._threshold]]).losses(0))[:, 0] if coin else forecast
        for j, (bet, floor) in enumerate(zip(*bets(self.p, self.limit))):
            self._log_wealth[:, j] += log_factors(losses, [coin, coin], forecast, self.p, self.limit, bet, floor)
        total = np.cumsum((self._weights * np.exp(np.minimum(self._log_wealth, LARGEST))).sum(axis=1), axis=1)
        held = np.flatnonzero((total >= 1 / self.delta).all(axis=0))
        self.claim = None
        if held.size:
            self.claim = Claim(float(RADII[held[0]]), float(self.thresholds[self._threshold]), self.scenes, self.labels)
        return self.claim

    def start(self, later_scenes):
        """Ends the prefix: its labels choose the threshold and fit the forecasts and the weights.

        `later_scenes` is the number of scenes still expected. It serves for tuning only; the stream may be shorter or longer.
        """
        if self._weights is not None or self._coin is not None:
            raise RuntimeError("start() must be called once, between two scenes")
        if not self._prefix:
            raise ValueError("the prefix has no labelled scene")
        table = self._table(self._prefix, self.thresholds)
        self._threshold = choose_threshold(table, np.arange(table.n_scenes), max(1, round(self.p * later_scenes)), self.limit, self.delta)
        fdp, fnr = table.losses(self._threshold)
        self._forecast = Forecast(table.counts, np.hstack([fdp, fnr]))
        if self.radius is None:
            self._weights = learned_weights(fdp, fnr, self.limit, self.delta)
        else:
            self._weights = one_radius(int(np.abs(RADII - self.radius).argmin()), RADII.size)
        self._log_wealth = np.zeros((2, STAKES.size, RADII.size))

    @staticmethod
    def _tiles(detections, objects):
        """The scene as a list of tiles (detections, objects)."""
        if isinstance(detections, list):
            return list(zip(detections, objects if objects is not None else [None] * len(detections), strict=True))
        return [(detections, objects)]

    def _counts(self, tiles):
        scores = [np.asarray(found[1], dtype=float) for found, _ in tiles]
        return np.mean([[(s >= t).sum() for t in self.thresholds] for s in scores], axis=0)[None]

    def _table(self, scenes, thresholds):
        tiles = [tile for scene in scenes for tile in scene]
        number = np.repeat(np.arange(len(scenes)), [len(scene) for scene in scenes])
        return MatchingTable.from_images(tiles, number, thresholds, self.distance)
