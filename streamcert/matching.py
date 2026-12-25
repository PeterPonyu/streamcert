"""From detections and true objects to the two losses of a scene.

A detection may be paired with an object of its class if their distance is at most a radius r, one to one. The more pairs, the smaller
both losses: the false discovery proportion (FDP), the share of detections without an object, and the false negative rate (FNR), the
share of objects without a detection. `matching_radii` finds the radii at which the largest matching grows; they give the losses at
every radius at once. `MatchingTable` keeps them for a data set and all score thresholds, without images or boxes.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

RADII = np.concatenate([np.linspace(0.0, 0.75, 251), np.linspace(0.75, 2.5, 51)[1:]])     # 0, 0.003, ..., 0.75, 0.785, ..., 2.5
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 37), 3)
FAR = 5.0                                         # a match at a larger distance is stored with an infinite radius
COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10


# ------------------------------------------------------------------ distances
def box_distance(detections, objects):
    """Gaussian Wasserstein distance between rotated boxes, divided by the geometric mean side of the detected box.

    Boxes are rows (centre x, centre y, width, height, angle in radians); an upright box has angle 0. Result: detections x objects.
    For a box that is only shifted, the distance is the length of the shift in units of that side.
    """
    d, o = (np.asarray(b, dtype=float).reshape(-1, 5) for b in (detections, objects))

    def covariance(b):                            # of the Gaussian that stands for a box: xx, xy, yy
        c, s, u, v = np.cos(b[:, 4]), np.sin(b[:, 4]), b[:, 2] ** 2 / 4, b[:, 3] ** 2 / 4
        return u * c * c + v * s * s, (u - v) * s * c, u * s * s + v * c * c

    (dxx, dxy, dyy), (oxx, oxy, oyy) = covariance(d), covariance(o)
    area_d, area_o = d[:, 2] * d[:, 3], o[:, 2] * o[:, 3]
    product = np.outer(dxx, oxx) + 2 * np.outer(dxy, oxy) + np.outer(dyy, oyy)                   # trace of the product
    root = np.sqrt(np.maximum(product + np.outer(area_d, area_o) / 8, 0.0))                      # trace of its square root
    shift = ((d[:, None, :2] - o[None, :, :2]) ** 2).sum(axis=2)
    squared = shift + (dxx + dyy)[:, None] + (oxx + oyy)[None, :] - 2 * root
    return np.sqrt(np.maximum(squared, 0.0)) / np.sqrt(area_d)[:, None]


def pose_distance(detections, objects, areas, sigmas=COCO_SIGMAS):
    """One minus the object keypoint similarity of COCO.

    detections: n x k x 2 keypoints. objects: m x k x 3, where the third number is above 0 if the keypoint is labelled; every object
    needs a labelled keypoint. areas: the m object areas. Result: n x m.
    """
    d, o = np.asarray(detections, dtype=float), np.asarray(objects, dtype=float)
    labelled = o[..., 2] > 0
    squared = ((d[:, None] - o[None, :, :, :2]) ** 2).sum(axis=3)
    scale = 2 * (2 * sigmas) ** 2 * (np.asarray(areas, dtype=float)[:, None] + np.spacing(1))
    return 1 - (np.exp(-squared / scale) * labelled).sum(axis=2) / labelled.sum(axis=1)


# ------------------------------------------------------------------ the largest one-to-one matching
def _linked(start, linked, partner, neighbours):
    """Adds to `linked` the vertices of one side that alternating paths of admitted and matched pairs link to those in `start`."""
    linked.update(start)
    queue = list(start)
    for vertex in queue:
        for other in neighbours[vertex]:
            following = partner[other]
            if following >= 0 and following not in linked:
                linked.add(following)
                queue.append(following)
    return linked


def _free_end(start, partner, neighbours):
    """An alternating path from `start` to an unmatched vertex of the same side, as the list of pairs that it creates."""
    came_from, queue = {start: None}, [start]
    for vertex in queue:
        if partner[vertex] < 0:
            path = []
            while came_from[vertex] is not None:
                path.append((partner[came_from[vertex]], vertex))
                vertex = came_from[vertex]
            return path
        for following in neighbours[partner[vertex]]:
            if following not in came_from:
                came_from[following] = vertex
                queue.append(following)


def matching_radii(distance):
    """Radii at which the largest one-to-one matching between the rows and the columns of a distance matrix grows, in ascending order.

    Pairs are admitted from near to far. An admitted pair enlarges the largest matching by one exactly if it links, along paths that
    alternate between matched and admitted pairs, an unmatched row to an unmatched column.
    """
    distance = np.asarray(distance, dtype=float)
    n, m = distance.shape
    column_of, row_of = [-1] * n, [-1] * m
    columns, rows = [[] for _ in range(n)], [[] for _ in range(m)]
    to_row, to_column = set(range(n)), set(range(m))         # rows linked to an unmatched row, columns linked to an unmatched column
    radii = []
    for place in np.argsort(distance, axis=None, kind="stable").tolist():
        if len(radii) == min(n, m):
            break
        i, j = divmod(place, m)
        columns[i].append(j)
        rows[j].append(i)
        if i in to_row and j in to_column:
            new = _free_end(j, row_of, columns) + [pair[::-1] for pair in _free_end(i, column_of, rows)] + [(i, j)]
            for row, column in new:
                column_of[row], row_of[column] = column, row
            radii.append(float(distance[i, j]))
            to_row = _linked([r for r in range(n) if column_of[r] < 0], set(), row_of, columns)
            to_column = _linked([c for c in range(m) if row_of[c] < 0], set(), column_of, rows)
        elif i in to_row:
            _linked([row_of[j]], to_row, row_of, columns)
        elif j in to_column:
            _linked([column_of[i]], to_column, column_of, rows)
    return np.array(radii)


def image_radii(detections, objects, threshold, distance=box_distance):
    """`matching_radii` of one image for the detections with a score of at least `threshold`, over all classes, in ascending order.

    detections: (boxes, scores, classes); objects: (boxes, classes). `distance(boxes, boxes)` returns detections x objects.
    """
    boxes, scores, classes = (np.asarray(v) for v in detections)
    true_boxes, true_classes = (np.asarray(v) for v in objects)
    kept, radii = scores >= threshold, [np.zeros(0)]
    for c in np.intersect1d(classes[kept], true_classes):
        radii.append(matching_radii(distance(boxes[kept & (classes == c)], true_boxes[true_classes == c])))
    return np.sort(np.concatenate(radii))


# ------------------------------------------------------------------ a data set
class MatchingTable:
    """The matchings of a detector on a list of images, for all score thresholds and radii.

    thresholds   score thresholds, ascending
    scene        number of the scene (0, 1, ...) that each image belongs to; the tiles of a large image share a number
    objects      objects per image
    detections   thresholds x images, the detections with a score at or above the threshold
    image, radius, first, last
                 one row for each growth of a matching: at the thresholds number `first` to `last`, the largest matching of `image`
                 grows by one pair at `radius`
    """

    FIELDS = ("thresholds", "scene", "objects", "detections", "image", "radius", "first", "last")

    def __init__(self, **fields):
        for name in self.FIELDS:
            setattr(self, name, np.asarray(fields[name]))
        self.n_images, self.n_scenes = self.scene.size, int(self.scene.max()) + 1
        self.tiles = np.bincount(self.scene, minlength=self.n_scenes)
        self._place = self.image.astype(np.int64)
        self.losses = lru_cache(maxsize=8)(self.losses)           # studies ask for the same few thresholds many times

    @classmethod
    def from_matches(cls, thresholds, scene, objects, detections, image, threshold, radius):
        """Builds the table from one row per image, threshold and matched pair."""
        order = np.lexsort((threshold, radius, image))
        image, threshold, radius = image[order], threshold[order], radius[order]
        new = np.ones(image.size, dtype=bool)
        new[1:] = (image[1:] != image[:-1]) | (radius[1:] != radius[:-1]) | (threshold[1:] != threshold[:-1] + 1)
        ends = np.append(np.flatnonzero(new)[1:] - 1, image.size - 1) if image.size else np.zeros(0, dtype=int)
        return cls(thresholds=thresholds, scene=scene, objects=objects, detections=detections, image=image[new], radius=radius[new],
                   first=threshold[new], last=threshold[ends])

    @classmethod
    def from_images(cls, images, scene=None, thresholds=THRESHOLDS, distance=box_distance):
        """Builds the table from pairs (detections, objects) as `image_radii` takes them. Without `scene`, every image is a scene."""
        objects, detections, rows = [], [], []
        for number, (found, true) in enumerate(images):
            scores = np.asarray(found[1], dtype=float)
            objects.append(len(true[1]))
            detections.append([int((scores >= t).sum()) for t in thresholds])
            for k, t in enumerate(thresholds):
                if k == 0 or detections[-1][k] != detections[-1][k - 1]:                  # otherwise the detections are the same
                    radii = image_radii(found, true, t, distance)
                rows.append(np.column_stack([np.full(radii.size, number), np.full(radii.size, k), np.where(radii > FAR, np.inf, radii)]))
        rows = np.concatenate(rows)
        return cls.from_matches(np.asarray(thresholds), np.arange(len(objects)) if scene is None else scene, np.array(objects),
                                np.array(detections).T, rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2])

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{name: z[name] for name in cls.FIELDS})

    def save(self, path):
        np.savez_compressed(path, **{name: getattr(self, name) for name in self.FIELDS})

    @property
    def counts(self):
        """Mean number of detections per image of each scene (scenes x thresholds). Needs no labels."""
        total = np.stack([np.bincount(self.scene, weights=d, minlength=self.n_scenes) for d in self.detections], axis=1)
        return total / self.tiles[:, None]

    def grouped(self, scene):
        """The same images with other scenes: `scene` gives the new number of the scene of every image."""
        return MatchingTable(**{name: getattr(self, name) for name in self.FIELDS} | {"scene": scene})

    def losses(self, threshold):
        """FDP and FNR of every scene at every radius of RADII for the threshold of this number: two arrays, scenes x radii."""
        at = (self.first <= threshold) & (threshold <= self.last)
        column = np.searchsorted(RADII, self.radius[at])
        inside = column < RADII.size
        place = self._place[at][inside] * RADII.size + column[inside]
        matched = np.bincount(place, minlength=self.n_images * RADII.size).reshape(self.n_images, RADII.size).cumsum(axis=1)
        return tuple(self._per_scene(np.where(n[:, None] > 0, 1 - matched / np.maximum(n, 1)[:, None], 0.0))
                     for n in (self.detections[threshold].astype(int), self.objects.astype(int)))

    def _per_scene(self, loss):
        if self.n_scenes == self.n_images:
            return loss[np.argsort(self.scene)]
        total = np.zeros((self.n_scenes, loss.shape[1]))
        np.add.at(total, self.scene, loss)
        return total / self.tiles[:, None]

    def mean_losses(self, scenes):
        """The two mean losses over some scenes as step functions of the radius, one triple (steps, fdp, fnr) for each threshold.

        fdp[0] is the mean below steps[0], and fdp[j] the mean from steps[j - 1] on; the same for fnr.
        """
        weight = np.zeros(self.n_scenes)
        weight[scenes] = 1.0 / len(scenes)
        weight = weight[self.scene] / self.tiles[self.scene]
        rows = np.flatnonzero(weight[self._place] > 0)
        image, radius, first, last = self._place[rows], self.radius[rows], self.first[rows], self.last[rows]
        for k in range(len(self.thresholds)):
            at = (first <= k) & (k <= last)
            steps, step = np.unique(radius[at], return_inverse=True)
            means = []
            for n in (self.detections[k], self.objects):
                gain = np.bincount(step, weights=weight[image[at]] / n[image[at]], minlength=steps.size)
                means.append(np.clip(weight[n > 0].sum() - np.append(0.0, np.cumsum(gain)), 0.0, 1.0))
            yield steps, *means
