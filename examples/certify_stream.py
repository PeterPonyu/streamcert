"""Certifies a detector on a simulated stream that slowly gets harder. Then it shows what labels from one stretch would have claimed.

    python examples/certify_stream.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # works without installation
from streamcert import RADII, MatchingTable, StreamMonitor, certify_sample, choose_threshold

SCENES, PREFIX, P = 6000, 1500, 0.1


def scene(rng, hardness):
    """The output of an imperfect detector (boxes, scores, classes) and the true objects (boxes, classes) of one scene.

    Boxes are (centre x, centre y, width, height, angle). With growing hardness more objects are missed and boxes are less exact.
    """
    n = rng.poisson(5)
    true = np.column_stack([rng.uniform(0, 1000, (n, 2)), rng.uniform(35, 45, n), rng.uniform(15, 20, n), rng.uniform(-1.5, 1.5, n)])
    found = true[rng.random(n) < 0.95 - 0.45 * hardness]
    found = found + rng.normal(0, 1, found.shape) * [2 + 4 * hardness, 2 + 4 * hardness, 1.5, 1, 0.05]
    ghosts = np.column_stack([rng.uniform(0, 1000, (rng.poisson(0.4), 2))])
    ghosts = np.column_stack([ghosts, np.tile([40, 18, 0], (len(ghosts), 1))])
    scores = np.concatenate([rng.beta(8, 3, len(found)), rng.beta(3, 5, len(ghosts))])
    return (np.vstack([found, ghosts]), scores, np.zeros(len(scores), int)), (true, np.zeros(n, int))


rng = np.random.default_rng(0)
stream = [scene(rng, 0.4 * t / SCENES) for t in range(SCENES)]

# ---- the stream certificate: a coin chooses the scenes to label
monitor, claims = StreamMonitor(p=P, seed=1), []
for number, (detections, objects) in enumerate(stream):
    if number == PREFIX:
        monitor.start(later_scenes=SCENES - PREFIX)                   # the labels of the prefix choose the threshold and the weights
    labelled = monitor.toss()
    claims.append(monitor.add(detections, objects if labelled else None))

# ---- the simulation knows every object, so every claim can be checked
table = MatchingTable.from_images(stream)
threshold = int(np.argmin(np.abs(table.thresholds - monitor.claim.threshold)))
fdp, fnr = (np.cumsum(loss[PREFIX:], axis=0) for loss in table.losses(threshold))
false = 0
for claim in claims:
    if claim:
        at = claim.scenes - 1, int(np.abs(RADII - claim.radius).argmin())
        false += max(fdp[at], fnr[at]) / claim.scenes >= 0.25
first = next(c for c in claims if c)
print(f"Labels from a coin (p = {P}), claims about all scenes since the prefix:")
for c in (first, *claims[PREFIX + 999::1000], claims[-1]):
    at = c.scenes - 1, int(np.abs(RADII - c.radius).argmin())
    print(f"  after {c.scenes:4d} scenes, {c.labels:3d} labelled: FDP and FNR below 25% at radius {c.radius:.3f}   (true: "
          f"{100 * fdp[at] / c.scenes:.0f}% and {100 * fnr[at] / c.scenes:.0f}%)")
print(f"  {sum(c is not None for c in claims)} scenes with a claim, {false} false claims")

# ---- the usual certificate on one labelled stretch at the start
tuning, calibration = np.arange(900), np.arange(900, 3600)
threshold = choose_threshold(table, tuning, calibration.size)
fdp, fnr = table.losses(threshold)
column = certify_sample(fdp[calibration], fnr[calibration])
print(f"Labels from one stretch ({len(tuning) + len(calibration)} scenes in a row):")
print(f"  FDP and FNR below 25% at radius {RADII[column]:.3f}   (true for the whole stream: {100 * fdp[:, column].mean():.0f}% and "
      f"{100 * fnr[:, column].mean():.0f}%)")
