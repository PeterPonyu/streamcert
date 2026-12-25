"""Street video, from the public label file of MOT17 alone: one contiguous stretch certifies false claims, labels chosen by a coin do not.

    python scripts/mot17.py MOT17Labels.zip                      the failure: 100 random starting points for each of the three public detectors (minutes)
    python scripts/mot17.py MOT17Labels.zip stretches 1000       the same with all 1,000 starting points of the study (about an hour)
    python scripts/mot17.py MOT17Labels.zip streams 20           the repair: 20 passes over the frames in which a coin labels one frame in ten (minutes)
    python scripts/mot17.py MOT17Labels.zip tables FOLDER        saves the three matching tables in a folder (one minute)

It needs the package streamcert, which it also finds one folder up, and prints its results.

MOT17Labels.zip (10 MB, https://motchallenge.net/data/MOT17/) holds the boxes of the pedestrians and the detections of three detectors as text
files. No image is needed. The seven training sequences (5,316 frames) are read one after another in recording order, and one frame is one scene.

As in the benchmark's own evaluation of detections, the objects are the pedestrians that are visible to at least one half. People on vehicles,
people who do not move, mannequins and pictures of people, reflections and pedestrians that are hidden for the most part are neither objects nor
errors: a detection whose partner is one of them is left out. Partners are found by a one-to-one matching with the largest total overlap
(intersection over union), and only pairs with an overlap of at least 0.5 count. The scores of DPM are unbounded; the logistic function maps
them to (0, 1).

The failure. From a random starting point the next 15% of the frames choose the score threshold and the following 45% calibrate. The limit is
0.25 for the false discovery proportion and for the false negative rate, and the nominal error is 5%. A claim is false if one of the two means
over all 5,316 frames is above the limit. `streamcert.study.calibrations` explains the five kinds of calibration; "permuted" repeats the first
two on one random permutation of the frames.

The repair. A pass starts at a random frame, and a coin labels each frame with probability 0.1. The first quarter of the frames is for tuning.
Then a claim is held or not after every frame; it is false if it does not hold for the mean over all frames since the tuning part, labelled or
not. The radius of the claim is the one that random sampling typically reports, and the need of random sampling is the number of labels at which
it reports this radius or a smaller one in half of the draws (`streamcert.study.reference_radius`, from 512 draws).
"""
import io
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

SEQUENCES = ("02", "04", "05", "09", "10", "11", "13")
PEDESTRIAN, NEUTRAL = 1, (2, 7, 8, 12)            # 2 person on a vehicle, 7 person who does not move, 8 mannequin or picture, 12 reflection
LIMIT = 0.25
# detector -> name of its matching table, radius and need of random sampling
DETECTORS = {"SDP": ("mot17-train-sdp", 0.276, 22.9), "FRCNN": ("mot17-train-faster-rcnn", 0.483, 21.1), "DPM": ("mot17-train-dpm", 1.835, 82.1)}


# ------------------------------------------------------------------ from the label file to the matching tables
def rows(archive, name):
    with archive.open(name) as f:
        return np.loadtxt(io.TextIOWrapper(f), delimiter=",", ndmin=2)


def overlap(a, b):
    """Intersection over union of boxes given by left, top, width and height."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum((a[:, :2] + a[:, 2:])[:, None], (b[:, :2] + b[:, 2:])[None])
    inside = np.clip(high - low, 0, None).prod(axis=2)
    return inside / (a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - inside)


def centred(boxes):
    """Left, top, width, height -> centre x, centre y, width, height, angle 0."""
    return np.column_stack([boxes[:, :2] + boxes[:, 2:] / 2, boxes[:, 2:], np.zeros(len(boxes))])


def frames(archive, detector, visibility=0.5):
    """The scenes in the form of `MatchingTable.from_images`: ((boxes, scores, classes), (boxes, classes)) for every frame."""
    for sequence in SEQUENCES:
        folder = f"train/MOT17-{sequence}-{detector}"
        true, found = rows(archive, f"{folder}/gt/gt.txt"), rows(archive, f"{folder}/det/det.txt")
        length = next(int(line.split("=")[1]) for line in archive.read(f"{folder}/seqinfo.ini").decode().split() if line.startswith("seqLength"))
        counts = (true[:, 7] == PEDESTRIAN) & (true[:, 6] == 1) & (true[:, 8] >= visibility)
        neutral = np.isin(true[:, 7], NEUTRAL) | ((true[:, 7] == PEDESTRIAN) & ~counts)
        for number in range(1, length + 1):
            here, detections = true[:, 0] == number, found[found[:, 0] == number]
            objects, others = true[here & counts, 2:6], true[here & neutral, 2:6]
            share = overlap(detections[:, 2:6], np.vstack([objects, others]))
            row, column = linear_sum_assignment(np.where(share >= 0.5, share, 0.0), maximize=True)
            detections = np.delete(detections, row[(share[row, column] >= 0.5) & (column >= len(objects))], axis=0)
            score = 1 / (1 + np.exp(-detections[:, 6])) if detector == "DPM" else detections[:, 6]
            yield (centred(detections[:, 2:6]), score, np.zeros(len(detections), int)), (centred(objects), np.zeros(len(objects), int))


def table(archive, detector, visibility=0.5):
    """The matching table of one detector: both losses of every frame at every threshold and radius."""
    from streamcert import MatchingTable
    return MatchingTable.from_images(frames(archive, detector, visibility))


# ------------------------------------------------------------------ the failure and the repair
def seed(detector):
    return zlib.crc32(f"mot17-{detector.lower()}".encode())


def stretches(t, s, count):
    """Shares of the starting points that give a claim and that give a false one, for every kind of calibration."""
    from streamcert import study
    n = t.n_scenes
    starts, mixed = np.random.default_rng([134, s]).integers(0, n, 1000)[:count], np.random.default_rng([124, s]).permutation(n)
    tuning, calibration = study.split_sizes(n)
    claims, false = {}, {}

    def note(kind, threshold, column):
        claims[kind] = claims.get(kind, 0) + (column is not None)
        false[kind] = false.get(kind, 0) + (column is not None and max(loss[:, column].mean() for loss in t.losses(threshold)) > LIMIT)
    for i, start in enumerate(starts.tolist()):
        for kind, (threshold, column) in study.calibrations(t, start, [4100, s, i]).items():
            note(kind, threshold, column)
        read = mixed[(start + np.arange(tuning + calibration)) % n]
        threshold = study.choose_threshold(t, read[:tuning], calibration, LIMIT)
        losses = [loss[read[tuning:]] for loss in t.losses(threshold)]
        note("betting, permuted", threshold, study.certify_sample(*losses, LIMIT))
        note("means, permuted", threshold, study.certify_means(*losses, LIMIT))
    for kind in claims:
        print(f"    {kind:18s} {100 * claims[kind] / len(starts):5.1f}% give a claim, {100 * false[kind] / len(starts):5.1f}% a false one")


def streams(t, s, count, radius, need, p=0.1):
    """Labels to the claim and passes with a false claim, for one radius named in advance and for all radii with learned weights."""
    from streamcert import RADII, study
    reference = int(np.abs(RADII - radius).argmin())
    passes = [study.Pass.drawn(t, p, [14400, s, round(100 * p), *divmod(i, 50)]) for i in range(count)]
    held = [x.held(reference) for x in passes]
    print(f"    radius {radius}, need of random sampling {need} labels, median of {np.median([x.tuning.size for x in passes]):.0f} tuning labels")
    for name, words in (("one_radius", "this radius named in advance"), ("learned", "no radius named")):
        labels, _, _, false = zip(*(x.outcome(h[name], reference) for x, h in zip(passes, held)))
        print(f"    {words:29s} claimed in {100 * np.isfinite(labels).mean():5.1f}% of the passes, after a median of {np.median(labels):.0f} labels "
              f"({np.median(labels) / need:.2f} times the need); passes with a false claim: {sum(false)}")


def main(path, what="stretches", count="100"):
    with zipfile.ZipFile(path) as archive:
        for detector, (name, radius, need) in DETECTORS.items():
            t = table(archive, detector)
            if what == "tables":
                t.save(Path(count) / f"{name}.npz")
                continue
            print(f"{detector}: {t.n_scenes} frames, {t.objects.mean():.1f} pedestrians and {t.detections[0].mean():.1f} detections per frame, {count} {what}")
            stretches(t, seed(detector), int(count)) if what == "stretches" else streams(t, seed(detector), int(count), radius, need)
            sys.stdout.flush()


if __name__ == "__main__":
    sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[:2]]          # finds the package next to this script or one folder up
    if len(sys.argv) not in (2, 4) or sys.argv[2:3] not in ([], ["stretches"], ["streams"], ["tables"]):
        sys.exit(__doc__)
    main(*sys.argv[1:])
