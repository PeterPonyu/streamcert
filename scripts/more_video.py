"""Two more sets of street video, MOT15 and MOT20, with the functions of mot17.py: the failure on contiguous stretches and the repair by coin labels.

    python scripts/more_video.py MOT20Labels.zip                      the failure: 100 random starting points (minutes)
    python scripts/more_video.py 2DMOT2015Labels.zip stretches 1000   all 1,000 starting points of the study
    python scripts/more_video.py 2DMOT2015Labels.zip streams 20       the repair: 20 passes in which a coin labels one frame in ten

The label files are 2DMOT2015Labels.zip (4 MB, https://motchallenge.net/data/2D_MOT_2015/) and MOT20Labels.zip (19 MB, https://motchallenge.net/data/MOT20/).
MOT15 is read twice: all 11 recordings, and the seven that are not films of MOT17. Its scores have no upper end and become ranks among all detections of
the set; its file has no classes, so every box marked for evaluation is an object. MOT20 gives no confidence: all its detections count.
"""
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[:2]]          # finds mot17.py and the package
import mot17  # noqa: E402

SHARED = ("ADL-Rundle-6", "ADL-Rundle-8", "ETH-Pedcross2", "Venice-2")          # the same films as MOT17-09, -10, -05 and -02
# name in the study -> words, radius and need of random sampling; MOT15 has none at this limit, so the largest radius stands in
SETS = {"mot15": ("MOT15", 2.5, float("inf")), "mot15new": ("MOT15 without the films of MOT17", 1.695, 96.2), "mot20": ("MOT20", 0.168, 93.5)}


def recordings(archive, name):
    """Objects, ambiguous boxes, detections and length of every recording, by name."""
    out = []
    for path in sorted(p for p in archive.namelist() if "/train/" in p and p.endswith("gt/gt.txt")):
        if name == "mot15new" and path.split("/")[-3] in SHARED:
            continue
        true, found = mot17.rows(archive, path), mot17.rows(archive, path.replace("gt/gt.txt", "det/det.txt"))
        if name == "mot20":
            counts = (true[:, 7] == mot17.PEDESTRIAN) & (true[:, 6] == 1) & (true[:, 8] >= 0.5)
            neutral = np.isin(true[:, 7], mot17.NEUTRAL) | ((true[:, 7] == mot17.PEDESTRIAN) & ~counts)
            found[:, 6] = 1
        else:
            counts, neutral = true[:, 6] == 1, np.zeros(len(true), bool)
        out.append([true[counts][:, [0, 2, 3, 4, 5]], true[neutral][:, [0, 2, 3, 4, 5]], found[:, [0, 2, 3, 4, 5, 6]], int(max(true[:, 0].max(), found[:, 0].max()))])
    if name != "mot20":
        scores = np.concatenate([r[2][:, 5] for r in out])
        for r, ranks in zip(out, np.split(rankdata(scores) / scores.size, np.cumsum([len(r[2]) for r in out])[:-1])):
            r[2][:, 5] = ranks
    return out


def frames(archive, name):
    """The scenes in the form of `MatchingTable.from_images`, as in mot17.py."""
    for objects, others, found, length in recordings(archive, name):
        for number in range(1, length + 1):
            o, u, d = (x[x[:, 0] == number][:, 1:] for x in (objects, others, found))
            share = mot17.overlap(d[:, :4], np.vstack([o, u]))
            row, column = linear_sum_assignment(np.where(share >= 0.5, share, 0.0), maximize=True)
            d = np.delete(d, row[(share[row, column] >= 0.5) & (column >= len(o))], axis=0)
            yield (mot17.centred(d[:, :4]), d[:, 4], np.zeros(len(d), int)), (mot17.centred(o), np.zeros(len(o), int))


def main(path, what="stretches", count="100"):
    from streamcert import MatchingTable
    with zipfile.ZipFile(path) as archive:
        for name in ("mot20",) if any("MOT20-" in p for p in archive.namelist()) else ("mot15", "mot15new"):
            words, radius, need = SETS[name]
            t = MatchingTable.from_images(frames(archive, name))
            print(f"{words}: {t.n_scenes} frames, {t.objects.mean():.1f} pedestrians and {t.detections[0].mean():.1f} detections per frame, {count} {what}")
            s = zlib.crc32(name.encode())
            mot17.stretches(t, s, int(count)) if what == "stretches" else mot17.streams(t, s, int(count), radius, need)
            sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) not in (2, 4) or sys.argv[2:3] not in ([], ["stretches"], ["streams"]):
        sys.exit(__doc__)
    main(*sys.argv[1:])
