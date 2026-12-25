"""The street-video script on a small label file with known boxes. The real one, MOT17Labels.zip, is not needed here."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mot17  # noqa: E402

FRAMES = 12                                            # of each sequence; only the first two of each hold boxes
REST = [0] * (FRAMES - 2)
PERSON, REFLECTION = 1, 12


def label_file(path, detector, scores, mode="w"):
    """In every first frame: a visible pedestrian, a hidden one and a reflection, each with a detection on it, and a detection of nothing.
    In every second frame: a visible pedestrian that nobody detects."""
    boxes = {"visible": (0, 0, 10, 20), "hidden": (100, 0, 10, 20), "reflection": (200, 0, 10, 20), "nothing": (300, 0, 10, 20)}
    true = [(1, 1, *boxes["visible"], 1, PERSON, 1.0), (1, 2, *boxes["hidden"], 1, PERSON, 0.2), (1, 3, *boxes["reflection"], 0, REFLECTION, 1.0),
            (2, 1, *boxes["visible"], 1, PERSON, 0.5)]
    found = [(1, -1, *box, score) for box, score in zip(boxes.values(), scores)]
    lines = lambda rows: "".join(",".join(map(str, r)) + "\n" for r in rows)  # noqa: E731
    with zipfile.ZipFile(path, mode) as archive:
        for sequence in mot17.SEQUENCES:
            folder = f"train/MOT17-{sequence}-{detector}"
            archive.writestr(f"{folder}/seqinfo.ini", f"[Sequence]\nname=MOT17-{sequence}-{detector}\nseqLength={FRAMES}\n")
            archive.writestr(f"{folder}/gt/gt.txt", lines(true))
            archive.writestr(f"{folder}/det/det.txt", lines(found))


def read(path, detector, visibility=0.5):
    with zipfile.ZipFile(path) as archive:
        return mot17.table(archive, detector, visibility)


def test_hidden_people_and_reflections_are_neither_objects_nor_errors(tmp_path):
    label_file(tmp_path / "labels.zip", "SDP", (0.9, 0.8, 0.7, 0.6))
    t, n = read(tmp_path / "labels.zip", "SDP"), len(mot17.SEQUENCES)
    assert t.n_scenes == n * FRAMES
    assert t.objects.reshape(n, FRAMES).tolist() == [[1, 1, *REST]] * n
    assert t.detections[0].reshape(n, FRAMES).tolist() == [[2, 0, *REST]] * n                  # the visible one and the detection of nothing
    fdp, fnr = (x[:, 0].reshape(n, FRAMES) for x in t.losses(0))                                 # radius 0: both boxes are equal
    assert fdp.tolist() == [[0.5, 0, *REST]] * n and fnr.tolist() == [[0, 1, *REST]] * n


def test_more_people_count_at_a_lower_visibility(tmp_path):
    label_file(tmp_path / "labels.zip", "FRCNN", (0.9, 0.8, 0.7, 0.6))
    t = read(tmp_path / "labels.zip", "FRCNN", visibility=0.1)
    assert t.objects[:2].tolist() == [2, 1] and t.detections[0][:2].tolist() == [3, 0]


def test_scores_of_dpm_are_mapped_to_the_unit_interval(tmp_path):
    label_file(tmp_path / "labels.zip", "DPM", (0.0, 3.0, 3.0, -1.0))                            # 0 becomes 0.5, -1 becomes 0.27
    t = read(tmp_path / "labels.zip", "DPM")
    counts = {round(float(x), 3): int(k) for x, k in zip(t.thresholds, t.detections[:, 0])}
    assert (counts[0.25], counts[0.275], counts[0.5], counts[0.525]) == (2, 1, 1, 0)


def test_overlap():
    a, b = np.array([[0.0, 0, 10, 20]]), np.array([[0.0, 0, 10, 20], [5, 0, 10, 20], [50, 0, 10, 20]])
    assert mot17.overlap(a, b)[0] == pytest.approx([1, 1 / 3, 0])


def test_the_commands(tmp_path, capsys):
    path = tmp_path / "labels.zip"
    for detector in mot17.DETECTORS:
        label_file(path, detector, (0.9, 0.8, 0.7, 0.6), mode="a")
    mot17.main(path, "tables", tmp_path)
    assert {p.stem for p in tmp_path.glob("*.npz")} == {name for name, _, _ in mot17.DETECTORS.values()}
    capsys.readouterr()
    mot17.main(path, "stretches", "2")
    out = capsys.readouterr().out
    assert out.count("84 frames") == 3 and out.count("give a claim") == 3 * 7                    # five calibrations, two of them also on permuted frames
