# streamcert

Certificates for an object detector that runs on a stream of images, from labels chosen by a coin.

A coin decides for every scene whether it is labelled. A scene is an image, or a large image that is cut into tiles. From these labels the package reports a radius *r* with this meaning:

> Over all scenes since the tuning part, labelled or not, on average less than a quarter of the detections are false and less than a quarter of the objects are missed, if a detection may lie up to *r* away from its object.

With probability at least 95% over the coins, no claim that is ever reported is false, whatever the stream does and whenever you stop. The coin is what carries this guarantee.

## Use

```python
from streamcert import StreamMonitor

monitor = StreamMonitor(p=0.1, seed=1)                        # a coin with probability 0.1 per scene
for number, image in enumerate(stream):
    if number == 2000:
        monitor.start(later_scenes=6000)                      # the first 2,000 scenes were the tuning part
    detections = detector(image)                              # boxes, scores, classes
    objects = annotate(image) if monitor.toss() else None     # boxes, classes: only if the coin asks for them
    claim = monitor.add(detections, objects)
    if claim:
        print(claim.radius, claim.threshold, claim.scenes, claim.labels)
```

Boxes are rows of centre x, centre y, width, height and angle in radians. Distances are Gaussian Wasserstein distances in units of the detected box.

- Only the coin may decide which scenes are labelled. Everything else may depend on the past.
- `limit` (0.25), `delta` (0.05) and a single `radius` can be set. Tiled scenes are given as two lists, one entry per tile.
- `distance=` takes any function that returns a matrix of distances, for example `pose_distance`.
- `certify_sample` is for scenes drawn at random and needs fewer labels. Do not use it on consecutive scenes.

`python examples/certify_stream.py` runs a simulated stream in about 15 seconds.

## Street video

The label file `MOT17Labels.zip` of [MOT17](https://motchallenge.net/data/MOT17/) (10 MB) is enough to compare labels from one contiguous stretch with labels chosen by a coin:

```
python scripts/mot17.py MOT17Labels.zip                 # calibration on one contiguous stretch, a few minutes
python scripts/mot17.py MOT17Labels.zip streams 20      # labels chosen by a coin, about two minutes
```

`scripts/more_video.py` does the same with the label files of [MOT15](https://motchallenge.net/data/MOT15/) and [MOT20](https://motchallenge.net/data/MOT20/).

## Recompute the results

Unpack `source_data.zip` and `results.zip` from https://doi.org/10.6084/m9.figshare.35492710 into one folder, here called `data`.

```
python scripts/reproduce.py tables data                 # recomputes the tables from the recorded outcomes, 10 seconds
python scripts/reproduce.py built data --count 5        # streams whose mean losses sit at the limit
```

The commands `passes`, `stretches`, `checks`, `sampling` and `runs` repeat single experiments. They read a matching table of the pair from `data/matching_tables/`. For MOT17 the tables come from the label file:

```
python scripts/mot17.py MOT17Labels.zip tables data/matching_tables
python scripts/reproduce.py checks data --pair mot17-train-sdp --count 20
```

For another pair, build one from its detections and annotations:

```python
from streamcert import MatchingTable

table = MatchingTable.from_images(images)      # images: list of ((boxes, scores, classes), (boxes, classes))
table.save("data/matching_tables/my-pair.npz")
```

Images, annotations, detections and weights are not included. They come from their owners: [DroneVehicle](https://github.com/VisDrone/DroneVehicle), [DOTA](https://captain-whu.github.io/DOTA/) 1.0, [RSAR](https://github.com/zhasion/RSAR), [CODrone](https://github.com/AHideoKuzeA/CODrone-A-Comprehensive-Oriented-Object-Detection-benchmark-for-UAV), [DIOR-R](https://gcheng-nwpu.github.io/), [HRSID](https://github.com/chaozhong2010/HRSID), [COCO](https://cocodataset.org), and [MOT17](https://motchallenge.net/data/MOT17/), MOT15 and MOT20.

## Requirements, licence, citation

Python 3.10 or later, NumPy and SciPy. The code runs from this folder, or after `pip install .`; `python -m pytest` runs the tests.

The code is under the MIT licence, the source data and results under CC BY 4.0. Please cite the entry in `CITATION.cff`.
