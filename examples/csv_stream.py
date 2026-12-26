"""Run the public release interface on a small timestamp,x,y CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

from dpdc_sw import DPDCConfig, DPDCSW, release_to_dict


def read_batches(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["timestamp", "x", "y"]:
            raise ValueError("Expected CSV header: timestamp,x,y")
        previous = None
        for timestamp, rows in groupby(reader, key=lambda row: int(row["timestamp"])):
            if previous is not None and timestamp != previous + 1:
                raise ValueError("Batch indices must be ordered and consecutive.")
            points = []
            for row in rows:
                point = (float(row["x"]), float(row["y"]))
                if not all(math.isfinite(value) and 0 <= value <= 10 for value in point):
                    raise ValueError("Coordinates must be finite and within [0, 10].")
                points.append(point)
            yield timestamp, points
            previous = timestamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("dataset/synthetic.csv"))
    args = parser.parse_args()
    model = DPDCSW(DPDCConfig(
        x_min=0.0, x_max=10.0, y_min=0.0, y_max=10.0,
        grid_size=16, radius=1.0, min_pts=20.0, window_size=4, epsilon=2.0,
        confidence_z=0.35,
    ))
    for timestamp, points in read_batches(args.input):
        result = model.step(timestamp, points)
        print(json.dumps(release_to_dict(model, result), separators=(",", ":")))


if __name__ == "__main__":
    main()
