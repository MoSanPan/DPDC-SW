"""Synthetic streams and loaders for timestamped and untimestamped points."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .model import Point

Stream = List[Tuple[int, List[Point]]]


def load_foursquare_time_batched(
    path: Path,
    bounds: Tuple[float, float, float, float],
    start_utc: datetime = datetime(2012, 4, 4, 0, 0, tzinfo=timezone.utc),
    slot_hours: int = 24,
    num_slots: int = 120,
) -> Tuple[Stream, dict]:
    """Load Foursquare TSV into strictly fixed public UTC time-interval batches.

    Because every batch boundary is determined solely by public timestamps
    ``[start_utc + k*slot_hours, start_utc + (k+1)*slot_hours)``, adding or
    removing a single check-in affects only its own batch (l1-sensitivity = 1)
    without shifting any subsequent batch boundary.
    """

    x_min, x_max, y_min, y_max = bounds
    slot_seconds = float(slot_hours * 3600)
    buckets: List[List[Point]] = [[] for _ in range(num_slots)]
    slot_users: List[set[str]] = [set() for _ in range(num_slots)]
    all_users: set[str] = set()
    total_points = 0

    with path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) != 8:
                continue
            lat = float(row[4])
            lon = float(row[5])
            if not (x_min <= lat <= x_max and y_min <= lon <= y_max):
                continue
            dt = parsedate_to_datetime(row[7])
            idx = int((dt - start_utc).total_seconds() // slot_seconds)
            if 0 <= idx < num_slots:
                buckets[idx].append((lat, lon))
                slot_users[idx].add(row[0])
                all_users.add(row[0])
                total_points += 1

    stream: Stream = [(t, buckets[t]) for t in range(num_slots)]
    meta = {
        "source": path.name,
        "bounds": bounds,
        "start_utc": start_utc.isoformat(),
        "slot_hours": slot_hours,
        "num_slots": num_slots,
        "total_points": total_points,
        "unique_users": len(all_users),
        "empty_slots": sum(1 for b in buckets if not b),
        "slot_users": slot_users,
    }
    return stream, meta


def moving_gaussians(
    steps: int = 30,
    points_per_cluster: int = 60,
    seed: int = 7,
) -> Stream:
    """Generate two moving Gaussian clusters with uniform background noise."""

    rng = np.random.default_rng(seed)
    stream: Stream = []
    for timestamp in range(steps):
        phase = timestamp / max(1, steps - 1)
        first = np.array([25.0 + 12.0 * phase, 42.0 + 2.0 * np.sin(phase * np.pi)])
        second = np.array([75.0 - 12.0 * phase, 58.0 - 2.0 * np.sin(phase * np.pi)])
        points = np.vstack(
            [
                rng.normal(first, [4.0, 4.0], size=(points_per_cluster, 2)),
                rng.normal(second, [4.0, 4.0], size=(points_per_cluster, 2)),
            ]
        )
        noise = rng.uniform([0.0, 0.0], [100.0, 100.0], size=(max(2, points_per_cluster // 12), 2))
        values = np.vstack([points, noise])
        stream.append((timestamp, [(float(x), float(y)) for x, y in values]))
    return stream


def load_time_xy(path: Path) -> Stream:
    """Group CSV rows by the time column and read the x and y coordinates."""

    grouped: Dict[int, List[Point]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"time", "x", "y"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} must contain the columns time, x, y")
        for row in reader:
            grouped[int(float(row["time"]))].append((float(row["x"]), float(row["y"])))
    return sorted(grouped.items())


def load_unstamped_xy(
    path: Path,
    stride: int,
    low: Sequence[float] | None = None,
    high: Sequence[float] | None = None,
) -> Stream:
    """Split points in file order into full batches of length stride.

    Fixed-count batches are for benchmarks. They do not implement the fixed
    public intervals used for event-level add/remove adjacency.
    """

    data = np.genfromtxt(path, delimiter=",", dtype=float)
    data = np.atleast_2d(data)[:, :2]
    if low is not None and high is not None:
        low_array, high_array = np.asarray(low), np.asarray(high)
        mask = np.all((data >= low_array) & (data <= high_array), axis=1)
        data = data[mask]
    batches = [data[i : i + stride] for i in range(0, len(data), stride)]
    return [
        (timestamp, [(float(row[0]), float(row[1])) for row in batch])
        for timestamp, batch in enumerate(batches)
        if len(batch) == stride
    ]


def window_points(stream: Stream, index: int, window_size: int) -> np.ndarray:
    left = max(0, index - window_size + 1)
    points = [point for _, batch in stream[left : index + 1] for point in batch]
    return np.asarray(points, dtype=float)
