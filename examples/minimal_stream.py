"""Run DPDC-SW on a small generated stream without external data files."""

from __future__ import annotations

import json

import numpy as np

from dpdc_sw import DPDCConfig, DPDCSW, release_to_dict


def generated_stream(seed: int = 7, batches: int = 8, batch_size: int = 80):
    rng = np.random.default_rng(seed)
    for timestamp in range(batches):
        drift = 0.12 * timestamp
        left = rng.normal((3.0 + drift, 3.0), (0.45, 0.45), (batch_size // 2, 2))
        right = rng.normal((7.0 - drift, 7.0), (0.45, 0.45), (batch_size // 2, 2))
        points = np.vstack((left, right))
        yield timestamp, [tuple(point) for point in points]


def main() -> None:
    config = DPDCConfig(
        x_min=0.0,
        x_max=10.0,
        y_min=0.0,
        y_max=10.0,
        grid_size=16,
        radius=1.0,
        min_pts=20.0,
        window_size=4,
        epsilon=2.0,
        confidence_z=0.35,
        seed=42,
    )
    model = DPDCSW(config)

    for timestamp, points in generated_stream():
        result = model.step(timestamp, points)
        release = release_to_dict(model, result)
        print(json.dumps(release, separators=(",", ":")))


if __name__ == "__main__":
    main()
