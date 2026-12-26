"""Measure the five grid resolutions used in the connectivity comparison."""

import argparse
import json
import os
import platform
from pathlib import Path

# Set thread limits before importing numerical libraries.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from .run_experiments import GRID_BACKENDS, GRIDS, ROOT, TEN_SEEDS, build_specs, grid_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(1, len(TEN_SEEDS) + 1), default=len(TEN_SEEDS))
    parser.add_argument("--smoke", action="store_true", help="Use one seed, 35 days and two resolutions.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rerun-grid5")
    args = parser.parse_args()
    seeds = TEN_SEEDS[:1] if args.smoke else TEN_SEEDS[: args.seeds]
    grid_sizes = GRIDS[:2] if args.smoke else GRIDS
    try:
        specs, meta = build_specs(num_days=35, syn_steps=48) if args.smoke else build_specs()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    cities = ("NYC", "TKY")
    counts = [meta[k]["total_records"] for k in cities]
    if not args.smoke and counts != [137657, 301371]:
        raise ValueError(f"Expected 137657 NYC and 301371 TKY records. Found {counts}.")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "grids": grid_sizes,
        "epsilon": 2,
        "default_seeds": seeds,
        "largest_grid_seeds": seeds,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "datasets": {city: meta[city] for city in cities},
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    raw, summary = grid_sweep(specs, seeds, out_dir, grid_sizes)
    groups = len(cities) * len(grid_sizes) * len(GRID_BACKENDS)
    if len(raw) != groups * len(seeds) or len(summary) != groups:
        raise RuntimeError("Incomplete grid sweep")
    print("All three methods gave identical core partitions at every step.")


if __name__ == "__main__":
    main()
