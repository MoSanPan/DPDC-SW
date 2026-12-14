"""Measure the five grid resolutions used in the connectivity comparison."""

import json
import os
import platform

# Set thread limits before importing numerical libraries.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from .run_experiments import GRIDS, ROOT, TEN_SEEDS, build_specs, grid_sweep


def main() -> None:
    try:
        specs, meta = build_specs()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    cities = ("NYC", "TKY")
    counts = [meta[k]["total_records"] for k in cities]
    if counts != [137657, 301371]:
        raise ValueError(f"Expected 137657 NYC and 301371 TKY records. Found {counts}.")
    out_dir = ROOT / "results" / "rerun-grid5"
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "grids": GRIDS,
        "epsilon": 2,
        "default_seeds": TEN_SEEDS[:5],
        "largest_grid_seeds": TEN_SEEDS[:3],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "datasets": {city: meta[city] for city in cities},
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    raw, summary = grid_sweep(specs, TEN_SEEDS, out_dir)
    if len(raw) != 138 or len(summary) != 30:
        raise RuntimeError("Incomplete grid sweep")
    if not raw.exact_match.eq(1).all():
        raise RuntimeError("Connectivity backends produced different core partitions")
    print("All three methods gave identical core partitions at every step.")


if __name__ == "__main__":
    main()
