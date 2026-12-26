"""Run DPDC-SW clustering and event-tracking experiments.

From the repository root, run python -m experiments.run_experiments --help.
Use --synthetic-only to run without Foursquare data. Exp. 1 also produces
the event-type breakdown (Exp. 4). Exp. 5 requires the two city datasets.
Clustering quality uses DBSCAN and grid references. Event scores use
the noiseless grid, with mean absolute time errors over matched events.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
import tracemalloc
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dpdc_sw import DPDCConfig, DPDCSW, IndependentWindowDPDC
from dpdc_sw.baselines import (
    DPDBSCANConfig,
    MosaicConfig,
    ReusedSynopsisDPDBSCAN,
    StaticDPDBSCAN,
    StaticMosaic,
)
from dpdc_sw.datasets import load_foursquare_time_batched
from dpdc_sw.dynamic_forest import ExpirationAwareDynamicForest
from dpdc_sw.model import PublicGrid, private_components, release_evolution_events

Stream = List[Tuple[int, List[Tuple[float, float]]]]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    stream: Stream
    bounds: Tuple[float, float, float, float]
    radius: float
    min_pts: int
    grid_size: int
    window_size: int
    evaluation_stride: int = 1


def event_stream(steps: int, points_per_blob: int, seed: int) -> Stream:
    """Generate a controlled synthetic stream with periodic merge/split and birth/death events."""

    rng = np.random.default_rng(seed)
    stream: Stream = []
    for t in range(steps):
        points: List[Tuple[float, float]] = []
        left = rng.normal((28.0, 50.0), (3.2, 3.8), (points_per_blob, 2))
        right = rng.normal((72.0, 50.0), (3.2, 3.8), (points_per_blob, 2))
        points.extend(tuple(map(float, row)) for row in np.vstack((left, right)))

        phase = t % 24
        if phase < 8 or phase >= 16:
            bridge_size = max(24, points_per_blob // 2)
            bridge = np.column_stack(
                (rng.uniform(34.0, 66.0, bridge_size), rng.normal(50.0, 1.2, bridge_size))
            )
            points.extend(tuple(map(float, row)) for row in bridge)

        if steps // 4 <= t < 3 * steps // 4:
            top = rng.normal((50.0, 78.0), (3.0, 3.0), (points_per_blob, 2))
            points.extend(tuple(map(float, row)) for row in top)

        outliers = rng.uniform((2.0, 2.0), (98.0, 98.0), (max(3, points_per_blob // 15), 2))
        points.extend(tuple(map(float, row)) for row in outliers)
        stream.append((t, points))
    return stream


def point_regions(
    points: np.ndarray,
    labels: np.ndarray,
    grid: PublicGrid,
    cells: np.ndarray | None = None,
) -> List[Set[int]]:
    """Map point-level cluster labels onto public grid cell supports."""

    count = min(len(points), len(labels))
    if cells is None:
        cells = grid.cells_for_points(points[:count])
    else:
        cells = np.asarray(cells, dtype=np.int64)[:count]
    values = np.asarray(labels[:count], dtype=np.int64)
    valid = (values >= 0) & (cells >= 0)
    if not valid.any():
        return []
    _, first, inverse = np.unique(values[valid], return_index=True, return_inverse=True)
    pairs = np.unique(inverse * grid.size + cells[valid])
    ranks, cell_ids = pairs // grid.size, pairs % grid.size
    starts = np.r_[0, np.flatnonzero(np.diff(ranks)) + 1]
    parts = [set(map(int, chunk)) for chunk in np.split(cell_ids, starts[1:])]
    indexed = list(zip(ranks[starts], parts))
    indexed.sort(key=lambda pair: (-len(pair[1]), min(pair[1]), first[pair[0]]))
    return [part for _, part in indexed]


def _event_support(event: dict) -> Tuple[Set[int], Set[int]]:
    before = set().union(*(set(part) for part in event.get("before", []))) if event.get("before") else set()
    after = set().union(*(set(part) for part in event.get("after", []))) if event.get("after") else set()
    return before, after


def _jaccard(first: Set[int], second: Set[int]) -> float:
    if not first and not second:
        return 1.0
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _event_similarity(first: dict, second: dict) -> float:
    """Compare the observable side of births/deaths and both sides otherwise."""
    if first["type"] != second["type"]:
        return 0.0
    before_a, after_a = _event_support(first)
    before_b, after_b = _event_support(second)
    if first["type"] == "birth":
        return _jaccard(after_a, after_b) if after_a and after_b else 0.0
    if first["type"] == "death":
        return _jaccard(before_a, before_b) if before_a and before_b else 0.0
    return 0.5 * _jaccard(before_a, before_b) + 0.5 * _jaccard(after_a, after_b)


def match_events(
    predicted: Sequence[dict],
    reference: Sequence[dict],
    similarity_threshold: float = 0.30,
    delay_tolerance: int = 0,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Greedy one-to-one event matching within time tolerance and Jaccard support threshold."""

    reference_by_time: Dict[int, List[Tuple[int, dict]]] = defaultdict(list)
    for j, right in enumerate(reference):
        reference_by_time[int(right["time"])].append((j, right))
    candidates: List[Tuple[float, int, int, int]] = []
    for i, left in enumerate(predicted):
        left_time = int(left["time"])
        for right_time in range(left_time - delay_tolerance, left_time + delay_tolerance + 1):
            for j, right in reference_by_time.get(right_time, []):
                delay = left_time - right_time
                score = _event_similarity(left, right)
                if score >= similarity_threshold:
                    candidates.append((score, -abs(delay), i, j))
    used_left: Set[int] = set()
    used_right: Set[int] = set()
    matches: List[Tuple[int, int]] = []
    delays: List[int] = []
    for _, _, i, j in sorted(candidates, reverse=True):
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        matches.append((i, j))
        delays.append(int(predicted[i]["time"]) - int(reference[j]["time"]))
    return matches, delays


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
GRIDS = (48, 76, 104, 132, 160)
DEFAULT_OUT_DIR = ROOT / "results" / "rerun"

TEN_SEEDS = [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093]
EPSILONS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
WINDOW_SIZES = [4, 8, 12, 16, 20]
Z_VALUES = [0.0, 0.15, 0.35, 0.50, 0.75, 1.0]
EVENT_TYPES = ("birth", "death", "split", "merge", "shrink")
PRIVACY_METHODS = ("DPDC-SW", "DP-DBSCAN-Reuse", "w/o Reuse", "DP-DBSCAN", "MOSAIC")
DETAIL_EPSILONS = (0.5, 1.0, 2.0)
ABLATION_METHODS = (
    "DPDC-SW", "w/o Reuse", "w/o Hysteresis", "w/o EADF", "w/o Expiration", "DP-DBSCAN-Reuse",
)
ABLATION_EPSILONS = (0.25, 1.0, 2.0)
HYSTERESIS_EPSILONS = (0.25, 1.0)
GRID_BACKENDS = ("DPDC-SW (EADF)", "w/o Expiration", "w/o EADF (FullRebuild)")
BATCH_METHODS = ("DPDC-SW", "w/o EADF", "DP-DBSCAN-Reuse", "DP-DBSCAN", "MOSAIC")
SLOT_HOURS = (12, 24, 48)
TIME_METRICS = ("runtime_ms", "runtime_p95_ms", "conn_ms")
NP_TIMING_METRICS = (*TIME_METRICS, "peak_mem_mb")

NYC_BOUNDS = (40.49, 40.92, -74.27, -73.68)
TKY_BOUNDS = (35.50, 35.86, 139.47, 139.92)
START_UTC = datetime(2012, 4, 4, 0, 0, tzinfo=timezone.utc)


def build_specs(
    num_days: int = 120, syn_steps: int = 144, *, synthetic_only: bool = False
) -> Tuple[List[DatasetSpec], Dict[str, dict]]:
    """Build strictly time-batched Synthetic, Foursquare-NYC, and Foursquare-TKY streams."""

    meta: Dict[str, dict] = {}
    specs: List[DatasetSpec] = []

    # Synthetic stream with a periodic bridge and a transient third region.
    syn_stream = event_stream(syn_steps, 60, 17)
    syn_lens = [len(b) for _, b in syn_stream]
    specs.append(
        DatasetSpec(
            name="Synthetic",
            stream=syn_stream,
            bounds=(0.0, 100.0, 0.0, 100.0),
            radius=9.0,
            min_pts=65,
            grid_size=24,
            window_size=8,
        )
    )
    meta["Synthetic"] = {
        "batches": len(syn_stream),
        "total_records": int(sum(syn_lens)),
        "batch_min": int(min(syn_lens)),
        "batch_median": int(np.median(syn_lens)),
        "batch_max": int(max(syn_lens)),
        "adjacency": "add_remove",
        "sensitivity": 1.0,
        "batching": "fixed_time_step",
        "grid_size": 24,
        "radius": 9.0,
        "min_pts": 65,
        "default_w": 8,
    }

    if synthetic_only:
        return specs, meta

    data = DATA_DIR / "dataset_tsmc2014"
    for city in ("NYC", "TKY"):
        path = data / f"dataset_TSMC2014_{city}.txt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path.relative_to(ROOT)}. See dataset/README.md for input files "
                "or use --synthetic-only with experiments.run_experiments."
            )

    # Foursquare-NYC (strict 24h UTC calendar batches)
    nyc_path = DATA_DIR / "dataset_tsmc2014" / "dataset_TSMC2014_NYC.txt"
    nyc_stream, nyc_meta = load_foursquare_time_batched(
        nyc_path,
        bounds=NYC_BOUNDS,
        start_utc=START_UTC,
        slot_hours=24,
        num_slots=num_days,
    )
    nyc_meta.pop("source", None)
    su = nyc_meta.pop("slot_users")
    nyc_lens = [len(b) for _, b in nyc_stream]
    w8_u = [len(set().union(*su[i - 7 : i + 1])) for i in range(7, len(su))]
    w20_u = [len(set().union(*su[i - 19 : i + 1])) for i in range(19, len(su))]
    nyc_meta.update(
        {
            "batches": len(nyc_stream),
            "total_records": int(sum(nyc_lens)),
            "batch_min": int(min(nyc_lens)),
            "batch_median": int(np.median(nyc_lens)),
            "batch_max": int(max(nyc_lens)),
            "users_w8_min_med_max": [int(min(w8_u)), int(np.median(w8_u)), int(max(w8_u))],
            "users_w20_min_med_max": [int(min(w20_u)), int(np.median(w20_u)), int(max(w20_u))],
            "adjacency": "add_remove",
            "sensitivity": 1.0,
            "batching": "fixed_24h_utc_calendar",
            "grid_size": 80,
            "radius": 0.012,
            "min_pts": 100,
            "default_w": 8,
        }
    )
    specs.append(
        DatasetSpec(
            name="NYC",
            stream=nyc_stream,
            bounds=NYC_BOUNDS,
            radius=0.012,
            min_pts=100,
            grid_size=80,
            window_size=8,
        )
    )
    meta["NYC"] = nyc_meta

    # Foursquare-TKY (strict 24h UTC calendar batches)
    tky_path = DATA_DIR / "dataset_tsmc2014" / "dataset_TSMC2014_TKY.txt"
    tky_stream, tky_meta = load_foursquare_time_batched(
        tky_path,
        bounds=TKY_BOUNDS,
        start_utc=START_UTC,
        slot_hours=24,
        num_slots=num_days,
    )
    tky_meta.pop("source", None)
    su_t = tky_meta.pop("slot_users")
    tky_lens = [len(b) for _, b in tky_stream]
    w8_ut = [len(set().union(*su_t[i - 7 : i + 1])) for i in range(7, len(su_t))]
    w20_ut = [len(set().union(*su_t[i - 19 : i + 1])) for i in range(19, len(su_t))]
    tky_meta.update(
        {
            "batches": len(tky_stream),
            "total_records": int(sum(tky_lens)),
            "batch_min": int(min(tky_lens)),
            "batch_median": int(np.median(tky_lens)),
            "batch_max": int(max(tky_lens)),
            "users_w8_min_med_max": [int(min(w8_ut)), int(np.median(w8_ut)), int(max(w8_ut))],
            "users_w20_min_med_max": [int(min(w20_ut)), int(np.median(w20_ut)), int(max(w20_ut))],
            "adjacency": "add_remove",
            "sensitivity": 1.0,
            "batching": "fixed_24h_utc_calendar",
            "grid_size": 80,
            "radius": 0.012,
            "min_pts": 120,
            "default_w": 8,
        }
    )
    specs.append(
        DatasetSpec(
            name="TKY",
            stream=tky_stream,
            bounds=TKY_BOUNDS,
            radius=0.012,
            min_pts=120,
            grid_size=80,
            window_size=8,
        )
    )
    meta["TKY"] = tky_meta
    return specs, meta


def make_cfg(
    spec: DatasetSpec,
    epsilon: float,
    seed: int,
    *,
    confidence_z: float = 0.35,
    hysteresis_ratio: float = 0.0,
    margin_cap_ratio: float = 0.40,
    connectivity_backend: str = "dynamic",
    expiration_aware: bool = True,
) -> DPDCConfig:
    return DPDCConfig(
        x_min=spec.bounds[0],
        x_max=spec.bounds[1],
        y_min=spec.bounds[2],
        y_max=spec.bounds[3],
        grid_size=spec.grid_size,
        radius=spec.radius,
        min_pts=spec.min_pts,
        window_size=spec.window_size,
        epsilon=epsilon,
        adjacency="add_remove",
        confidence_z=confidence_z,
        margin_cap_ratio=margin_cap_ratio,
        hysteresis_ratio=hysteresis_ratio,
        connectivity_backend=connectivity_backend,
        expiration_aware=expiration_aware,
        seed=seed,
    )


def _dbscan_one_window(args: Tuple[np.ndarray, float, int]) -> Tuple[np.ndarray, float]:
    """Run exact single-core DBSCAN on one window and record its true runtime."""
    from sklearn.cluster import DBSCAN

    points, radius, min_pts = args
    if len(points) == 0:
        return np.empty(0, dtype=int), 0.0
    t0 = time.perf_counter()
    labels = DBSCAN(eps=radius, min_samples=min_pts, algorithm="kd_tree", n_jobs=1).fit_predict(points)
    return labels, time.perf_counter() - t0


def prepare_dual_references(
    spec: DatasetSpec,
    *,
    min_eval_index: int | None = None,
    s_min: int = 16,
    rho: float = 0.05,
    grid: PublicGrid | None = None,
    workers: int = 1,
) -> Tuple[List[dict], PublicGrid]:
    """Precompute BOTH point-level DBSCAN and non-private grid (NP-DPDC) references."""

    cfg_np = make_cfg(spec, epsilon=float("inf"), seed=0, confidence_z=0.0, connectivity_backend="rebuild")
    np_model = DPDCSW(cfg_np, grid=grid)
    if grid is None:
        grid = np_model.grid
    eval_start = (spec.window_size - 1) if min_eval_index is None else min_eval_index

    queue: deque[np.ndarray] = deque()
    raw_windows: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, List[Set[int]], Set[int]]] = []

    for index, (ts, batch) in enumerate(spec.stream):
        arr = np.asarray(batch, dtype=float).reshape(-1, 2) if len(batch) else np.empty((0, 2), dtype=float)
        queue.append(arr)
        while len(queue) > spec.window_size:
            queue.popleft()
        np_res = np_model.step(ts, batch)
        if index < eval_start:
            continue
        non_empty = [q for q in queue if len(q) > 0]
        points = np.vstack(non_empty) if non_empty else np.empty((0, 2), dtype=float)
        cells = grid.cells_for_points(points)
        grid_lab = np_model.labels_for_cells(cells, np_res.clusters)
        grid_regs = [set(p) for p in np_res.clusters.components]
        raw_windows.append((index, ts, points, cells, grid_lab, grid_regs, set(np_res.clusters.active_cores)))

    db_tasks = [(w[2], spec.radius, spec.min_pts) for w in raw_windows]
    if workers > 1 and len(db_tasks) > 4:
        with ProcessPoolExecutor(max_workers=min(workers, len(db_tasks))) as pool:
            db_results = list(pool.map(_dbscan_one_window, db_tasks))
    else:
        db_results = [_dbscan_one_window(t) for t in db_tasks]

    prev_grid_regions: List[Set[int]] = []
    refs: List[dict] = []
    for (index, ts, points, cells, grid_lab, grid_regs, grid_active), (db_lab, db_sec) in zip(
        raw_windows, db_results
    ):
        if refs:
            grid_ev = release_evolution_events(
                prev_grid_regions, grid_regs, ts, min_component_cells=s_min, min_change_ratio=rho
            )
        else:
            grid_ev = []

        refs.append(
            {
                "index": index,
                "time": ts,
                "points": points,
                "cells": cells,
                "dbscan_labels": db_lab,
                "dbscan_sec": db_sec,
                "grid_labels": grid_lab,
                "grid_regions": grid_regs,
                "grid_active": grid_active,
                "grid_events": grid_ev,
            }
        )
        prev_grid_regions = grid_regs
    return refs, grid


def score_events_detailed(
    predicted: Sequence[dict],
    reference: Sequence[dict],
    similarity_threshold: float = 0.30,
    delay_tolerance: int = 2,
) -> Dict[str, Any]:
    """Score events overall and by type. Delay is the mean absolute error among matches."""

    matches, delays = match_events(
        predicted,
        reference,
        similarity_threshold=similarity_threshold,
        delay_tolerance=delay_tolerance,
    )
    tp = len(matches)
    p = tp / len(predicted) if predicted else (1.0 if not reference else 0.0)
    r = tp / len(reference) if reference else (1.0 if not predicted else 0.0)
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
    mean_delay = float(np.mean([abs(d) for d in delays])) if delays else math.nan

    by_type: Dict[str, dict] = {}
    for etype in EVENT_TYPES:
        pred_t = [e for e in predicted if e["type"] == etype]
        ref_t = [e for e in reference if e["type"] == etype]
        m_t, d_t = match_events(
            pred_t,
            ref_t,
            similarity_threshold=similarity_threshold,
            delay_tolerance=delay_tolerance,
        )
        tp_t = len(m_t)
        pt = tp_t / len(pred_t) if pred_t else (1.0 if not ref_t else 0.0)
        rt = tp_t / len(ref_t) if ref_t else (1.0 if not pred_t else 0.0)
        f1t = 2.0 * pt * rt / (pt + rt) if (pt + rt) > 0 else 0.0
        by_type[etype] = {
            "gt_count": len(ref_t),
            "pred_count": len(pred_t),
            "tp": tp_t,
            "precision": pt,
            "recall": rt,
            "f1": f1t,
            "mean_delay": float(np.mean([abs(d) for d in d_t])) if d_t else math.nan,
        }

    return {
        "gt_count": len(reference),
        "pred_count": len(predicted),
        "tp": tp,
        "precision": p,
        "recall": r,
        "f1": f1,
        "mean_delay": mean_delay,
        "by_type": by_type,
    }


def measure_method_peak_mem_mb(
    spec: DatasetSpec,
    refs: List[dict],
    method: str,
    epsilon: float,
    seed: int,
    *,
    confidence_z: float = 0.35,
    max_steady_windows: int = 12,
) -> float:
    """Measure pure algorithm peak memory (excluding sklearn evaluation metrics)."""

    short_refs = refs[: min(max_steady_windows, len(refs))]
    ref_by_index = {r["index"]: r for r in short_refs}
    max_idx = short_refs[-1]["index"]

    tracemalloc.start()
    if method == "NP-DPDC":
        model: Any = DPDCSW(
            make_cfg(spec, float("inf"), seed, confidence_z=0.0, connectivity_backend="rebuild")
        )
    elif method == "DPDC-SW":
        model = DPDCSW(
            make_cfg(
                spec,
                epsilon,
                seed,
                confidence_z=confidence_z,
                connectivity_backend="dynamic",
                expiration_aware=True,
            )
        )
    elif method == "w/o Reuse":
        model = IndependentWindowDPDC(
            make_cfg(
                spec,
                epsilon,
                seed,
                confidence_z=confidence_z,
                connectivity_backend="dynamic",
                expiration_aware=True,
            )
        )
    elif method == "w/o Hysteresis":
        model = DPDCSW(
            make_cfg(
                spec, epsilon, seed, confidence_z=0.0, connectivity_backend="dynamic", expiration_aware=True
            )
        )
    elif method == "w/o EADF":
        model = DPDCSW(
            make_cfg(
                spec,
                epsilon,
                seed,
                confidence_z=confidence_z,
                connectivity_backend="rebuild",
                expiration_aware=False,
            )
        )
    elif method == "w/o Expiration":
        model = DPDCSW(
            make_cfg(
                spec,
                epsilon,
                seed,
                confidence_z=confidence_z,
                connectivity_backend="dynamic",
                expiration_aware=False,
            )
        )
    elif method == "DP-DBSCAN-Reuse":
        model = ReusedSynopsisDPDBSCAN(
            DPDBSCANConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon,
                bounds=spec.bounds,
                seed=seed,
            ),
            window_size=spec.window_size,
            sensitivity=1.0,
        )
    elif method == "DP-DBSCAN":
        model = StaticDPDBSCAN(
            DPDBSCANConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon / spec.window_size,
                bounds=spec.bounds,
                seed=seed,
            )
        )
    elif method == "MOSAIC":
        model = StaticMosaic(
            MosaicConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon / spec.window_size,
                bounds=spec.bounds,
                grid_size=spec.grid_size,
                sensitivity=1.0,
                seed=seed,
            )
        )
    else:
        tracemalloc.stop()
        return math.nan

    is_streaming_dpdc = method in {"NP-DPDC", "DPDC-SW", "w/o Hysteresis", "w/o EADF", "w/o Expiration"}
    for idx, (ts, batch) in enumerate(spec.stream):
        if idx > max_idx:
            break
        if is_streaming_dpdc:
            res = model.step(ts, batch)
            if idx in ref_by_index:
                _ = model.labels_for_cells(ref_by_index[idx]["cells"], res.clusters)
        elif method == "DP-DBSCAN-Reuse":
            model.ingest_batch(batch)
            if idx in ref_by_index:
                _ = model.predict_window(ref_by_index[idx]["points"])
        elif method == "w/o Reuse":
            if idx in ref_by_index:
                res = model.step(ts, ref_by_index[idx]["points"])
                _ = model.labels_for_cells(ref_by_index[idx]["cells"], res.clusters)
        elif method == "MOSAIC":
            if idx in ref_by_index:
                r = ref_by_index[idx]
                _ = model.fit_predict(r["points"], source_labels=r["dbscan_labels"])
        else:
            if idx in ref_by_index:
                _ = model.fit_predict(ref_by_index[idx]["points"])

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak_bytes / (1024 * 1024)


def run_method_stream(
    spec: DatasetSpec,
    refs: List[dict],
    method: str,
    epsilon: float,
    seed: int,
    *,
    confidence_z: float = 0.35,
    s_min: int = 16,
    rho: float = 0.05,
    measure_memory: bool = False,
    return_regions: bool = False,
    shared_grid: PublicGrid | None = None,
    regions_only: bool = False,
    timing_only: bool = False,
) -> Tuple[dict, Dict[str, Any], List[Tuple[int, List[Set[int]]]] | None]:
    """Run one method, optionally collecting just regions or noiseless timing repeats."""
    if timing_only and (method != "NP-DPDC" or regions_only or return_regions):
        raise ValueError("timing_only requires NP-DPDC and no region outputs")

    ref_by_index = {r["index"]: r for r in refs}
    eval_indices = set(ref_by_index)
    first_eval_idx = refs[0]["index"]

    peak_mem_mb = (
        measure_method_peak_mem_mb(spec, refs, method, epsilon, seed, confidence_z=confidence_z)
        if measure_memory
        else math.nan
    )
    grid_arg = shared_grid

    if method == "NP-DPDC":
        cfg = make_cfg(spec, float("inf"), seed, confidence_z=0.0, connectivity_backend="rebuild")
        model: Any = DPDCSW(cfg, grid=grid_arg)
    elif method == "DPDC-SW":
        cfg = make_cfg(
            spec,
            epsilon,
            seed,
            confidence_z=confidence_z,
            connectivity_backend="dynamic",
            expiration_aware=True,
        )
        model = DPDCSW(cfg, grid=grid_arg)
    elif method == "w/o Reuse":
        cfg = make_cfg(
            spec,
            epsilon,
            seed,
            confidence_z=confidence_z,
            connectivity_backend="dynamic",
            expiration_aware=True,
        )
        model = IndependentWindowDPDC(cfg, grid=grid_arg)
    elif method == "w/o Hysteresis":
        cfg = make_cfg(
            spec, epsilon, seed, confidence_z=0.0, connectivity_backend="dynamic", expiration_aware=True
        )
        model = DPDCSW(cfg, grid=grid_arg)
    elif method == "w/o EADF":
        cfg = make_cfg(
            spec,
            epsilon,
            seed,
            confidence_z=confidence_z,
            connectivity_backend="rebuild",
            expiration_aware=False,
        )
        model = DPDCSW(cfg, grid=grid_arg)
    elif method == "w/o Expiration":
        cfg = make_cfg(
            spec,
            epsilon,
            seed,
            confidence_z=confidence_z,
            connectivity_backend="dynamic",
            expiration_aware=False,
        )
        model = DPDCSW(cfg, grid=grid_arg)
    elif method == "DP-DBSCAN-Reuse":
        model = ReusedSynopsisDPDBSCAN(
            DPDBSCANConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon,
                bounds=spec.bounds,
                seed=seed,
            ),
            window_size=spec.window_size,
            sensitivity=1.0,
        )
    elif method == "DP-DBSCAN":
        model = StaticDPDBSCAN(
            DPDBSCANConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon / spec.window_size,
                bounds=spec.bounds,
                seed=seed,
            )
        )
    elif method == "MOSAIC":
        model = StaticMosaic(
            MosaicConfig(
                radius=spec.radius,
                min_pts=spec.min_pts,
                epsilon_effective=epsilon / spec.window_size,
                bounds=spec.bounds,
                grid_size=spec.grid_size,
                sensitivity=1.0,
                seed=seed,
            )
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    grid = (
        model.grid
        if hasattr(model, "grid")
        else (shared_grid if shared_grid is not None else PublicGrid(make_cfg(spec, epsilon, seed)))
    )

    ari_db, ami_db, ari_grid, ami_grid = [], [], [], []
    core_f1_list: List[float] = []
    runtimes_ms, conn_ms_list, adj_vars, flip_rates = [], [], [], []
    rep_links_list, rep_probes_list = [], []
    pred_events: List[dict] = []
    gt_grid_events: List[dict] = []
    collected_regions: List[Tuple[int, List[Set[int]]]] = []

    prev_regions: List[Set[int]] = []
    prev_active: Set[int] = set()
    prev_pred_cell_labels: np.ndarray | None = None

    is_streaming_dpdc = method in {
        "NP-DPDC",
        "DPDC-SW",
        "w/o Hysteresis",
        "w/o EADF",
        "w/o Expiration",
    }

    for idx, (ts, batch) in enumerate(spec.stream):
        if is_streaming_dpdc:
            res = model.step(ts, batch)
            if idx not in eval_indices:
                continue
            ref = ref_by_index[idx]
            t_post = time.perf_counter()
            labels = model.labels_for_cells(ref["cells"], res.clusters)
            regions = [set(p) for p in res.clusters.components]
            active_now = set(res.clusters.active_cores)
            cell_lab = res.clusters.cell_labels
            if idx > first_eval_idx:
                ev = release_evolution_events(
                    prev_regions, regions, ts, min_component_cells=s_min, min_change_ratio=rho
                )
            else:
                ev = []
            post_sec = time.perf_counter() - t_post
            total_ms = (res.runtime_seconds + post_sec) * 1e3
            conn_ms = res.diagnostics["connectivity_runtime_seconds"] * 1e3
            rep_links_list.append(res.diagnostics["forest_replacement_links"])
            rep_probes_list.append(res.diagnostics["forest_replacement_probes"])
        elif method == "DP-DBSCAN-Reuse":
            t0 = time.perf_counter()
            model.ingest_batch(batch)
            if idx not in eval_indices:
                continue
            ref = ref_by_index[idx]
            labels = model.predict_window(ref["points"])
            regions = point_regions(ref["points"], labels, grid, ref["cells"])
            active_now = set().union(*regions) if regions else set()
            cell_lab = np.full(grid.size, -1, dtype=int)
            for cid, part in enumerate(regions):
                for c in part:
                    cell_lab[c] = cid
            if idx > first_eval_idx:
                ev = release_evolution_events(
                    prev_regions, regions, ts, min_component_cells=s_min, min_change_ratio=rho
                )
            else:
                ev = []
            total_ms = (time.perf_counter() - t0) * 1e3
            conn_ms = math.nan
        elif method == "w/o Reuse":
            if idx not in eval_indices:
                continue
            ref = ref_by_index[idx]
            res = model.step(ts, ref["points"])
            t_post = time.perf_counter()
            labels = model.labels_for_cells(ref["cells"], res.clusters)
            regions = [set(p) for p in res.clusters.components]
            active_now = set(res.clusters.active_cores)
            cell_lab = res.clusters.cell_labels
            if idx > first_eval_idx:
                ev = release_evolution_events(
                    prev_regions, regions, ts, min_component_cells=s_min, min_change_ratio=rho
                )
            else:
                ev = []
            total_ms = (res.runtime_seconds + (time.perf_counter() - t_post)) * 1e3
            conn_ms = res.diagnostics["connectivity_runtime_seconds"] * 1e3
            rep_links_list.append(res.diagnostics["forest_replacement_links"])
            rep_probes_list.append(res.diagnostics["forest_replacement_probes"])
        else:
            if idx not in eval_indices:
                continue
            ref = ref_by_index[idx]
            t0 = time.perf_counter()
            if method == "MOSAIC":
                labels = model.fit_predict(ref["points"], source_labels=ref["dbscan_labels"])
                extra_sec = ref["dbscan_sec"]
            else:
                labels = model.fit_predict(ref["points"])
                extra_sec = 0.0
            regions = point_regions(ref["points"], labels, grid, ref["cells"])
            active_now = set().union(*regions) if regions else set()
            cell_lab = np.full(grid.size, -1, dtype=int)
            for cid, part in enumerate(regions):
                for c in part:
                    cell_lab[c] = cid
            if idx > first_eval_idx:
                ev = release_evolution_events(
                    prev_regions, regions, ts, min_component_cells=s_min, min_change_ratio=rho
                )
            else:
                ev = []
            total_ms = (time.perf_counter() - t0 + extra_sec) * 1e3
            conn_ms = math.nan

        if regions_only:
            collected_regions.append((ts, regions))
            prev_regions = regions
            continue

        runtimes_ms.append(total_ms)
        if not math.isnan(conn_ms):
            conn_ms_list.append(conn_ms)

        if timing_only:
            # Region transitions still belong to the timed work. Skip only external scoring.
            prev_regions = regions
            continue

        if len(ref["points"]) > 0:
            ari_db.append(float(adjusted_rand_score(ref["dbscan_labels"], labels)))
            ami_db.append(float(adjusted_mutual_info_score(ref["dbscan_labels"], labels)))
            ari_grid.append(float(adjusted_rand_score(ref["grid_labels"], labels)))
            ami_grid.append(float(adjusted_mutual_info_score(ref["grid_labels"], labels)))

        # Core-cell F1 vs non-private grid target
        gt_act = ref["grid_active"]
        inter = len(active_now & gt_act)
        if active_now or gt_act:
            core_f1_list.append(2.0 * inter / (len(active_now) + len(gt_act)))
        else:
            core_f1_list.append(1.0)

        if idx > first_eval_idx:
            # Adjacent-release partition variation (1 - ARI between consecutive cell labelings)
            if prev_pred_cell_labels is not None:
                adj_vars.append(1.0 - float(adjusted_rand_score(prev_pred_cell_labels, cell_lab)))
            union_act = len(prev_active | active_now)
            flip_rates.append(len(prev_active ^ active_now) / union_act if union_act else 0.0)
            pred_events.extend(ev)
            gt_grid_events.extend(ref["grid_events"])

        if return_regions:
            collected_regions.append((ts, regions))

        prev_regions = regions
        prev_active = active_now
        prev_pred_cell_labels = cell_lab

    if regions_only:
        return {}, {}, collected_regions

    config = {
        "dataset": spec.name,
        "window_size": spec.window_size,
        "epsilon": epsilon,
        "confidence_z": confidence_z if method not in {"NP-DPDC", "w/o Hysteresis"} else 0.0,
        "method": method,
        "seed": seed,
    }
    timing = {
        "runtime_ms": float(np.mean(runtimes_ms)),
        "runtime_p95_ms": float(np.quantile(runtimes_ms, 0.95)),
        "conn_ms": float(np.mean(conn_ms_list)) if conn_ms_list else math.nan,
    }
    if timing_only:
        return {**config, **timing, "peak_mem_mb": peak_mem_mb}, {}, None

    ev_grid = score_events_detailed(pred_events, gt_grid_events, delay_tolerance=2)
    row = {
        **config,
        "ARI_db": float(np.mean(ari_db)),
        "AMI_db": float(np.mean(ami_db)),
        "ARI_grid": float(np.mean(ari_grid)),
        "AMI_grid": float(np.mean(ami_grid)),
        "core_F1": float(np.mean(core_f1_list)),
        **timing,
        "adj_var": float(np.mean(adj_vars)) if adj_vars else math.nan,
        "flip_rate": float(np.mean(flip_rates)) if flip_rates else math.nan,
        "rep_links": float(np.mean(rep_links_list)) if rep_links_list else math.nan,
        "rep_probes": float(np.mean(rep_probes_list)) if rep_probes_list else math.nan,
        "peak_mem_mb": peak_mem_mb,
        "event_P_grid": ev_grid["precision"],
        "event_R_grid": ev_grid["recall"],
        "event_F1_grid": ev_grid["f1"],
        "event_delay_grid": ev_grid["mean_delay"],
    }
    return row, {"grid": ev_grid}, (collected_regions if return_regions else None)


def check_repetitions(
    df: pd.DataFrame, seeds: Sequence[int], *, required: Sequence[str] = (), **axes: Sequence[Any]
) -> None:
    """Require exactly one observation per planned configuration and seed."""
    columns = [*axes, "seed"]
    expected = pd.MultiIndex.from_product([*axes.values(), seeds], names=columns)
    actual = pd.MultiIndex.from_frame(df[columns])
    if expected.empty or not expected.is_unique:
        raise ValueError("Experiment settings and seeds must be nonempty and distinct")
    missing = expected.difference(actual)
    extra = actual.difference(expected)
    duplicates = actual[actual.duplicated()]
    if len(missing) or len(extra) or len(duplicates):
        raise RuntimeError(
            f"Incomplete sweep for {columns}: missing={missing[:3].tolist()}, "
            f"unexpected={extra[:3].tolist()}, duplicate={duplicates[:3].tolist()}"
        )
    for metric in required:
        bad = ~np.isfinite(df[metric].to_numpy(dtype=float))
        if bad.any():
            raise RuntimeError(f"Missing {metric} for {columns}: {actual[bad][:3].tolist()}")


def summarize_mean_std(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Aggregate numeric metrics by mean, standard deviation and observation count."""

    num_cols = [
        c for c in df.columns if c not in group_cols and c != "seed" and pd.api.types.is_numeric_dtype(df[c])
    ]
    agg = df.groupby(group_cols, as_index=False)[num_cols].agg(["mean", "std", "count"])
    # Flatten multi-index columns cleanly
    flat_cols = []
    for col in agg.columns:
        if isinstance(col, tuple):
            flat_cols.append(col[0] if not col[1] else f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(col)
    agg.columns = flat_cols
    return agg


def compute_wilcoxon_table(
    df: pd.DataFrame,
    group_cols: List[str],
    metrics: Sequence[str],
    reference_method: str = "DPDC-SW",
    compare_methods: Sequence[str] = (
        "DP-DBSCAN-Reuse",
        "w/o Reuse",
        "DP-DBSCAN",
        "MOSAIC",
        "w/o Hysteresis",
    ),
) -> pd.DataFrame:
    """Two-sided paired Wilcoxon signed-rank test across seeds."""

    rows = []
    for keys, sub in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))
        ref_sub = sub[sub["method"] == reference_method].sort_values("seed")
        if len(ref_sub) < 5:
            continue
        for other in compare_methods:
            oth_sub = sub[sub["method"] == other].sort_values("seed")
            if len(oth_sub) != len(ref_sub):
                continue
            for metric in metrics:
                a = ref_sub[metric].to_numpy(dtype=float)
                b = oth_sub[metric].to_numpy(dtype=float)
                if np.any(np.isnan(a)) or np.any(np.isnan(b)):
                    continue
                diff = a - b
                if np.allclose(diff, 0.0):
                    stat, pval = 0.0, 1.0
                else:
                    res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
                    stat, pval = float(res.statistic), float(res.pvalue)
                rows.append(
                    {
                        **key_dict,
                        "reference": reference_method,
                        "competitor": other,
                        "metric": metric,
                        "n_seeds": len(a),
                        "ref_mean": float(np.mean(a)),
                        "comp_mean": float(np.mean(b)),
                        "delta_mean": float(np.mean(diff)),
                        "wilcoxon_stat": stat,
                        "p_value": pval,
                    }
                )
    return pd.DataFrame(rows)


def event_rows(dataset: str, epsilon: float, method: str, seed: int, scores: dict) -> List[dict]:
    """Export each event type and the overall scores with the grid reference."""
    details = scores["grid"]
    meta = dict(dataset=dataset, epsilon=epsilon, method=method, seed=seed, ref_kind="grid")
    rows = [{**meta, "event_type": kind, **details["by_type"][kind]} for kind in EVENT_TYPES]
    overall = {k: v for k, v in details.items() if k != "by_type"}
    rows.append({**meta, "event_type": "overall", **overall})
    return rows


def _worker_exp1_seed(args: Tuple[DatasetSpec, List[dict], int]) -> Tuple[List[dict], List[dict]]:
    """Run the budget sweep for one stream and one seed."""
    spec, refs, seed = args
    sgrid = PublicGrid(make_cfg(spec, 1.0, 0))
    raw_rows: List[dict] = []
    ev_type_rows: List[dict] = []
    for eps in EPSILONS:
        for method in PRIVACY_METHODS:
            row, det, _ = run_method_stream(
                spec,
                refs,
                method,
                eps,
                seed,
                measure_memory=(eps == 1.0),
                shared_grid=sgrid,
            )
            raw_rows.append(row)
            if eps in DETAIL_EPSILONS:
                ev_type_rows.extend(event_rows(spec.name, eps, method, seed, det))
    return raw_rows, ev_type_rows


def _worker_exp2_seed(args: Tuple[DatasetSpec, List[dict], int]) -> List[dict]:
    """Run all private methods for one (dataset, window_size, seed)."""
    spec_w, refs_w, seed = args
    sgrid = PublicGrid(make_cfg(spec_w, 1.0, 0))
    rows: List[dict] = []
    for method in PRIVACY_METHODS:
        row, _, _ = run_method_stream(spec_w, refs_w, method, 1.0, seed, shared_grid=sgrid)
        rows.append(row)
    return rows


def _worker_exp3_seed(args: Tuple[DatasetSpec, List[dict], int]) -> Tuple[List[dict], List[dict]]:
    """Run Exp 3A (w/o ablations) and Exp 3B (hysteresis z-sweep) for one seed."""
    spec, refs, seed = args
    sgrid = PublicGrid(make_cfg(spec, 1.0, 0))
    abl_rows: List[dict] = []
    hyst_rows: List[dict] = []
    for eps in ABLATION_EPSILONS:
        for method in ABLATION_METHODS:
            row, _, _ = run_method_stream(
                spec,
                refs,
                method,
                eps,
                seed,
                measure_memory=(eps == 1.0),
                shared_grid=sgrid,
            )
            abl_rows.append(row)
    for eps in HYSTERESIS_EPSILONS:
        for z in Z_VALUES:
            row, _, _ = run_method_stream(spec, refs, "DPDC-SW", eps, seed, confidence_z=z, shared_grid=sgrid)
            row["confidence_z"] = z
            hyst_rows.append(row)
    return abl_rows, hyst_rows


def _benchmark_reference(
    spec: DatasetSpec, refs: List[dict], grid: PublicGrid, seeds: List[int], *, measure_memory: bool
) -> Tuple[dict, dict, List[dict]]:
    """Score the deterministic reference once and time every independent replay."""
    axis = "epsilon" if measure_memory else "window_size"
    metrics = NP_TIMING_METRICS if measure_memory else TIME_METRICS
    keys = ("dataset", axis, "method", "seed", *metrics)
    timing_rows = []
    for i, seed in enumerate(seeds):
        row, details, _ = run_method_stream(
            spec, refs, "NP-DPDC", float("inf"), seed, measure_memory=measure_memory,
            shared_grid=grid, timing_only=(i > 0),
        )
        timing_rows.append({k: row[k] for k in keys})
        if i == 0:
            quality, events = row, details
    return quality, events, timing_rows


def run_exp1_and_exp4(
    specs: List[DatasetSpec],
    refs_map: Dict[str, List[dict]],
    grids_map: Dict[str, PublicGrid],
    seeds: List[int],
    out_dir: Path,
    workers: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 1 (Privacy Sweep) + Exp 4 (Per-Event-Type Breakdown at eps=0.5, 1.0, 2.0)."""

    print("\n=== EXP 1 & EXP 4: PRIVACY SWEEP + PER-EVENT BREAKDOWN ===", flush=True)
    raw_rows: List[dict] = []
    ev_type_rows: List[dict] = []
    np_timing_rows: List[dict] = []

    for spec in specs:
        t_ds = time.perf_counter()
        refs = refs_map[spec.name]
        sgrid = grids_map[spec.name]
        row_np, det_np, timings = _benchmark_reference(spec, refs, sgrid, seeds, measure_memory=True)
        raw_rows.append(row_np)
        np_timing_rows.extend(timings)
        ev_type_rows.extend(event_rows(spec.name, float("inf"), "NP-DPDC", seeds[0], det_np))

        tasks = [(spec, refs, seed) for seed in seeds]
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                for r_chunk, e_chunk in pool.map(_worker_exp1_seed, tasks):
                    raw_rows.extend(r_chunk)
                    ev_type_rows.extend(e_chunk)
        else:
            for t_arg in tasks:
                r_chunk, e_chunk = _worker_exp1_seed(t_arg)
                raw_rows.extend(r_chunk)
                ev_type_rows.extend(e_chunk)
        print(
            f"  [Exp1+4] {spec.name:9s} ({len(seeds)} seeds x {len(EPSILONS)} eps) done in {time.perf_counter()-t_ds:.1f}s",
            flush=True,
        )

    datasets = [s.name for s in specs]
    df1 = pd.DataFrame(raw_rows)
    np_times = pd.DataFrame(np_timing_rows)
    private = df1["method"] != "NP-DPDC"
    check_repetitions(df1[private], seeds, dataset=datasets, epsilon=EPSILONS, method=PRIVACY_METHODS)
    np_axes = dict(dataset=datasets, epsilon=[float("inf")], method=["NP-DPDC"])
    check_repetitions(df1[~private], seeds[:1], **np_axes)
    check_repetitions(np_times, seeds, required=NP_TIMING_METRICS, **np_axes)
    check_repetitions(
        df1[df1["epsilon"] == 1.0], seeds, required=["peak_mem_mb"], dataset=datasets, method=PRIVACY_METHODS
    )
    df1.to_csv(out_dir / "exp1_privacy_raw.csv", index=False)
    np_times.to_csv(out_dir / "exp1_nonprivate_timing_raw.csv", index=False)
    # The first measurement is already in df1. Further rows contain no quality scores.
    observations = pd.concat([df1, np_times[np_times["seed"] != seeds[0]]], ignore_index=True)
    sum1 = summarize_mean_std(observations, ["dataset", "epsilon", "method"])
    sum1.to_csv(out_dir / "exp1_privacy_summary.csv", index=False)
    wil1 = compute_wilcoxon_table(
        df1[df1["method"] != "NP-DPDC"],
        ["dataset", "epsilon"],
        ["ARI_db", "AMI_db", "ARI_grid", "adj_var", "event_F1_grid", "runtime_ms"],
        compare_methods=("DP-DBSCAN-Reuse", "w/o Reuse", "DP-DBSCAN", "MOSAIC"),
    )
    wil1.to_csv(out_dir / "exp1_wilcoxon.csv", index=False)

    df4 = pd.DataFrame(ev_type_rows)
    private = df4["method"] != "NP-DPDC"
    events = dict(ref_kind=["grid"], event_type=[*EVENT_TYPES, "overall"])
    check_repetitions(
        df4[private], seeds, dataset=datasets, epsilon=DETAIL_EPSILONS, method=PRIVACY_METHODS, **events
    )
    check_repetitions(df4[~private], seeds[:1], **np_axes, **events)
    df4.to_csv(out_dir / "exp4_event_breakdown_raw.csv", index=False)
    sum4 = summarize_mean_std(df4, ["dataset", "epsilon", "ref_kind", "method", "event_type"])
    sum4.to_csv(out_dir / "exp4_event_breakdown_summary.csv", index=False)
    return df1, df4


def run_exp2_window_sweep(
    specs: List[DatasetSpec],
    seeds: List[int],
    out_dir: Path,
    workers: int = 1,
) -> pd.DataFrame:
    """Exp 2: Window-size sensitivity evaluated strictly on common range t >= w_max - 1."""

    print("\n=== EXP 2: WINDOW SENSITIVITY (COMMON TIME RANGE t >= 19) ===", flush=True)
    common_start = max(WINDOW_SIZES) - 1  # 19
    rows: List[dict] = []
    np_timing_rows: List[dict] = []

    for base_spec in specs:
        base_grid = PublicGrid(make_cfg(base_spec, 1.0, 0))
        for w in WINDOW_SIZES:
            t_w = time.perf_counter()
            spec_w = replace(base_spec, window_size=w)
            refs_w, _ = prepare_dual_references(
                spec_w, min_eval_index=common_start, grid=base_grid, workers=workers
            )
            row_np, _, timings = _benchmark_reference(spec_w, refs_w, base_grid, seeds, measure_memory=False)
            rows.append(row_np)
            np_timing_rows.extend(timings)
            tasks = [(spec_w, refs_w, seed) for seed in seeds]
            if workers > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                    for chunk in pool.map(_worker_exp2_seed, tasks):
                        rows.extend(chunk)
            else:
                for t_arg in tasks:
                    rows.extend(_worker_exp2_seed(t_arg))
            print(
                f"  [Exp2] {base_spec.name:9s} w={w:2d} (eval={len(refs_w)} windows, {len(seeds)} seeds) done in {time.perf_counter()-t_w:.1f}s",
                flush=True,
            )

    df2 = pd.DataFrame(rows)
    windows = dict(dataset=[s.name for s in specs], window_size=WINDOW_SIZES)
    private = df2["method"] != "NP-DPDC"
    check_repetitions(df2[private], seeds, method=PRIVACY_METHODS, **windows)
    check_repetitions(df2[~private], seeds[:1], method=["NP-DPDC"], **windows)
    np_times = pd.DataFrame(np_timing_rows)
    check_repetitions(np_times, seeds, required=TIME_METRICS, method=["NP-DPDC"], **windows)
    df2.to_csv(out_dir / "exp2_window_raw.csv", index=False)
    np_times.to_csv(out_dir / "exp2_nonprivate_timing_raw.csv", index=False)
    observations = pd.concat([df2, np_times[np_times["seed"] != seeds[0]]], ignore_index=True)
    sum2 = summarize_mean_std(observations, ["dataset", "window_size", "method"])
    sum2.to_csv(out_dir / "exp2_window_summary.csv", index=False)
    wil2 = compute_wilcoxon_table(
        df2[df2["method"] != "NP-DPDC"],
        ["dataset", "window_size"],
        ["ARI_db", "ARI_grid", "runtime_ms", "adj_var", "event_F1_grid"],
        compare_methods=("DP-DBSCAN-Reuse", "w/o Reuse", "DP-DBSCAN", "MOSAIC"),
    )
    wil2.to_csv(out_dir / "exp2_wilcoxon.csv", index=False)
    return df2


def run_exp3_ablation_and_hysteresis(
    specs: List[DatasetSpec],
    refs_map: Dict[str, List[dict]],
    grids_map: Dict[str, PublicGrid],
    seeds: List[int],
    out_dir: Path,
    workers: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exp 3A (w/o Ablations) + Exp 3B (Hysteresis z-sensitivity)."""

    print("\n=== EXP 3: w/o ABLATIONS + HYSTERESIS z-SWEEP ===", flush=True)
    abl_rows: List[dict] = []
    hyst_rows: List[dict] = []

    for spec in specs:
        t_ds = time.perf_counter()
        refs = refs_map[spec.name]
        tasks = [(spec, refs, seed) for seed in seeds]
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                for a_chunk, h_chunk in pool.map(_worker_exp3_seed, tasks):
                    abl_rows.extend(a_chunk)
                    hyst_rows.extend(h_chunk)
        else:
            for t_arg in tasks:
                a_chunk, h_chunk = _worker_exp3_seed(t_arg)
                abl_rows.extend(a_chunk)
                hyst_rows.extend(h_chunk)
        print(
            f"  [Exp3A+3B] {spec.name:9s} ({len(seeds)} seeds) done in {time.perf_counter()-t_ds:.1f}s",
            flush=True,
        )

    datasets = [s.name for s in specs]
    df3a = pd.DataFrame(abl_rows)
    check_repetitions(df3a, seeds, dataset=datasets, epsilon=ABLATION_EPSILONS, method=ABLATION_METHODS)
    check_repetitions(
        df3a[df3a["epsilon"] == 1.0], seeds, required=["peak_mem_mb"], dataset=datasets, method=ABLATION_METHODS
    )
    df3a.to_csv(out_dir / "exp3a_ablation_raw.csv", index=False)
    sum3a = summarize_mean_std(df3a, ["dataset", "epsilon", "method"])
    sum3a.to_csv(out_dir / "exp3a_ablation_summary.csv", index=False)
    wil3a = compute_wilcoxon_table(
        df3a,
        ["dataset", "epsilon"],
        [
            "ARI_db",
            "ARI_grid",
            "adj_var",
            "flip_rate",
            "event_F1_grid",
            "event_delay_grid",
            "runtime_ms",
            "conn_ms",
        ],
        compare_methods=("w/o Reuse", "w/o Hysteresis", "w/o EADF", "w/o Expiration", "DP-DBSCAN-Reuse"),
    )
    wil3a.to_csv(out_dir / "exp3a_wilcoxon.csv", index=False)

    df3b = pd.DataFrame(hyst_rows)
    check_repetitions(df3b, seeds, dataset=datasets, epsilon=HYSTERESIS_EPSILONS, confidence_z=Z_VALUES)
    df3b.to_csv(out_dir / "exp3b_hysteresis_raw.csv", index=False)
    sum3b = summarize_mean_std(df3b, ["dataset", "epsilon", "confidence_z"])
    sum3b.to_csv(out_dir / "exp3b_hysteresis_summary.csv", index=False)
    return df3a, df3b


def grid_sweep(
    specs: List[DatasetSpec], seeds: List[int], out_dir: Path, grid_sizes: Sequence[int] = GRIDS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Measure connectivity work on the same stream across all three backends."""
    real_specs = [s for s in specs if s.name in {"NYC", "TKY"}]

    # Share grid geometry across the three backends and all seeds at each resolution.
    grid_rows: List[dict] = []
    for base_spec in real_specs:
        for gsize in grid_sizes:
            t_g = time.perf_counter()
            spec_g = replace(base_spec, grid_size=gsize)
            # Build PublicGrid ONCE and share its geometry across seeds/backends
            shared_grid = PublicGrid(make_cfg(spec_g, 2.0, seeds[0]))

            for seed in seeds:
                cfg_base = make_cfg(spec_g, epsilon=2.0, seed=seed, confidence_z=0.35)
                m_eadf = DPDCSW(cfg_base, grid=shared_grid)
                m_noexp = DPDCSW(replace(cfg_base, expiration_aware=False), grid=shared_grid)
                m_bfs = DPDCSW(
                    replace(cfg_base, connectivity_backend="rebuild", expiration_aware=False),
                    grid=shared_grid,
                )

                # Instrument horizon overhead on m_eadf
                horizon_sec_step = [0.0]
                orig_exp_fn = m_eadf._expiration_scores

                def timed_exp_fn(*args, **kwargs):
                    t0 = time.perf_counter()
                    out = orig_exp_fn(*args, **kwargs)
                    horizon_sec_step[0] += time.perf_counter() - t0
                    return out

                m_eadf._expiration_scores = timed_exp_fn  # type: ignore[method-assign]

                stats: Dict[str, Dict[str, List[float]]] = {
                    b: defaultdict(list)
                    for b in GRID_BACKENDS
                }
                exact_match = True
                active_trace: List[Set[int]] = []

                for i, (ts, batch) in enumerate(spec_g.stream):
                    horizon_sec_step[0] = 0.0
                    r1 = m_eadf.step(ts, batch)
                    h_ms = horizon_sec_step[0] * 1e3
                    r2 = m_noexp.step(ts, batch)
                    r3 = m_bfs.step(ts, batch)
                    active_trace.append(r1.clusters.active_cores)

                    k1 = {frozenset(p) for p in r1.clusters.components}
                    k2 = {frozenset(p) for p in r2.clusters.components}
                    k3 = {frozenset(p) for p in r3.clusters.components}
                    if not (k1 == k2 == k3):
                        exact_match = False

                    if i >= spec_g.window_size:
                        for bname, res, h_val in (
                            ("DPDC-SW (EADF)", r1, h_ms),
                            ("w/o Expiration", r2, 0.0),
                            ("w/o EADF (FullRebuild)", r3, 0.0),
                        ):
                            st = stats[bname]
                            st["active_cores"].append(res.diagnostics["core_cells"])
                            st["churn"].append(
                                res.diagnostics["added_cores"] + res.diagnostics["removed_cores"]
                            )
                            st["conn_ms"].append(res.diagnostics["connectivity_runtime_seconds"] * 1e3)
                            st["total_ms"].append(res.runtime_seconds * 1e3)
                            st["horizon_ms"].append(h_val)
                            st["tree_cuts"].append(res.diagnostics["forest_tree_cuts"])
                            st["rep_links"].append(res.diagnostics["forest_replacement_links"])
                            st["rep_probes"].append(res.diagnostics["forest_replacement_probes"])
                            rem = res.diagnostics["removed_cores"]
                            if rem > 0:
                                st["leaf_peel_only"].append(
                                    1.0 if res.diagnostics["forest_replacement_probes"] == 0 else 0.0
                                )

                # Replay each seed outside the timed loop for the connectivity memory peak.
                mem_by_backend: Dict[str, float] = {}
                for bname in GRID_BACKENDS:
                    tracemalloc.start()
                    if bname == "w/o EADF (FullRebuild)":
                        for act in active_trace:
                            _ = private_components(act, shared_grid)
                    else:
                        f_mem = ExpirationAwareDynamicForest(
                            shared_grid.graph_neighbors, trusted_neighbors=True
                        )
                        for act in active_trace:
                            f_mem.update(act)
                            _ = f_mem.components()
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    mem_by_backend[bname] = pk / (1024 * 1024)

                for bname in GRID_BACKENDS:
                    st = stats[bname]
                    grid_rows.append(
                        {
                            "dataset": base_spec.name,
                            "grid_size": gsize,
                            "backend": bname,
                            "seed": seed,
                            "active_cores": float(np.mean(st["active_cores"])),
                            "churn": float(np.mean(st["churn"])),
                            "conn_ms_mean": float(np.mean(st["conn_ms"])),
                            "conn_ms_p95": float(np.quantile(st["conn_ms"], 0.95)),
                            "horizon_ms_mean": float(np.mean(st["horizon_ms"])),
                            "total_ms_mean": float(np.mean(st["total_ms"])),
                            "tree_cuts_mean": float(np.mean(st["tree_cuts"])),
                            "rep_links_mean": float(np.mean(st["rep_links"])),
                            "rep_probes_mean": float(np.mean(st["rep_probes"])),
                            "leaf_peel_only_rate": (
                                float(np.mean(st["leaf_peel_only"])) if st["leaf_peel_only"] else math.nan
                            ),
                            "peak_conn_mem_mb": mem_by_backend[bname],
                            "exact_match": float(exact_match),
                        }
                    )
            print(
                f"  [Exp5A] {base_spec.name:4s} grid={gsize:3d}x{gsize:3d} ({len(seeds)} seeds) done in {time.perf_counter()-t_g:.1f}s",
                flush=True,
            )

    df5a = pd.DataFrame(grid_rows)
    check_repetitions(
        df5a, seeds, required=["peak_conn_mem_mb", "conn_ms_mean", "total_ms_mean"],
        dataset=[s.name for s in real_specs], grid_size=grid_sizes, backend=GRID_BACKENDS,
    )
    if not df5a["exact_match"].eq(1).all():
        raise RuntimeError("Connectivity backends produced different core partitions")
    df5a.to_csv(out_dir / "exp5a_eadf_grid_raw.csv", index=False)
    sum5a = summarize_mean_std(df5a, ["dataset", "grid_size", "backend"])
    sum5a.to_csv(out_dir / "exp5a_eadf_grid_summary.csv", index=False)
    return df5a, sum5a


def run_exp5_eadf_and_batch_scalability(
    specs: List[DatasetSpec],
    seeds: List[int],
    out_dir: Path,
    *,
    num_days: int = 120,
    grid_sizes: Sequence[int] = GRIDS,
    workers: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the grid-resolution and batch-duration experiments."""
    df5a, _ = grid_sweep(specs, seeds, out_dir, grid_sizes)

    # Part 5B: Batch-size / slot-duration scaling (12h, 24h, 48h over the same 120-day span)
    batch_rows: List[dict] = []
    for name, fname, bounds, base_min_pts in (
        ("NYC", DATA_DIR / "dataset_tsmc2014" / "dataset_TSMC2014_NYC.txt", NYC_BOUNDS, 100),
        ("TKY", DATA_DIR / "dataset_tsmc2014" / "dataset_TSMC2014_TKY.txt", TKY_BOUNDS, 120),
    ):
        for slot_hours in SLOT_HOURS:
            t_b = time.perf_counter()
            n_slots = int(num_days * 24 // slot_hours)
            # Both the threshold and the duration of a window change with the time slot.
            scaled_min_pts = max(25, int(round(base_min_pts * (slot_hours / 24.0))))
            stream, _ = load_foursquare_time_batched(
                fname,
                bounds=bounds,
                start_utc=START_UTC,
                slot_hours=slot_hours,
                num_slots=n_slots,
            )
            mean_batch_size = float(np.mean([len(b) for _, b in stream]))
            spec_b = DatasetSpec(
                name=name,
                stream=stream,
                bounds=bounds,
                radius=0.012,
                min_pts=scaled_min_pts,
                grid_size=80,
                window_size=8,
            )
            refs_b, grid_b = prepare_dual_references(spec_b, workers=workers)
            for method in BATCH_METHODS:
                for seed in seeds:
                    row, _, _ = run_method_stream(
                        spec_b,
                        refs_b,
                        method,
                        epsilon=1.0,
                        seed=seed,
                        measure_memory=True,
                        shared_grid=grid_b,
                    )
                    row["slot_hours"] = slot_hours
                    row["mean_batch_size"] = mean_batch_size
                    row["num_batches"] = n_slots
                    batch_rows.append(row)
            print(
                f"  [Exp5B] {name:4s} slot={slot_hours:2d}h (B~{mean_batch_size:6.0f}, {len(seeds)} seeds) done in {time.perf_counter()-t_b:.1f}s",
                flush=True,
            )

    df5b = pd.DataFrame(batch_rows)
    check_repetitions(
        df5b, seeds, required=["peak_mem_mb", "runtime_ms"],
        dataset=["NYC", "TKY"], slot_hours=SLOT_HOURS, method=BATCH_METHODS,
    )
    df5b.to_csv(out_dir / "exp5b_batch_scaling_raw.csv", index=False)
    sum5b = summarize_mean_std(df5b, ["dataset", "slot_hours", "method"])
    sum5b.to_csv(out_dir / "exp5b_batch_scaling_summary.csv", index=False)
    return df5a, df5b


def run_exp6_event_thresholds(
    specs: List[DatasetSpec],
    refs_map: Dict[str, List[dict]],
    grids_map: Dict[str, PublicGrid],
    seeds: List[int],
    out_dir: Path,
) -> pd.DataFrame:
    """Exp 6: Robustness of overlap-graph event extractor across (s_min, rho)."""

    print("\n=== EXP 6: EVENT EXTRACTOR THRESHOLD ROBUSTNESS (s_min, rho) ===", flush=True)
    s_mins = (8, 12, 16, 24)
    rhos = (0.02, 0.05, 0.10, 0.15)
    rows: List[dict] = []

    for spec in specs:
        t0 = time.perf_counter()
        refs = refs_map[spec.name]
        sgrid = grids_map[spec.name]
        # Reuse noiseless grid events for every method and seed at each threshold.
        gt_by_pair: Dict[Tuple[int, float], List[dict]] = {}
        for s_min in s_mins:
            for rho in rhos:
                g_ev = []
                for k in range(1, len(refs)):
                    ts = refs[k]["time"]
                    g_ev.extend(
                        release_evolution_events(
                            refs[k - 1]["grid_regions"],
                            refs[k]["grid_regions"],
                            ts,
                            min_component_cells=s_min,
                            min_change_ratio=rho,
                        )
                    )
                gt_by_pair[(s_min, rho)] = g_ev

        # Collect predicted region sequences ONCE per seed for DPDC-SW and DP-DBSCAN-Reuse
        for method in ("DPDC-SW", "DP-DBSCAN-Reuse"):
            for seed in seeds:
                _, _, reg_seq = run_method_stream(
                    spec, refs, method, epsilon=1.0, seed=seed, return_regions=True, shared_grid=sgrid
                )
                assert reg_seq is not None
                for s_min in s_mins:
                    for rho in rhos:
                        p_ev: List[dict] = []
                        for k in range(1, len(reg_seq)):
                            ts, curr = reg_seq[k]
                            _, prev = reg_seq[k - 1]
                            p_ev.extend(
                                release_evolution_events(
                                    prev, curr, ts, min_component_cells=s_min, min_change_ratio=rho
                                )
                            )
                        g_gt = gt_by_pair[(s_min, rho)]
                        sg = score_events_detailed(p_ev, g_gt, delay_tolerance=2)
                        rows.append(
                            {
                                "dataset": spec.name,
                                "method": method,
                                "seed": seed,
                                "s_min": s_min,
                                "rho": rho,
                                "gt_grid": sg["gt_count"],
                                "pred_count": sg["pred_count"],
                                "P_grid": sg["precision"],
                                "R_grid": sg["recall"],
                                "F1_grid": sg["f1"],
                                "delay_grid": sg["mean_delay"],
                            }
                        )
        print(
            f"  [Exp6] {spec.name:9s} 16 (s_min, rho) pairs ({len(seeds)} seeds) done in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    df6 = pd.DataFrame(rows)
    check_repetitions(
        df6, seeds, dataset=[s.name for s in specs], method=["DPDC-SW", "DP-DBSCAN-Reuse"],
        s_min=s_mins, rho=rhos,
    )
    df6.to_csv(out_dir / "exp6_event_thresholds_raw.csv", index=False)
    sum6 = summarize_mean_std(df6, ["dataset", "method", "s_min", "rho"])
    sum6.to_csv(out_dir / "exp6_event_thresholds_summary.csv", index=False)
    return df6


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DPDC-SW experiments.")
    parser.add_argument(
        "--seeds", type=int, choices=range(1, len(TEN_SEEDS) + 1), default=len(TEN_SEEDS),
        help="Number of fixed seeds.",
    )
    parser.add_argument(
        "--workers", type=int, default=6, help="Maximum processes for reference preparation and seed sweeps."
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Use the synthetic stream only and skip the city-specific Exp. 5.",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (1 seed, shorter streams).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["exp1", "exp2", "exp3", "exp5", "exp6"],
        help="Run selected experiments. Exp. 1 also generates the event-type breakdown (Exp. 4).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.synthetic_only and "exp5" in (args.only or []):
        parser.error("Exp. 5 requires NYC and TKY. Omit exp5 or --synthetic-only.")
    out_dir: Path = args.out_dir
    seeds = TEN_SEEDS[:1] if args.smoke else TEN_SEEDS[: args.seeds]
    num_days = 35 if args.smoke else 120
    syn_steps = 48 if args.smoke else 144
    grid_sizes = GRIDS[:2] if args.smoke else GRIDS
    run_set = set(args.only) if args.only else {"exp1", "exp2", "exp3", "exp5", "exp6"}
    if args.synthetic_only:
        run_set.discard("exp5")
    t_all = time.perf_counter()
    try:
        specs, meta = build_specs(num_days=num_days, syn_steps=syn_steps, synthetic_only=args.synthetic_only)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("=== DATASET METADATA ===", flush=True)
    for k, v in meta.items():
        print(f"  {k}: {v}", flush=True)

    refs_map: Dict[str, List[dict]] = {}
    grids_map: Dict[str, PublicGrid] = {}
    if run_set & {"exp1", "exp3", "exp6"}:
        for spec in specs:
            t0 = time.perf_counter()
            refs, sgrid = prepare_dual_references(spec, workers=args.workers)
            refs_map[spec.name] = refs
            grids_map[spec.name] = sgrid
            print(
                f"Prepared {spec.name:9s}: {len(refs)} eval windows, "
                f"mean_pts={np.mean([len(r['points']) for r in refs]):.0f}, "
                f"grid_events={sum(len(r['grid_events']) for r in refs)} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    if "exp1" in run_set:
        run_exp1_and_exp4(specs, refs_map, grids_map, seeds, out_dir, workers=args.workers)
    if "exp2" in run_set:
        run_exp2_window_sweep(specs, seeds, out_dir, workers=args.workers)
    if "exp3" in run_set:
        run_exp3_ablation_and_hysteresis(specs, refs_map, grids_map, seeds, out_dir, workers=args.workers)
    if "exp5" in run_set:
        run_exp5_eadf_and_batch_scalability(
            specs, seeds, out_dir, num_days=num_days, grid_sizes=grid_sizes, workers=args.workers
        )
    if "exp6" in run_set:
        run_exp6_event_thresholds(specs, refs_map, grids_map, seeds, out_dir)

    print(
        f"\nALL REQUESTED EXPERIMENTS FINISHED in {time.perf_counter()-t_all:.1f}s -> {out_dir}", flush=True
    )


if __name__ == "__main__":
    main()
