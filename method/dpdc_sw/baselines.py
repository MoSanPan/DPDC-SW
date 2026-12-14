"""Window clustering baselines and the non-private DBSCAN reference."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from scipy.ndimage import convolve
from sklearn.cluster import DBSCAN


def dbscan_labels(points: np.ndarray, radius: float, min_pts: int) -> np.ndarray:
    """Compute reference labels with DBSCAN using a spatial index."""

    if len(points) == 0:
        return np.empty(0, dtype=int)
    return DBSCAN(
        eps=radius, min_samples=min_pts, algorithm="kd_tree", n_jobs=-1
    ).fit_predict(points)


@dataclass(frozen=True)
class DPDBSCANConfig:
    """Parameters for the full-grid implementation of DP-DBSCAN.

    The naive histogram path adds independent Laplace noise to every public
    grid cell before computing neighborhood counts.
    """

    radius: float
    min_pts: int
    epsilon_effective: float
    bounds: Tuple[float, float, float, float]
    beta: float = 0.5
    grid_scale: float = 1.0
    seed: int = 7


class _DisjointSet:
    def __init__(self, values: Iterable[int]):
        self.parent = {int(value): int(value) for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: int, second: int) -> None:
        root_a, root_b = self.find(first), self.find(second)
        if root_a != root_b:
            self.parent[root_b] = root_a


def _cell_distance(offset: Tuple[int, int]) -> float:
    """Return the shortest distance between unit cells, as in GridSpace.dist."""

    total = 0.0
    for coordinate in offset:
        if coordinate + 1 < 0:
            total += float((coordinate + 1) ** 2)
        elif coordinate > 1:
            total += float((coordinate - 1) ** 2)
    return math.sqrt(total)


def _neighbor_offsets(radius_in_cells: float) -> list[Tuple[int, int]]:
    maximum = math.ceil(radius_in_cells)
    candidates = itertools.product(
        range(-maximum - 1, maximum + 1), repeat=2
    )
    return [offset for offset in candidates if _cell_distance(offset) < radius_in_cells]


def _laplace_max_sum_bound(
    epsilon: float, beta: float, universe: int, count: int
) -> float:
    """Evaluate the Laplace max_sum_noise bound from DP-DBSCAN."""

    scale = 1.0 / epsilon
    max_noise = scale * math.log(universe / beta)
    trivial = count * max_noise

    conditional_max = scale * math.log(2.0 * universe / beta)
    hoeffding = (
        math.sqrt(2.0 * count * math.log(4.0 * universe / beta))
        * conditional_max
    )

    logarithm = 2.0 * math.log(2.0 * universe / beta)
    sub_exponential = max(
        math.sqrt(count * logarithm) * (2.0 * scale),
        logarithm * (math.sqrt(2.0) * scale),
    )
    return min(trivial, hoeffding, sub_exponential)


class StaticDPDBSCAN:
    """Run DP-DBSCAN (Qiu and Yi, 2025) on one window.

    Each fit_predict call is a separate invocation. With unit-stride windows
    of size w, pass epsilon_effective = epsilon / w for the static baseline.
    """

    def __init__(self, cfg: DPDBSCANConfig):
        if cfg.epsilon_effective <= 0:
            raise ValueError("epsilon_effective must be positive")
        if not 0 < cfg.beta < 1:
            raise ValueError("beta must be in (0, 1)")
        if not 0 < cfg.grid_scale <= 1:
            raise ValueError("grid_scale must be in (0, 1]")
        self.cfg = cfg
        # Match the RandomState sequence used by the reference implementation.
        self.rng = np.random.RandomState(cfg.seed)
        self.last_diagnostics: dict = {}

    @staticmethod
    def _shift_add(source: np.ndarray, target: np.ndarray, ox: int, oy: int) -> None:
        """Add a shifted copy of source to target without wrapping at the edges."""

        nx, ny = source.shape
        source_x = slice(max(0, -ox), min(nx, nx - ox))
        source_y = slice(max(0, -oy), min(ny, ny - oy))
        target_x = slice(max(0, ox), min(nx, nx + ox))
        target_y = slice(max(0, oy), min(ny, ny + oy))
        target[target_x, target_y] += source[source_x, source_y]

    def fit_predict(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if len(points) == 0:
            return np.empty(0, dtype=int)

        x_min, x_max, y_min, y_max = self.cfg.bounds
        low = np.asarray([x_min, y_min], dtype=float)
        high = np.asarray([x_max, y_max], dtype=float)
        width = self.cfg.grid_scale * self.cfg.radius / math.sqrt(2.0)
        shape_xy = np.floor((high - low) / width).astype(int) + 1
        nx, ny = int(shape_xy[0]), int(shape_xy[1])
        universe = nx * ny
        if universe > 5_000_000:
            raise ValueError(
                f"DP-DBSCAN grid has {universe} cells. Increase grid_scale or "
                "radius, or narrow the public bounds."
            )

        coordinates = np.floor((points - low) / width).astype(int)
        inside = np.all((coordinates >= 0) & (coordinates < shape_xy), axis=1)
        # Use the reference grid key x * ny + y.
        keys = coordinates[:, 0] * ny + coordinates[:, 1]
        valid_keys = keys[inside]
        counts = np.bincount(valid_keys, minlength=universe).astype(float).reshape(nx, ny)
        noisy_counts = counts + self.rng.laplace(
            0.0, 1.0 / self.cfg.epsilon_effective, size=(nx, ny)
        )

        offsets = _neighbor_offsets(self.cfg.radius / width)
        noisy_sum = np.zeros_like(noisy_counts)
        for ox, oy in offsets:
            self._shift_add(noisy_counts, noisy_sum, ox, oy)

        noise_bound = _laplace_max_sum_bound(
            self.cfg.epsilon_effective, self.cfg.beta, universe, len(offsets)
        )
        core = noisy_sum >= self.cfg.min_pts + noise_bound
        core_keys = np.flatnonzero(core.ravel())
        core_set = set(int(value) for value in core_keys)
        dsu = _DisjointSet(core_set)
        for key in core_set:
            x, y = key // ny, key % ny
            for ox, oy in offsets:
                other_x, other_y = x + ox, y + oy
                if 0 <= other_x < nx and 0 <= other_y < ny:
                    other = other_x * ny + other_y
                    if other in core_set:
                        dsu.union(key, other)

        roots: dict[int, int] = {}
        grid_labels = np.full(universe, -1, dtype=int)
        for key in sorted(core_set):
            root = dsu.find(key)
            roots.setdefault(root, len(roots))
            grid_labels[key] = roots[root]
        labels = np.full(len(points), -1, dtype=int)
        labels[inside] = grid_labels[valid_keys]
        self.last_diagnostics = {
            "clusters": len(roots),
            "epsilon_effective": self.cfg.epsilon_effective,
            "beta": self.cfg.beta,
            "grid_scale": self.cfg.grid_scale,
            "grid_width": width,
            "num_grids": universe,
            "kappa": len(offsets),
            "noise_bound": noise_bound,
            "implementation": "paper-source-equivalent naive histogram path",
        }
        return labels


class ReusedSynopsisDPDBSCAN:
    """DP-DBSCAN [Qiu & Yi, SIGMOD 2025] running on one-shot reused batch synopses.

    Privatizes each arriving batch once with event-level budget ``epsilon`` on
    the public DP-DBSCAN grid, reuses the last ``w`` private synopses via
    post-processing, applies DP-DBSCAN's conservative Laplace-sum core bound
    over the ``w_t * kappa`` independent noise terms, and reconstructs
    connected components from scratch on every window.
    """

    def __init__(self, cfg: DPDBSCANConfig, window_size: int, sensitivity: float = 1.0):
        if cfg.epsilon_effective <= 0:
            raise ValueError("epsilon_effective must be positive")
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        self.cfg = cfg
        self.window_size = int(window_size)
        self.sensitivity = float(sensitivity)
        self.rng = np.random.RandomState(cfg.seed)

        x_min, x_max, y_min, y_max = cfg.bounds
        self.low = np.asarray([x_min, y_min], dtype=float)
        self.high = np.asarray([x_max, y_max], dtype=float)
        self.width = cfg.grid_scale * cfg.radius / math.sqrt(2.0)
        self.shape_xy = np.floor((self.high - self.low) / self.width).astype(int) + 1
        self.nx, self.ny = int(self.shape_xy[0]), int(self.shape_xy[1])
        self.universe = self.nx * self.ny
        if self.universe > 5_000_000:
            raise ValueError(f"DP-DBSCAN-Reuse grid has {self.universe} cells, exceeding 5000000")
        self.offsets = _neighbor_offsets(cfg.radius / self.width)
        self.batches: list[np.ndarray] = []
        self.window_noisy = np.zeros((self.nx, self.ny), dtype=float)
        self.last_diagnostics: dict = {}

    def ingest_batch(self, batch_points: np.ndarray) -> None:
        pts = np.asarray(batch_points, dtype=float)
        counts = np.zeros(self.universe, dtype=float)
        if len(pts) > 0:
            pts = pts.reshape(-1, 2)
            coords = np.floor((pts - self.low) / self.width).astype(int)
            inside = np.all((coords >= 0) & (coords < self.shape_xy), axis=1)
            keys = coords[inside, 0] * self.ny + coords[inside, 1]
            counts = np.bincount(keys, minlength=self.universe).astype(float)
        scale = self.sensitivity / self.cfg.epsilon_effective
        noisy_batch = counts.reshape(self.nx, self.ny) + self.rng.laplace(
            0.0, scale, size=(self.nx, self.ny)
        )
        self.batches.append(noisy_batch)
        self.window_noisy += noisy_batch
        if len(self.batches) > self.window_size:
            expired = self.batches.pop(0)
            self.window_noisy -= expired

    def predict_window(self, window_points: np.ndarray) -> np.ndarray:
        points = np.asarray(window_points, dtype=float)
        if len(points) == 0:
            return np.empty(0, dtype=int)
        noisy_sum = np.zeros_like(self.window_noisy)
        for ox, oy in self.offsets:
            StaticDPDBSCAN._shift_add(self.window_noisy, noisy_sum, ox, oy)
        retained = max(1, len(self.batches))
        noise_bound = _laplace_max_sum_bound(
            self.cfg.epsilon_effective / self.sensitivity,
            self.cfg.beta,
            self.universe,
            retained * len(self.offsets),
        )
        core = noisy_sum >= self.cfg.min_pts + noise_bound
        core_keys = np.flatnonzero(core.ravel())
        core_set = set(int(value) for value in core_keys)
        dsu = _DisjointSet(core_set)
        for key in core_set:
            x, y = key // self.ny, key % self.ny
            for ox, oy in self.offsets:
                other_x, other_y = x + ox, y + oy
                if 0 <= other_x < self.nx and 0 <= other_y < self.ny:
                    other = other_x * self.ny + other_y
                    if other in core_set:
                        dsu.union(key, other)
        roots: dict[int, int] = {}
        grid_labels = np.full(self.universe, -1, dtype=int)
        for key in sorted(core_set):
            root = dsu.find(key)
            roots.setdefault(root, len(roots))
            grid_labels[key] = roots[root]
        coords = np.floor((points - self.low) / self.width).astype(int)
        inside = np.all((coords >= 0) & (coords < self.shape_xy), axis=1)
        keys = coords[inside, 0] * self.ny + coords[inside, 1]
        labels = np.full(len(points), -1, dtype=int)
        labels[inside] = grid_labels[keys]
        self.last_diagnostics = {
            "clusters": len(roots),
            "retained_batches": retained,
            "noise_bound": noise_bound,
            "num_grids": self.universe,
            "kappa": len(self.offsets),
            "implementation": "reused-synopsis DP-DBSCAN with full DSU rebuild",
        }
        return labels


@dataclass(frozen=True)
class MosaicConfig:
    """Parameters for the independently implemented Mosaic baseline.

    The noise scale assumes fixed source labels. Recomputing DBSCAN labels
    from raw windows falls outside that assumption.
    """

    radius: float
    min_pts: int
    epsilon_effective: float
    bounds: Tuple[float, float, float, float]
    grid_size: int
    alpha: float = 1.50
    count_floor: float = 0.50
    filter_weight: float = 0.35
    influence_clip: float = 3.0
    clip_floor: float = 5.0
    sensitivity: float = 1.0
    seed: int = 7


class StaticMosaic:
    """Compute Mosaic predictions for a static window.

    Add Laplace noise to per-cluster cell counts, clip and smooth those
    counts, then choose the highest-scoring cluster in each eligible cell.
    Weaving fills gaps using neighboring labels. The returned point labels
    are for evaluation inside the trusted environment.
    """

    def __init__(self, cfg: MosaicConfig):
        if cfg.epsilon_effective <= 0:
            raise ValueError("epsilon_effective must be positive")
        if cfg.grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        if cfg.radius <= 0 or cfg.min_pts <= 0:
            raise ValueError("radius and min_pts must be positive")
        if cfg.alpha < 0:
            raise ValueError("alpha must be nonnegative")
        if not 0 <= cfg.filter_weight <= 1:
            raise ValueError("filter_weight must be in [0, 1]")
        if cfg.influence_clip <= 0:
            raise ValueError("influence_clip must be positive")
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.last_diagnostics: dict = {}

    def _point_cells(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_min, x_max, y_min, y_max = self.cfg.bounds
        low = np.asarray([x_min, y_min], dtype=float)
        high = np.asarray([x_max, y_max], dtype=float)
        span = high - low
        coordinates = np.floor((points - low) / span * self.cfg.grid_size).astype(int)
        # Include the upper endpoint of each public axis in the last cell.
        coordinates = np.where(coordinates == self.cfg.grid_size, self.cfg.grid_size - 1, coordinates)
        inside = np.all((coordinates >= 0) & (coordinates < self.cfg.grid_size), axis=1)
        keys = coordinates[:, 1] * self.cfg.grid_size + coordinates[:, 0]
        return inside, keys

    @staticmethod
    def _weave(cell_labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Fill one-cell gaps where adjacent labels agree in the four-neighborhood."""

        result = cell_labels.copy()
        ny, nx = result.shape
        # Exact same sequential scan order as the reference loop, without
        # calling np.unique() on <= 4 integers per empty cell.
        for y in range(ny):
            row = result[y]
            for x in range(nx):
                if row[x] >= 0:
                    continue
                n0 = n1 = n2 = n3 = -1
                k = 0
                if x > 0 and row[x - 1] >= 0:
                    n0 = int(row[x - 1]); k = 1
                if x + 1 < nx and row[x + 1] >= 0:
                    v = int(row[x + 1])
                    if k == 0:
                        n0 = v
                    else:
                        n1 = v
                    k += 1
                if y > 0 and result[y - 1, x] >= 0:
                    v = int(result[y - 1, x])
                    if k == 0:
                        n0 = v
                    elif k == 1:
                        n1 = v
                    else:
                        n2 = v
                    k += 1
                if y + 1 < ny and result[y + 1, x] >= 0:
                    v = int(result[y + 1, x])
                    if k == 0:
                        n0 = v
                    elif k == 1:
                        n1 = v
                    elif k == 2:
                        n2 = v
                    else:
                        n3 = v
                    k += 1
                if k < 2:
                    continue
                # Find smallest label with maximum frequency (>= 2), matching np.unique + argmax.
                vals = (n0, n1, n2, n3)[:k]
                best_val = -1
                best_cnt = 1
                for v in vals:
                    cnt = vals.count(v)
                    if cnt > best_cnt or (cnt == best_cnt and (best_val < 0 or v < best_val)):
                        best_cnt = cnt
                        best_val = v
                if best_cnt >= 2 and scores[best_val, y, x] > 0:
                    row[x] = best_val
        return result

    def fit_predict(
        self,
        points: np.ndarray,
        source_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if len(points) == 0:
            return np.empty(0, dtype=int)

        if source_labels is None:
            source_labels = dbscan_labels(points, self.cfg.radius, self.cfg.min_pts)
        cluster_ids = sorted(int(value) for value in np.unique(source_labels) if value >= 0)
        if not cluster_ids:
            self.last_diagnostics = {"clusters": 0, "implementation": "description-based independent reproduction"}
            return np.full(len(points), -1, dtype=int)

        inside, keys = self._point_cells(points)
        universe = self.cfg.grid_size**2
        histograms = np.zeros((len(cluster_ids), universe), dtype=float)
        src = np.asarray(source_labels, dtype=np.int64)
        valid = inside & (src >= 0)
        if np.any(valid):
            cid_arr = np.asarray(cluster_ids, dtype=np.int64)
            mapped = np.searchsorted(cid_arr, src[valid])
            np.add.at(histograms, (mapped, keys[valid]), 1.0)

        scale = self.cfg.sensitivity / self.cfg.epsilon_effective
        noisy = histograms + self.rng.laplace(0.0, scale, histograms.shape)
        cube = noisy.reshape(len(cluster_ids), self.cfg.grid_size, self.cfg.grid_size)

        # Clip noisy counts with a positive signal floor so high-budget dense
        # cells are not crushed down to zero as scale -> 0, then convolve.
        clip_cap = max(self.cfg.clip_floor, self.cfg.influence_clip * scale)
        clipped = np.clip(cube, 0.0, clip_cap)
        weight = self.cfg.filter_weight
        kernel = np.asarray(
            [[0.5 * weight, weight, 0.5 * weight],
             [weight, 1.0, weight],
             [0.5 * weight, weight, 0.5 * weight]],
            dtype=float,
        )
        kernel /= float(kernel.sum())
        smoothed = np.stack([convolve(layer, kernel, mode="constant", cval=0.0) for layer in clipped])
        scores = (1.0 - weight) * clipped + weight * smoothed

        winner = np.argmax(scores, axis=0)
        winning_score = np.max(scores, axis=0)
        # Positive count floor + noise margin ensures empty background cells do
        # not stay scale-invariantly misclassified as epsilon increases.
        threshold = self.cfg.count_floor + self.cfg.alpha * scale
        cell_labels = np.where(winning_score >= threshold, winner, -1).astype(int)
        cell_labels = self._weave(cell_labels, scores)

        predicted = np.full(len(points), -1, dtype=int)
        valid_indices = np.flatnonzero(inside)
        predicted[valid_indices] = cell_labels.ravel()[keys[valid_indices]]
        released_clusters = len(set(int(value) for value in cell_labels.ravel() if value >= 0))
        self.last_diagnostics = {
            "clusters": released_clusters,
            "source_clusters": len(cluster_ids),
            "epsilon_effective": self.cfg.epsilon_effective,
            "noise_scale": scale,
            "grid_size": self.cfg.grid_size,
            "alpha": self.cfg.alpha,
            "filter_weight": self.cfg.filter_weight,
            "influence_clip": self.cfg.influence_clip,
            "implementation": "description-based independent reproduction; not author source code",
        }
        return predicted
