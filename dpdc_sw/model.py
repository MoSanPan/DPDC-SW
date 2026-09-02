"""DPDC-SW continual-release core algorithm.

Each raw arrival batch is accessed exactly once by the standard Laplace
mechanism in :meth:`DPDCSW.step`.  The clustering contribution begins after
this privacy primitive: reusable-window aggregation is converted into lower
and upper core graphs that enclose the unknown non-private topology with a
public confidence level.  Cluster extraction, topology certification, border
assignment, and event generation use only private batch synopses and public
geometry, so they are differential-privacy post-processing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from .config import DPDCConfig
from .dynamic_forest import ExpirationAwareDynamicForest, ForestUpdate

Point = Tuple[float, float]
Cell = int


class PublicGrid:
    """A public fixed grid with data-independent radius neighborhoods."""

    def __init__(self, cfg: DPDCConfig):
        self.cfg = cfg
        self.nx = cfg.grid_size
        self.ny = cfg.grid_size
        self.size = self.nx * self.ny
        self.dx = (cfg.x_max - cfg.x_min) / self.nx
        self.dy = (cfg.y_max - cfg.y_min) / self.ny
        self.centers = np.empty((self.size, 2), dtype=float)
        for cell in range(self.size):
            ix, iy = self.to_xy(cell)
            self.centers[cell] = (
                cfg.x_min + (ix + 0.5) * self.dx,
                cfg.y_min + (iy + 0.5) * self.dy,
            )

        self.density_neighbors: List[np.ndarray] = []
        self.graph_neighbors: List[List[Cell]] = []
        rx = int(math.ceil(cfg.radius / self.dx))
        ry = int(math.ceil(cfg.radius / self.dy))
        radius2 = (cfg.radius + 1e-12) ** 2
        for cell in range(self.size):
            ix, iy = self.to_xy(cell)
            local: List[Cell] = []
            for oy in range(max(0, iy - ry), min(self.ny, iy + ry + 1)):
                for ox in range(max(0, ix - rx), min(self.nx, ix + rx + 1)):
                    other = oy * self.nx + ox
                    delta = self.centers[cell] - self.centers[other]
                    if float(delta @ delta) <= radius2:
                        local.append(other)
            self.density_neighbors.append(np.asarray(local, dtype=int))
            self.graph_neighbors.append([other for other in local if other != cell])
        self.graph_sources = np.fromiter(
            (
                cell
                for cell, local in enumerate(self.graph_neighbors)
                for _ in local
            ),
            dtype=np.int64,
        )
        self.graph_targets = np.fromiter(
            (other for local in self.graph_neighbors for other in local),
            dtype=np.int64,
        )

    def to_xy(self, cell: Cell) -> Tuple[int, int]:
        return cell % self.nx, cell // self.nx

    def point_to_cell(self, point: Point) -> Cell | None:
        x, y = point
        if not (self.cfg.x_min <= x <= self.cfg.x_max):
            return None
        if not (self.cfg.y_min <= y <= self.cfg.y_max):
            return None
        ix = min(self.nx - 1, int((x - self.cfg.x_min) / self.dx))
        iy = min(self.ny - 1, int((y - self.cfg.y_min) / self.dy))
        return iy * self.nx + ix

    def cells_for_points(self, points: Sequence[Point]) -> np.ndarray:
        """Vectorized point_to_cell, with -1 for points outside public bounds."""
        array = np.asarray(points, dtype=float).reshape(-1, 2)
        cells = np.full(len(array), -1, dtype=np.int64)
        valid_mask = (
            (array[:, 0] >= self.cfg.x_min)
            & (array[:, 0] <= self.cfg.x_max)
            & (array[:, 1] >= self.cfg.y_min)
            & (array[:, 1] <= self.cfg.y_max)
        )
        valid = array[valid_mask]
        ix = np.minimum(self.nx - 1, ((valid[:, 0] - self.cfg.x_min) / self.dx).astype(np.int64))
        iy = np.minimum(self.ny - 1, ((valid[:, 1] - self.cfg.y_min) / self.dy).astype(np.int64))
        cells[valid_mask] = iy * self.nx + ix
        return cells

    def histogram(self, points: Sequence[Point]) -> np.ndarray:
        array = np.asarray(points, dtype=float)
        if array.size == 0:
            return np.zeros(self.size, dtype=float)
        array = array.reshape(-1, 2)
        mask = (
            (array[:, 0] >= self.cfg.x_min)
            & (array[:, 0] <= self.cfg.x_max)
            & (array[:, 1] >= self.cfg.y_min)
            & (array[:, 1] <= self.cfg.y_max)
        )
        valid = array[mask]
        if valid.size == 0:
            return np.zeros(self.size, dtype=float)
        ix = np.minimum(
            self.nx - 1,
            ((valid[:, 0] - self.cfg.x_min) / self.dx).astype(np.int64),
        )
        iy = np.minimum(
            self.ny - 1,
            ((valid[:, 1] - self.cfg.y_min) / self.dy).astype(np.int64),
        )
        cells = iy * self.nx + ix
        return np.bincount(cells, minlength=self.size).astype(float, copy=False)


@dataclass
class PrivateBatch:
    release_index: int
    timestamp: int
    histogram: np.ndarray
    density_contribution: np.ndarray
    cell_variance: float
    epsilon: float


class RollingPrivacyAccountant:
    """Audit event-level privacy for a continual release sequence.

    Neighboring streams differ in one observation in one timestamp database.
    Only that batch mechanism changes; all later window uses are
    post-processing of the same synopsis.  The sequence bound is therefore
    the maximum per-batch spend, not the sum over retained batches.
    """

    def __init__(self, epsilon: float, window_size: int):
        self.epsilon = float(epsilon)
        self.window_size = int(window_size)
        self.history: Deque[Tuple[int, float]] = deque()
        self.records: List[dict] = []

    def spend(self, release_index: int, amount: float) -> float:
        self.history.append((release_index, float(amount)))
        sequence_bound = max(value for _, value in self.history)
        if sequence_bound > self.epsilon + 1e-10:
            raise RuntimeError(
                f"event-level privacy budget exceeded: "
                f"{sequence_bound:.6g} > {self.epsilon:.6g}"
            )
        self.records.append(
            {
                "release_index": release_index,
                "epsilon_spent": float(amount),
                "sequence_epsilon": sequence_bound,
            }
        )
        return sequence_bound


def private_histogram(
    raw: np.ndarray,
    epsilon: float,
    sensitivity: float,
    rng: np.random.Generator,
    nonnegative: bool,
) -> Tuple[np.ndarray, float]:
    scale = sensitivity / epsilon
    estimate = raw + rng.laplace(0.0, scale, raw.size)
    if nonnegative:
        estimate = np.maximum(estimate, 0.0)
    return estimate, 2.0 * scale * scale


def private_components(active: Set[Cell], grid: PublicGrid) -> List[Set[Cell]]:
    """Return connected components of the private core graph ``G_t^c``."""

    remaining = set(active)
    components: List[Set[Cell]] = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        component = {start}
        stack = [start]
        while stack:
            cell = stack.pop()
            for other in grid.graph_neighbors[cell]:
                if other in remaining:
                    remaining.remove(other)
                    component.add(other)
                    stack.append(other)
        components.append(component)
    return sorted(components, key=lambda part: (-len(part), min(part)))


def evolution_events(
    previous: Sequence[Set[Cell]], current: Sequence[Set[Cell]], timestamp: int
) -> List[dict]:
    """Return the complete overlap-graph event record used as ground truth."""

    old = list(previous)
    new = list(current)
    events: List[dict] = []
    old_to_new = [[j for j, now in enumerate(new) if before & now] for before in old]
    new_to_old = [[i for i, before in enumerate(old) if before & now] for now in new]
    for i, matches in enumerate(old_to_new):
        if not matches:
            events.append({"time": timestamp, "type": "death", "before": [sorted(old[i])], "after": []})
        elif len(matches) > 1:
            events.append({"time": timestamp, "type": "split", "before": [sorted(old[i])], "after": [sorted(new[j]) for j in matches]})
        elif old[i] - new[matches[0]]:
            events.append({"time": timestamp, "type": "shrink", "before": [sorted(old[i])], "after": [sorted(new[matches[0]])]})
    for j, matches in enumerate(new_to_old):
        if not matches:
            events.append({"time": timestamp, "type": "birth", "before": [], "after": [sorted(new[j])]})
        elif len(matches) > 1:
            events.append({"time": timestamp, "type": "merge", "before": [sorted(old[i]) for i in matches], "after": [sorted(new[j])]})
    return events


def release_evolution_events(
    previous: Sequence[Set[Cell]],
    current: Sequence[Set[Cell]],
    timestamp: int,
    min_component_cells: int = 16,
    min_change_ratio: float = 0.05,
) -> List[dict]:
    """Suppress unsupported overlap-graph events in a released partition.

    A single boundary cell can otherwise create a split or merge whenever DP
    noise changes connectivity.  The public support and overlap thresholds are
    applied uniformly to every evaluated method and are pure post-processing.
    ``evolution_events`` remains the unfiltered reference definition.
    """

    old = [set(part) for part in previous]
    new = [set(part) for part in current]
    events: List[dict] = []
    # Compute each intersection only once. This also handles overlapping
    # region families produced by the shared point-label evaluation adapter.
    overlaps: Dict[Tuple[int, int], int] = {}
    old_to_new: List[List[int]] = [[] for _ in old]
    new_to_old: List[List[int]] = [[] for _ in new]
    for i, before in enumerate(old):
        for j, after in enumerate(new):
            count = len(before & after)
            if count:
                overlaps[i, j] = count
                old_to_new[i].append(j)
                new_to_old[j].append(i)

    sorted_old: Dict[int, List[int]] = {}
    sorted_new: Dict[int, List[int]] = {}

    def old_cells(i: int) -> List[int]:
        if i not in sorted_old:
            sorted_old[i] = sorted(old[i])
        return sorted_old[i].copy()

    def new_cells(j: int) -> List[int]:
        if j not in sorted_new:
            sorted_new[j] = sorted(new[j])
        return sorted_new[j].copy()

    for i, matches in enumerate(old_to_new):
        before = old[i]
        if not matches:
            if len(before) >= min_component_cells:
                events.append(
                    {"time": timestamp, "type": "death", "before": [old_cells(i)], "after": []}
                )
            continue

        significant = [
            j
            for j in matches
            if len(new[j]) >= min_component_cells
            and overlaps[i, j] / max(len(before), 1) >= min_change_ratio
        ]
        if len(significant) > 1:
            events.append(
                {
                    "time": timestamp,
                    "type": "split",
                    "before": [old_cells(i)],
                    "after": [new_cells(j) for j in significant],
                }
            )
        elif len(matches) == 1:
            after = new[matches[0]]
            intersection = overlaps[i, matches[0]]
            lost = len(before) - intersection
            if (
                len(before) + len(after) - intersection >= min_component_cells
                and lost / max(len(before), 1) >= min_change_ratio
            ):
                events.append(
                    {
                        "time": timestamp,
                        "type": "shrink",
                        "before": [old_cells(i)],
                        "after": [new_cells(matches[0])],
                    }
                )

    for j, matches in enumerate(new_to_old):
        after = new[j]
        if not matches:
            if len(after) >= min_component_cells:
                events.append(
                    {"time": timestamp, "type": "birth", "before": [], "after": [new_cells(j)]}
                )
            continue

        significant = [
            i
            for i in matches
            if len(old[i]) >= min_component_cells
            and overlaps[i, j] / max(len(after), 1) >= min_change_ratio
        ]
        if len(significant) > 1:
            events.append(
                {
                    "time": timestamp,
                    "type": "merge",
                    "before": [old_cells(i) for i in significant],
                    "after": [new_cells(j)],
                }
            )
    return events


@dataclass
class TopologyCertificate:
    """Lower/upper topology envelopes derived from one private density state."""

    certain_cores: Set[Cell]
    possible_cores: Set[Cell]
    uncertain_cores: Set[Cell]
    lower_components: List[Set[Cell]]
    upper_components: List[Set[Cell]]
    separation_certified_components: List[Set[Cell]]
    exact_components: List[Set[Cell]]
    ambiguous_upper_components: List[Set[Cell]]
    certified_events: List[dict]
    beta: float


@dataclass
class ClusterSnapshot:
    active_cores: Set[Cell]
    components: List[Set[Cell]]
    cell_labels: np.ndarray
    added: Set[Cell]
    removed: Set[Cell]
    events: List[dict]
    topology: TopologyCertificate


@dataclass
class StepResult:
    timestamp: int
    release_index: int
    private_histogram: np.ndarray
    private_density: np.ndarray
    lower_density: np.ndarray
    upper_density: np.ndarray
    certificate_lower_density: np.ndarray
    certificate_upper_density: np.ndarray
    clusters: ClusterSnapshot
    epsilon_spent: float
    rolling_epsilon: float
    runtime_seconds: float
    diagnostics: dict = field(default_factory=dict)


class DPDCSW:
    """One-time private synopses with continual cluster/event release."""

    def __init__(self, cfg: DPDCConfig):
        cfg.validate()
        self.cfg = cfg
        self.grid = PublicGrid(cfg)
        rows: List[int] = []
        columns: List[int] = []
        for cell, neighbors in enumerate(self.grid.density_neighbors):
            rows.extend([cell] * len(neighbors))
            columns.extend(neighbors)
        self.density_operator = csr_matrix(
            (np.ones(len(rows), dtype=float), (rows, columns)),
            shape=(self.grid.size, self.grid.size),
        )
        self.density_neighbor_counts = np.asarray(
            self.density_operator.sum(axis=1)
        ).ravel()
        self.rng = np.random.default_rng(cfg.seed)
        self.accountant = RollingPrivacyAccountant(cfg.epsilon, cfg.window_size)
        self.batches: Deque[PrivateBatch] = deque()
        self.window_histogram = np.zeros(self.grid.size, dtype=float)
        self.window_cell_variance = 0.0
        self.active: Set[Cell] = set()
        self.active_mask = np.zeros(self.grid.size, dtype=bool)
        self.components: List[Set[Cell]] = []
        self.dynamic_forest = ExpirationAwareDynamicForest(self.grid.graph_neighbors)
        self.topology: TopologyCertificate | None = None
        self.release_index = 0

    def _window_state(self) -> Tuple[np.ndarray, float]:
        return self.window_histogram, self.window_cell_variance

    def _density_and_bounds(
        self, histogram: np.ndarray, cell_variance: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        density = np.asarray(self.density_operator @ histogram).ravel()
        cap = self.cfg.margin_cap_ratio * self.cfg.min_pts
        sigma = np.sqrt(np.maximum(0.0, self.density_neighbor_counts * cell_variance))
        margin = np.minimum(cap, self.cfg.confidence_z * sigma)
        return density, density - margin, density + margin, margin

    def _certified_cores(self, lower: np.ndarray, upper: np.ndarray) -> Set[Cell]:
        """Use separate entry and retention conditions to reduce noisy flips."""

        entry = lower >= self.cfg.min_pts
        threshold = self.cfg.min_pts - self.cfg.hysteresis_ratio * (
            upper - lower
        ) / 2.0
        stay = self.active_mask & (upper >= threshold)
        return set(map(int, np.flatnonzero(entry | stay)))

    def _certificate_bounds(
        self,
        density: np.ndarray,
        retained_batches: int,
        epsilon_spent: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a simultaneous Laplace-sum envelope for all grid densities.

        If ``M`` independent ``Lap(b)`` variables enter a density query, their
        sum is sub-exponential.  With
        ``L = log(2 * |G| / beta)``, the public margin

        ``max(b * sqrt(8 M L), 2 sqrt(2) b L)``

        controls all grid cells simultaneously by a union bound.  ``beta`` is
        solely a utility-confidence parameter; the privacy guarantee remains
        event-level epsilon-DP.
        """

        if math.isinf(epsilon_spent):
            margin = np.zeros_like(density)
            return density.copy(), density.copy(), margin
        scale = self.cfg.sensitivity / epsilon_spent
        term_counts = retained_batches * self.density_neighbor_counts
        log_term = math.log(2.0 * self.grid.size / self.cfg.certificate_beta)
        gaussian_regime = scale * np.sqrt(8.0 * term_counts * log_term)
        exponential_regime = np.full_like(
            density, 2.0 * math.sqrt(2.0) * scale * log_term
        )
        margin = np.maximum(gaussian_regime, exponential_regime)
        return density - margin, density + margin, margin

    @staticmethod
    def _component_key(component: Set[Cell]) -> Tuple[int, ...]:
        return tuple(sorted(component))

    @staticmethod
    def _event_key(event: dict) -> tuple:
        before = tuple(sorted(tuple(sorted(part)) for part in event.get("before", [])))
        after = tuple(sorted(tuple(sorted(part)) for part in event.get("after", [])))
        return int(event["time"]), str(event["type"]), before, after

    def _topology_certificate(
        self,
        lower_density: np.ndarray,
        upper_density: np.ndarray,
        timestamp: int,
    ) -> TopologyCertificate:
        certain = {
            cell for cell in range(self.grid.size)
            if lower_density[cell] >= self.cfg.min_pts
        }
        possible = {
            cell for cell in range(self.grid.size)
            if upper_density[cell] >= self.cfg.min_pts
        }
        lower_components = private_components(certain, self.grid)
        upper_components = private_components(possible, self.grid)
        lower_keys = {self._component_key(part): part for part in lower_components}
        upper_keys = {self._component_key(part): part for part in upper_components}
        exact_keys = sorted(set(lower_keys) & set(upper_keys))
        exact_components = [set(lower_keys[key]) for key in exact_keys]
        exact_key_set = set(exact_keys)
        separation_certified: List[Set[Cell]] = []
        for upper_part in upper_components:
            contained = [
                lower_part
                for lower_part in lower_components
                if lower_part <= upper_part
            ]
            if len(contained) == 1:
                separation_certified.append(set(contained[0]))
        ambiguous_upper = [
            set(part)
            for part in upper_components
            if self._component_key(part) not in exact_key_set
        ]

        certified_events: List[dict] = []
        if self.topology is not None:
            previous_lower = {
                self._component_key(part)
                for part in self.topology.lower_components
            }
            previous_upper = {
                self._component_key(part)
                for part in self.topology.upper_components
            }
            current_lower = set(lower_keys)
            current_upper = set(upper_keys)
            # This deliberately uses a strong sufficient condition.  When the
            # lower and upper partitions coincide at both endpoints, every
            # intermediate true partition is identical and the deterministic
            # event extractor is certified without an extra modeling claim.
            if (
                previous_lower == previous_upper
                and current_lower == current_upper
            ):
                certified_events = release_evolution_events(
                    previous=self.topology.lower_components,
                    current=lower_components,
                    timestamp=timestamp,
                )

        return TopologyCertificate(
            certain_cores=certain,
            possible_cores=possible,
            uncertain_cores=possible - certain,
            lower_components=[set(part) for part in lower_components],
            upper_components=[set(part) for part in upper_components],
            separation_certified_components=separation_certified,
            exact_components=exact_components,
            ambiguous_upper_components=ambiguous_upper,
            certified_events=certified_events,
            beta=self.cfg.certificate_beta,
        )

    def _labels(self, density: np.ndarray, components: Sequence[Set[Cell]]) -> np.ndarray:
        """Assign cores and optional borders using ``(density, -cell)`` ties."""

        labels = np.full(self.grid.size, -1, dtype=int)
        core_mask = np.zeros(self.grid.size, dtype=bool)
        for cluster_id, component in enumerate(components):
            cells = np.fromiter(component, dtype=np.int64)
            labels[cells] = cluster_id
            core_mask[cells] = True

        # Only a core cell may claim a border cell.  Building candidates from
        # core edges avoids a full-grid scan and prevents the old accidental
        # transitive expansion through previously assigned border cells.
        sources = self.grid.graph_sources
        targets = self.grid.graph_targets
        eligible = core_mask[sources] & ~core_mask[targets]
        sources = sources[eligible]
        targets = targets[eligible]
        if targets.size:
            best_density = np.full(self.grid.size, -np.inf, dtype=float)
            np.maximum.at(best_density, targets, density[sources])
            density_winner = density[sources] == best_density[targets]
            winning_sources = sources[density_winner]
            winning_targets = targets[density_winner]
            sentinel = np.iinfo(np.int64).max
            best_core = np.full(self.grid.size, sentinel, dtype=np.int64)
            np.minimum.at(best_core, winning_targets, winning_sources)
            borders = np.flatnonzero(best_core != sentinel)
            labels[borders] = labels[best_core[borders]]
        return labels

    @staticmethod
    def labels_for_cells(cells: np.ndarray, snapshot: ClusterSnapshot) -> np.ndarray:
        cells = np.asarray(cells, dtype=np.int64)
        labels = np.full(len(cells), -1, dtype=int)
        valid = cells >= 0
        labels[valid] = snapshot.cell_labels[cells[valid]]
        return labels

    def labels_for_points(self, points: Sequence[Point], snapshot: ClusterSnapshot) -> np.ndarray:
        return self.labels_for_cells(self.grid.cells_for_points(points), snapshot)

    def _expiration_scores(
        self,
        active: Set[Cell],
        timestamp: int,
        epsilon_spent: float,
        score_cells: Set[Cell] | None = None,
    ) -> Dict[Cell, int]:
        """Predict certified no-arrival core expiration from retained synopses.

        The score is used only to choose among graph-valid forest edges.  It
        therefore cannot change the maintained component partition.
        """

        selected = active if score_cells is None else active & score_cells
        if not selected:
            return {}
        if not self.cfg.expiration_aware or not self.batches:
            return {cell: timestamp + 1 for cell in selected}
        cells = np.asarray(sorted(selected), dtype=int)
        contributions = np.vstack(
            [batch.density_contribution[cells] for batch in self.batches]
        )
        suffix = contributions.sum(axis=0)
        scores = np.full(cells.size, timestamp + len(self.batches) + 1, dtype=int)
        unresolved = np.ones(cells.size, dtype=bool)
        scale = 0.0 if math.isinf(epsilon_spent) else self.cfg.sensitivity / epsilon_spent
        log_term = math.log(2.0 * self.grid.size / self.cfg.certificate_beta)
        neighbor_counts = self.density_neighbor_counts[cells]
        for removed_batches in range(1, len(self.batches) + 1):
            suffix = suffix - contributions[removed_batches - 1]
            retained = len(self.batches) - removed_batches
            term_counts = retained * neighbor_counts
            gaussian = scale * np.sqrt(8.0 * term_counts * log_term)
            exponential = 2.0 * math.sqrt(2.0) * scale * log_term
            margin = np.maximum(gaussian, exponential) if retained else np.zeros_like(suffix)
            expires = unresolved & ((suffix - margin) < self.cfg.min_pts)
            scores[expires] = timestamp + removed_batches
            unresolved[expires] = False
            if not unresolved.any():
                break
        return {int(cell): int(score) for cell, score in zip(cells, scores)}

    def _dynamic_components(
        self,
        target: Set[Cell],
        timestamp: int,
        epsilon_spent: float,
    ) -> Tuple[List[Set[Cell]], ForestUpdate, float, float]:
        """Maintain connectivity incrementally, with an exact rebuild fallback."""

        started = time.perf_counter()
        union_size = len(target | self.dynamic_forest.active)
        changed = len(target ^ self.dynamic_forest.active)
        change_ratio = changed / union_size if union_size else 0.0
        backend = self.cfg.connectivity_backend
        should_rebuild = (
            backend == "rebuild"
            or not self.dynamic_forest.active
            or (backend == "hybrid" and change_ratio >= self.cfg.dynamic_rebuild_ratio)
        )
        # Horizons only rank edges touched by this update.  A deletion can
        # repair only its previous component; an insertion can link only to
        # its active public neighbors.  Restricting the score calculation to
        # those cells preserves every edge comparison made by EADF while
        # avoiding a full active-graph score pass on localized changes.
        expiration: Dict[Cell, int] = {}
        if changed or should_rebuild:
            if should_rebuild:
                score_cells = set(target)
            else:
                added = target - self.dynamic_forest.active
                removed = self.dynamic_forest.active - target
                score_cells = set(added)
                affected_ids = {
                    self.dynamic_forest.component_of[cell]
                    for cell in removed
                    if cell in self.dynamic_forest.component_of
                }
                for component_id in affected_ids:
                    score_cells.update(
                        self.dynamic_forest.component_members[component_id] & target
                    )
                for cell in added:
                    score_cells.update(
                        other
                        for other in self.grid.graph_neighbors[cell]
                        if other in target
                    )
            expiration = self._expiration_scores(
                target, timestamp, epsilon_spent, score_cells
            )
        if should_rebuild:
            update = self.dynamic_forest.rebuild(target, expiration)
        else:
            update = self.dynamic_forest.update(target, expiration)
        if self.cfg.verify_dynamic_forest:
            self.dynamic_forest.assert_matches_rebuild()
        elapsed = time.perf_counter() - started
        return self.dynamic_forest.components(), update, change_ratio, elapsed

    def _release_from_histogram(
        self,
        timestamp: int,
        histogram: np.ndarray,
        cell_variance: float,
        epsilon_spent: float,
        privacy_bound: float,
        retained_batches: int,
        started: float,
    ) -> StepResult:
        """Apply the shared density/core/CC/event backend to a private histogram."""

        density, lower, upper, margin = self._density_and_bounds(
            histogram, cell_variance
        )
        certificate_lower, certificate_upper, certificate_margin = (
            self._certificate_bounds(density, retained_batches, epsilon_spent)
        )
        target = self._certified_cores(lower, upper)
        if self.cfg.enable_topology_certificates:
            topology = self._topology_certificate(
                certificate_lower, certificate_upper, timestamp
            )
        else:
            topology = TopologyCertificate(
                certain_cores=set(),
                possible_cores=set(),
                uncertain_cores=set(),
                lower_components=[],
                upper_components=[],
                separation_certified_components=[],
                exact_components=[],
                ambiguous_upper_components=[],
                certified_events=[],
                beta=self.cfg.certificate_beta,
            )
        previous_active = set(self.active)
        previous_components = [set(part) for part in self.components]
        components, forest_update, change_ratio, connectivity_runtime = (
            self._dynamic_components(target, timestamp, epsilon_spent)
        )
        labels = self._labels(density, components)
        events = release_evolution_events(previous_components, components, timestamp)
        snapshot = ClusterSnapshot(
            active_cores=set(target),
            components=[set(part) for part in components],
            cell_labels=labels,
            added=target - previous_active,
            removed=previous_active - target,
            events=events,
            topology=topology,
        )
        self.active = set(target)
        self.active_mask.fill(False)
        if target:
            self.active_mask[np.fromiter(target, dtype=int)] = True
        self.components = [set(part) for part in components]
        self.topology = topology
        result = StepResult(
            timestamp=timestamp,
            release_index=self.release_index,
            private_histogram=histogram.copy(),
            private_density=density,
            lower_density=lower,
            upper_density=upper,
            certificate_lower_density=certificate_lower,
            certificate_upper_density=certificate_upper,
            clusters=snapshot,
            epsilon_spent=epsilon_spent,
            rolling_epsilon=privacy_bound,
            runtime_seconds=time.perf_counter() - started,
            diagnostics={
                "window_size": retained_batches,
                "core_cells": len(target),
                "clusters": len(components),
                "core_graph_edges": forest_update.tree_edges + forest_update.non_tree_edges,
                "added_cores": len(snapshot.added),
                "removed_cores": len(snapshot.removed),
                "connectivity_backend": forest_update.mode,
                "connectivity_runtime_seconds": connectivity_runtime,
                "changed_core_ratio": change_ratio,
                "forest_tree_edges": forest_update.tree_edges,
                "forest_non_tree_edges": forest_update.non_tree_edges,
                "forest_tree_links": forest_update.tree_links,
                "forest_tree_cuts": forest_update.tree_cuts,
                "forest_replacement_links": forest_update.replacement_links,
                "forest_replacement_probes": forest_update.replacement_probes,
                "forest_churn": forest_update.forest_churn,
                "mean_margin": float(np.mean(margin)),
                "mean_certificate_margin": float(np.mean(certificate_margin)),
                "topology_certificates_enabled": self.cfg.enable_topology_certificates,
                "certain_core_cells": len(topology.certain_cores),
                "possible_core_cells": len(topology.possible_cores),
                "uncertain_core_cells": len(topology.uncertain_cores),
                "core_state_certification_rate": (
                    1.0 - len(topology.uncertain_cores) / self.grid.size
                    if self.cfg.enable_topology_certificates
                    else math.nan
                ),
                "exact_topology_components": len(topology.exact_components),
                "separation_certified_components": len(
                    topology.separation_certified_components
                ),
                "lower_topology_components": len(topology.lower_components),
                "upper_topology_components": len(topology.upper_components),
                "exact_component_rate": (
                    len(topology.exact_components)
                    / len(topology.lower_components)
                    if topology.lower_components
                    else (
                        float(not topology.upper_components)
                        if self.cfg.enable_topology_certificates
                        else math.nan
                    )
                ),
                "separation_certification_rate": (
                    len(topology.separation_certified_components)
                    / len(topology.lower_components)
                    if topology.lower_components
                    else (
                        float(not topology.upper_components)
                        if self.cfg.enable_topology_certificates
                        else math.nan
                    )
                ),
                "ambiguous_topology_components": len(
                    topology.ambiguous_upper_components
                ),
                "certified_events": len(topology.certified_events),
            },
        )
        # Include diagnostics and complete snapshot construction in this timer.
        result.runtime_seconds = time.perf_counter() - started
        self.release_index += 1
        return result

    def step(self, timestamp: int, points: Sequence[Point]) -> StepResult:
        started = time.perf_counter()
        epsilon_t = self.cfg.epsilon_per_batch
        rolling = self.accountant.spend(self.release_index, epsilon_t)
        raw = self.grid.histogram(points)
        estimate, variance = private_histogram(
            raw,
            epsilon_t,
            self.cfg.sensitivity,
            self.rng,
            self.cfg.nonnegative_histogram,
        )
        density_contribution = np.asarray(self.density_operator @ estimate).ravel()
        private_batch = PrivateBatch(
            self.release_index,
            timestamp,
            estimate,
            density_contribution,
            variance,
            epsilon_t,
        )
        self.batches.append(private_batch)
        self.window_histogram += private_batch.histogram
        self.window_cell_variance += private_batch.cell_variance
        while len(self.batches) > self.cfg.window_size:
            expired = self.batches.popleft()
            self.window_histogram -= expired.histogram
            self.window_cell_variance -= expired.cell_variance

        histogram, window_variance = self._window_state()
        return self._release_from_histogram(
            timestamp=timestamp,
            histogram=histogram,
            cell_variance=window_variance,
            epsilon_spent=epsilon_t,
            privacy_bound=rolling,
            retained_batches=len(self.batches),
            started=started,
        )
