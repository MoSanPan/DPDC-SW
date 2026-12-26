"""Configuration and validation for DPDC-SW."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DPDCConfig:
    """Continual-release private density-clustering parameters.

    ``window_size`` is the number of retained arrival batches.  Privacy is
    event-level: neighboring streams differ by one point in one batch.
    Reusing that batch synopsis in later windows is post-processing.
    """

    x_min: float = 0.0
    x_max: float = 100.0
    y_min: float = 0.0
    y_max: float = 100.0
    grid_size: int = 24
    radius: float = 9.0
    min_pts: float = 70.0
    window_size: int = 6
    epsilon: float = 1.0
    adjacency: str = "add_remove"
    confidence_z: float = 0.50
    margin_cap_ratio: float = 0.40
    # Additional retention width for the hysteresis rule. Zero uses only the
    # lower/upper operating interval determined by ``confidence_z``.
    hysteresis_ratio: float = 0.0
    # Failure probability for the simultaneous topology certificate.  This is
    # a utility-confidence parameter and is unrelated to approximate DP.
    certificate_beta: float = 0.05
    # Clipping every noisy batch at zero introduces positive bias in empty
    # cells, so the unbiased Laplace measurements are retained by default.
    nonnegative_histogram: bool = False
    # Connectivity is maintained from core-state insertions and deletions.
    # ``hybrid`` falls back to a full rebuild when a release changes too much
    # of the active graph; both paths return the exact same partition.
    connectivity_backend: str = "dynamic"
    dynamic_rebuild_ratio: float = 0.50
    expiration_aware: bool = True
    verify_dynamic_forest: bool = False
    # Optional topology certificates require two additional graph traversals.
    enable_topology_certificates: bool = False
    seed: int = 7
    # Thresholds for events on the core partitions of adjacent releases.
    min_component_cells: int = 16
    min_change_ratio: float = 0.05

    @property
    def sensitivity(self) -> float:
        return 1.0 if self.adjacency == "add_remove" else 2.0

    @property
    def epsilon_per_batch(self) -> float:
        """One observation changes one batch mechanism, so it uses epsilon."""

        return self.epsilon

    def validate(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("spatial bounds must satisfy max > min")
        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        if self.radius <= 0 or self.min_pts <= 0:
            raise ValueError("radius and min_pts must be positive")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.min_component_cells < 1:
            raise ValueError("min_component_cells must be positive")
        if not 0 <= self.min_change_ratio <= 1:
            raise ValueError("min_change_ratio must be in [0, 1]")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if self.adjacency not in {"add_remove", "replace"}:
            raise ValueError("adjacency must be 'add_remove' or 'replace'")
        if self.confidence_z < 0:
            raise ValueError("confidence_z must be nonnegative")
        if not 0 <= self.margin_cap_ratio <= 1:
            raise ValueError("margin_cap_ratio must be in [0, 1]")
        if not 0 <= self.hysteresis_ratio <= 1:
            raise ValueError("hysteresis_ratio must be in [0, 1]")
        if not 0 < self.certificate_beta < 1:
            raise ValueError("certificate_beta must be in (0, 1)")
        if self.connectivity_backend not in {"dynamic", "hybrid", "rebuild"}:
            raise ValueError("connectivity_backend must be 'dynamic', 'hybrid', or 'rebuild'")
        if not 0 < self.dynamic_rebuild_ratio <= 1:
            raise ValueError("dynamic_rebuild_ratio must be in (0, 1]")
