"""Core and baseline regressions that do not require external data."""

from __future__ import annotations

import unittest

import numpy as np

from dpdc_sw import (
    DPDCConfig,
    DPDCSW,
    ExpirationAwareDynamicForest,
    IndependentWindowDPDC,
)
from dpdc_sw.baselines import DPDBSCANConfig, MosaicConfig, StaticDPDBSCAN, StaticMosaic
from dpdc_sw.model import PublicGrid, private_components, release_evolution_events


class DPDCSWTests(unittest.TestCase):
    def test_dynamic_forest_matches_rebuild_under_random_flips(self) -> None:
        cfg = DPDCConfig(grid_size=10, radius=15, min_pts=1)
        grid = PublicGrid(cfg)
        forest = ExpirationAwareDynamicForest(grid.graph_neighbors)
        rng = np.random.default_rng(91)
        active: set[int] = set()
        for timestamp in range(100):
            flips = rng.choice(grid.size, size=8, replace=False)
            for cell in flips:
                cell = int(cell)
                if cell in active:
                    active.remove(cell)
                else:
                    active.add(cell)
            expiration = {cell: timestamp + 1 + cell % 7 for cell in active}
            forest.update(active, expiration)
            forest.assert_matches_rebuild()
            self.assertEqual(
                {frozenset(part) for part in forest.components()},
                {frozenset(part) for part in private_components(active, grid)},
            )

    def test_dynamic_deletion_uses_replacement_before_split(self) -> None:
        # 0--1--2 with the public replacement edge 0--2.  Removing a tree
        # bridge elsewhere must retain connectivity whenever a crossing edge
        # survives in the induced graph.
        neighbors = ((1, 2), (0, 2), (0, 1))
        forest = ExpirationAwareDynamicForest(neighbors)
        forest.update({0, 1, 2}, {0: 5, 1: 2, 2: 6})
        forest.update({0, 2}, {0: 5, 2: 6})
        self.assertEqual(forest.components(), [{0, 2}])
        forest.assert_matches_rebuild()

    def test_dynamic_deletion_reports_true_split_exactly(self) -> None:
        neighbors = ((1,), (0, 2), (1,))
        forest = ExpirationAwareDynamicForest(neighbors)
        forest.update({0, 1, 2})
        update = forest.update({0, 2})
        self.assertEqual(
            {frozenset(part) for part in forest.components()},
            {frozenset({0}), frozenset({2})},
        )
        self.assertGreaterEqual(update.replacement_probes, 0)
        forest.assert_matches_rebuild()

    def test_dpdc_dynamic_and_rebuild_backends_are_utility_identical(self) -> None:
        common = dict(
            grid_size=12,
            radius=12,
            min_pts=8,
            window_size=4,
            epsilon=float("inf"),
            confidence_z=0,
            seed=8,
        )
        dynamic = DPDCSW(DPDCConfig(**common, connectivity_backend="dynamic"))
        rebuild = DPDCSW(DPDCConfig(**common, connectivity_backend="rebuild"))
        rng = np.random.default_rng(18)
        for timestamp in range(20):
            points = [tuple(point) for point in rng.uniform(0, 100, size=(160, 2))]
            dynamic_result = dynamic.step(timestamp, points)
            rebuild_result = rebuild.step(timestamp, points)
            self.assertEqual(
                {frozenset(part) for part in dynamic_result.clusters.components},
                {frozenset(part) for part in rebuild_result.clusters.components},
            )
            np.testing.assert_array_equal(
                dynamic_result.clusters.cell_labels,
                rebuild_result.clusters.cell_labels,
            )
            self.assertIn(
                dynamic_result.diagnostics["connectivity_backend"],
                {"dynamic", "rebuild"},
            )

    def test_rolling_budget_never_exceeds_epsilon(self) -> None:
        cfg = DPDCConfig(
            grid_size=8,
            radius=20,
            min_pts=5,
            window_size=4,
            epsilon=1.0,
            confidence_z=0,
            seed=3,
        )
        model = DPDCSW(cfg)
        points = [(25.0, 25.0)] * 20
        rolling = []
        for timestamp in range(12):
            rolling.append(model.step(timestamp, points).rolling_epsilon)
        self.assertLessEqual(max(rolling), 1.0 + 1e-12)
        self.assertTrue(all(abs(value - 1.0) < 1e-12 for value in rolling))

    def test_private_components_extract_core_graph_connectivity(self) -> None:
        cfg = DPDCConfig(grid_size=3, radius=40, min_pts=1)
        grid = PublicGrid(cfg)
        components = private_components({0, 1, 3, 8}, grid)
        self.assertEqual(components, [{0, 1, 3}, {8}])

    def test_event_filter_rejects_one_cell_split_branch(self) -> None:
        previous = [set(range(40))]
        current = [set(range(39)), {39}]
        events = release_evolution_events(previous, current, timestamp=1)
        self.assertFalse(any(event["type"] == "split" for event in events))

    def test_event_filter_keeps_supported_split(self) -> None:
        previous = [set(range(40))]
        current = [set(range(20)), set(range(20, 40))]
        events = release_evolution_events(previous, current, timestamp=1)
        splits = [event for event in events if event["type"] == "split"]
        self.assertEqual(len(splits), 1)
        self.assertEqual(len(splits[0]["after"]), 2)

    def test_point_labels_have_correct_length(self) -> None:
        cfg = DPDCConfig(
            grid_size=8,
            radius=25,
            min_pts=4,
            window_size=2,
            epsilon=20,
            confidence_z=0,
            seed=5,
        )
        model = DPDCSW(cfg)
        points = [(20.0 + index * 0.1, 20.0) for index in range(20)]
        result = model.step(0, points)
        labels = model.labels_for_points(points, result.clusters)
        self.assertEqual(labels.shape, (20,))
        self.assertTrue(np.all(labels >= -1))

    def test_border_assignment_does_not_expand_through_border_cells(self) -> None:
        cfg = DPDCConfig(
            grid_size=4,
            radius=25.1,
            min_pts=1,
            epsilon=float("inf"),
            confidence_z=0,
        )
        model = DPDCSW(cfg)
        density = np.arange(model.grid.size, dtype=float)
        labels = model._labels(density, [{0}])
        self.assertEqual(labels[0], 0)
        self.assertEqual(labels[1], 0)
        self.assertEqual(labels[2], -1)

    def test_running_private_window_adds_and_expires_synopses(self) -> None:
        cfg = DPDCConfig(
            grid_size=4,
            radius=10,
            min_pts=1,
            window_size=2,
            epsilon=float("inf"),
            confidence_z=0,
        )
        model = DPDCSW(cfg)
        model.step(0, [(20.0, 20.0)] * 3)
        model.step(1, [(20.0, 20.0)] * 5)
        result = model.step(2, [(20.0, 20.0)] * 7)
        self.assertEqual(len(model.batches), 2)
        self.assertAlmostEqual(float(result.private_histogram.sum()), 12.0)

    def test_independent_variant_uses_w_window_calibration(self) -> None:
        cfg = DPDCConfig(window_size=4, epsilon=1.0, grid_size=8, radius=20, min_pts=5)
        model = IndependentWindowDPDC(cfg)
        result = model.step(3, [(25.0, 25.0)] * 20)
        self.assertAlmostEqual(model.epsilon_per_window, 1.0 / 4.0)
        self.assertAlmostEqual(result.epsilon_spent, 1.0 / 4.0)
        self.assertAlmostEqual(result.rolling_epsilon, 1.0)

    def test_reuse_and_independent_variants_share_nonprivate_backend(self) -> None:
        cfg = DPDCConfig(
            window_size=2,
            epsilon=float("inf"),
            grid_size=8,
            radius=25,
            min_pts=4,
            confidence_z=0,
            hysteresis_ratio=0,
        )
        first = [(20.0, 20.0)] * 10
        second = [(21.0, 20.0)] * 10
        reusable = DPDCSW(cfg)
        reusable.step(0, first)
        reuse_result = reusable.step(1, second)
        independent = IndependentWindowDPDC(cfg)
        independent_result = independent.step(1, first + second)
        np.testing.assert_array_equal(
            reuse_result.clusters.cell_labels,
            independent_result.clusters.cell_labels,
        )

    def test_release_schema_contains_clusters_events_and_certificates(self) -> None:
        from dpdc_sw.serialization import result_to_dict

        cfg = DPDCConfig(grid_size=8, radius=25, min_pts=4, epsilon=20, confidence_z=0)
        model = DPDCSW(cfg)
        payload = result_to_dict(model, model.step(0, [(20.0, 20.0)] * 20))
        self.assertEqual(set(payload), {"time", "clusters", "events", "certificates"})
        self.assertNotIn("forest_edges", payload)
        self.assertNotIn("core_expiry", payload)

    def test_topology_envelope_contains_released_core_state(self) -> None:
        cfg = DPDCConfig(
            grid_size=8,
            radius=25,
            min_pts=4,
            window_size=2,
            epsilon=20,
            confidence_z=0,
            hysteresis_ratio=0,
            certificate_beta=0.05,
            enable_topology_certificates=True,
            seed=5,
        )
        model = DPDCSW(cfg)
        result = model.step(0, [(20.0, 20.0)] * 20)
        certificate = result.clusters.topology
        self.assertTrue(certificate.certain_cores <= certificate.possible_cores)
        self.assertTrue(
            set().union(*certificate.exact_components) <= certificate.certain_cores
            if certificate.exact_components
            else True
        )

    def test_nonprivate_topology_certificate_is_exact(self) -> None:
        cfg = DPDCConfig(
            grid_size=8,
            radius=25,
            min_pts=4,
            window_size=2,
            epsilon=float("inf"),
            confidence_z=0,
            enable_topology_certificates=True,
        )
        model = DPDCSW(cfg)
        result = model.step(0, [(20.0, 20.0)] * 20)
        certificate = result.clusters.topology
        self.assertEqual(certificate.certain_cores, certificate.possible_cores)
        self.assertEqual(
            {frozenset(part) for part in certificate.lower_components},
            {frozenset(part) for part in certificate.exact_components},
        )

    def test_dpdbscan_baseline_is_deterministic(self) -> None:
        rng = np.random.default_rng(11)
        points = np.vstack([rng.normal((25, 25), 2, (80, 2)), rng.normal((75, 75), 2, (80, 2))])
        cfg = DPDBSCANConfig(
            radius=8,
            min_pts=12,
            epsilon_effective=1,
            bounds=(0, 100, 0, 100),
            seed=4,
        )
        first = StaticDPDBSCAN(cfg)
        second = StaticDPDBSCAN(cfg)
        labels_a = first.fit_predict(points)
        labels_b = second.fit_predict(points)
        np.testing.assert_array_equal(labels_a, labels_b)
        self.assertEqual(labels_a.shape, (160,))
        self.assertGreater(first.last_diagnostics["num_grids"], 0)

    def test_mosaic_baseline_is_deterministic(self) -> None:
        rng = np.random.default_rng(21)
        points = np.vstack([rng.normal((25, 25), 2, (80, 2)), rng.normal((75, 75), 2, (80, 2))])
        cfg = MosaicConfig(
            radius=8,
            min_pts=12,
            epsilon_effective=1,
            bounds=(0, 100, 0, 100),
            grid_size=24,
            seed=9,
        )
        first = StaticMosaic(cfg)
        second = StaticMosaic(cfg)
        labels_a = first.fit_predict(points)
        labels_b = second.fit_predict(points)
        np.testing.assert_array_equal(labels_a, labels_b)
        self.assertEqual(labels_a.shape, (160,))
        self.assertEqual(
            first.last_diagnostics["implementation"],
            "description-based independent reproduction; not author source code",
        )

    def test_weak_overlap_does_not_suppress_shrink_or_id_propagation(self) -> None:
        # U0 (40 cells) genuinely shrinks to V0 (30 cells, 25% loss) while
        # sharing 1 weak noise cell (2.5% < 5%) with another cluster V1.
        previous = [set(range(40))]
        current = [set(range(30)), set(range(39, 79))]
        events, id_map = release_evolution_events(
            previous,
            current,
            timestamp=5,
            previous_ids=[42],
            return_id_mapping=True,
        )
        self.assertTrue(any(event["type"] == "shrink" for event in events))
        self.assertFalse(any(event["type"] == "split" for event in events))
        self.assertEqual(id_map.get(0), 42)

    def test_stray_one_cell_branch_does_not_block_shrink_or_id(self) -> None:
        previous = [set(range(40))]
        current = [set(range(30)), {39}]
        events, id_map = release_evolution_events(
            previous,
            current,
            timestamp=6,
            previous_ids=[7],
            return_id_mapping=True,
        )
        self.assertTrue(any(event["type"] == "shrink" for event in events))
        self.assertFalse(any(event["type"] == "split" for event in events))
        self.assertEqual(id_map.get(0), 7)

    def test_leaf_peeling_avoids_replacement_probes(self) -> None:
        # Chain 0--1--2--3; deleting leaves 0 and 1 peels cleanly with 0 probes.
        neighbors = ((1,), (0, 2), (1, 3), (2,))
        forest = ExpirationAwareDynamicForest(neighbors)
        forest.update({0, 1, 2, 3})
        update = forest.update({2, 3})
        self.assertEqual(update.replacement_probes, 0)
        self.assertEqual(update.replacement_links, 0)
        self.assertEqual(forest.components(), [{2, 3}])
        forest.assert_matches_rebuild()

    def test_vectorized_cells_match_scalar_boundaries(self) -> None:
        grid = PublicGrid(DPDCConfig(grid_size=8))
        rng = np.random.default_rng(98)
        points = np.vstack(
            (
                rng.uniform(-10, 110, (1000, 2)),
                [[0, 0], [100, 100], [100, 0], [0, 100], [np.nan, 1], [1, np.inf], [-np.inf, 1]],
            )
        )
        expected = [grid.point_to_cell(tuple(p)) for p in points]
        expected = [-1 if cell is None else cell for cell in expected]
        np.testing.assert_array_equal(grid.cells_for_points(points), expected)
        np.testing.assert_array_equal(grid.cells_for_points([]), [])

    def test_edge_diagnostic_matches_public_graph(self) -> None:
        model = DPDCSW(DPDCConfig(grid_size=8, min_pts=2, radius=20, seed=91))
        rng = np.random.default_rng(40)
        for t in range(20):
            result = model.step(t, rng.uniform(0, 100, (60, 2)))
            active = result.clusters.active_cores
            expected = sum(v in active and u < v for u in active for v in model.grid.graph_neighbors[u])
            self.assertEqual(result.diagnostics["core_graph_edges"], expected)


if __name__ == "__main__":
    unittest.main()
