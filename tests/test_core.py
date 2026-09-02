from __future__ import annotations

import unittest

import numpy as np

from dpdc_sw import (
    DPDCConfig,
    DPDCSW,
    ExpirationAwareDynamicForest,
    result_to_dict,
)


class CoreAlgorithmTests(unittest.TestCase):
    def test_dynamic_forest_matches_full_reconstruction(self) -> None:
        neighbors = (
            (1,),
            (0, 2, 3),
            (1, 3),
            (1, 2, 4),
            (3,),
        )
        forest = ExpirationAwareDynamicForest(neighbors)
        rng = np.random.default_rng(17)
        active: set[int] = set()

        for timestamp in range(100):
            cell = int(rng.integers(0, len(neighbors)))
            if cell in active:
                active.remove(cell)
            else:
                active.add(cell)
            expiration = {item: timestamp + item + 1 for item in active}
            forest.update(active, expiration)
            forest.assert_matches_rebuild()

    def test_private_batches_are_reused_then_expired(self) -> None:
        config = DPDCConfig(
            x_min=0.0,
            x_max=4.0,
            y_min=0.0,
            y_max=4.0,
            grid_size=4,
            radius=1.1,
            min_pts=2.0,
            window_size=2,
            epsilon=1.5,
            seed=5,
        )
        model = DPDCSW(config)
        first = model.step(0, [(0.5, 0.5), (0.6, 0.5)])
        first_synopsis = model.batches[0].histogram.copy()
        model.step(1, [(2.5, 2.5)])

        self.assertEqual(len(model.batches), 2)
        np.testing.assert_array_equal(model.batches[0].histogram, first_synopsis)

        third = model.step(2, [(3.5, 3.5)])
        self.assertEqual(len(model.batches), 2)
        self.assertEqual(model.batches[0].timestamp, 1)
        self.assertAlmostEqual(first.rolling_epsilon, config.epsilon)
        self.assertAlmostEqual(third.rolling_epsilon, config.epsilon)

    def test_seed_makes_private_releases_reproducible(self) -> None:
        config = DPDCConfig(
            x_min=0.0,
            x_max=5.0,
            y_min=0.0,
            y_max=5.0,
            grid_size=5,
            radius=1.2,
            min_pts=3.0,
            window_size=3,
            epsilon=2.0,
            seed=42,
        )
        points = [(1.0, 1.0), (1.2, 1.1), (4.0, 4.0)]
        left = DPDCSW(config).step(0, points)
        right = DPDCSW(config).step(0, points)
        np.testing.assert_array_equal(left.private_histogram, right.private_histogram)

    def test_public_release_excludes_internal_measurements(self) -> None:
        config = DPDCConfig(
            x_min=0.0,
            x_max=4.0,
            y_min=0.0,
            y_max=4.0,
            grid_size=4,
            radius=1.1,
            min_pts=2.0,
            window_size=2,
            epsilon=1.0,
            seed=9,
        )
        model = DPDCSW(config)
        public = result_to_dict(model, model.step(0, [(1.0, 1.0)]))

        self.assertEqual(set(public), {"time", "clusters", "events", "certificates"})
        self.assertNotIn("private_histogram", public)
        self.assertNotIn("diagnostics", public)


if __name__ == "__main__":
    unittest.main()
