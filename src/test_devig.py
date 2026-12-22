"""Power / Shin two-way de-vig invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.devig import (  # noqa: E402
    additive_devig,
    fair_two_way,
    power_devig,
    proportional_devig,
    shin_devig,
)


class DevigTests(unittest.TestCase):
    def test_power_and_shin_sum_to_one(self) -> None:
        for o1, o2 in [(1.50, 2.60), (1.20, 4.50), (1.01, 21.0), (2.00, 2.00), (1.40, 3.10)]:
            for fn in (power_devig, shin_devig, additive_devig, proportional_devig):
                a, b = fn(o1, o2)
                self.assertTrue(np.isfinite(a) and np.isfinite(b), msg=f"{fn.__name__} {o1} {o2}")
                self.assertAlmostEqual(a + b, 1.0, places=9)
                self.assertGreater(a, 0.0)
                self.assertGreater(b, 0.0)
                self.assertLess(a, 1.0)
                self.assertLess(b, 1.0)

    def test_shin_equals_additive_on_typical_odds(self) -> None:
        a1, b1 = shin_devig(1.80, 2.10)
        a2, b2 = additive_devig(1.80, 2.10)
        self.assertAlmostEqual(a1, a2, places=12)
        self.assertAlmostEqual(b1, b2, places=12)

    def test_power_handles_longshot(self) -> None:
        a_pow, b_pow = power_devig(1.05, 50.0)
        self.assertTrue(np.isfinite(a_pow) and 0.0 < a_pow < 1.0)
        self.assertAlmostEqual(a_pow + b_pow, 1.0, places=9)

    def test_power_favorite_gets_more_mass_than_proportional(self) -> None:
        # Favorite-longshot: proportional under-rates favorites.
        o_fav, o_dog = 1.20, 4.80
        p_prop, _ = proportional_devig(o_fav, o_dog)
        p_pow, _ = power_devig(o_fav, o_dog)
        self.assertGreater(p_pow, p_prop)

    def test_fair_two_way_dispatch(self) -> None:
        a, b = fair_two_way(1.9, 2.0, method="power")
        self.assertAlmostEqual(a + b, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
