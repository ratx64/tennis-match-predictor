"""Offset L2 logit anti-symmetry and Gate 1 helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.devig import logit  # noqa: E402
from src.market_residual import (  # noqa: E402
    OffsetLogisticL2,
    diebold_mariano,
    gate_verdict,
    predict_pure_market,
)


class OffsetLogitTests(unittest.TestCase):
    def test_antisymmetry(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 5))
        offset = rng.normal(scale=0.4, size=400)
        # Outcomes from a true anti-symmetric residual.
        true = np.array([0.02, -0.01, 0.0, 0.03, -0.02])
        p = 1.0 / (1.0 + np.exp(-(offset + x @ true)))
        y = (rng.random(400) < p).astype(float)
        model = OffsetLogisticL2(lam=1.0).fit(x, y, offset)
        p1 = model.predict_proba(x, offset)
        p2 = model.predict_proba(-x, -offset)
        np.testing.assert_allclose(p1 + p2, 1.0, atol=1e-10)

    def test_pure_market_is_sigmoid_offset(self) -> None:
        offset = logit(np.array([0.2, 0.5, 0.8]))
        p = predict_pure_market(offset)
        np.testing.assert_allclose(p, [0.2, 0.5, 0.8], atol=1e-6)


class GateVerdictTests(unittest.TestCase):
    def test_reject_when_worse_than_market(self) -> None:
        dm = {"delta_log_loss": 0.01, "p_one_sided": 0.9, "n": 5000}
        enc = {"beta_res": -0.2, "beta_res_p_one_sided_pos": 0.8}
        cal = {"slope": 1.0}
        self.assertEqual(gate_verdict(dm, enc, cal), "REJECT")

    def test_accept_when_dm_and_encompassing_pass(self) -> None:
        dm = {"delta_log_loss": -0.002, "p_one_sided": 0.01, "n": 5000}
        enc = {"beta_res": 0.4, "beta_res_p_one_sided_pos": 0.01}
        cal = {"slope": 1.01}
        self.assertEqual(gate_verdict(dm, enc, cal), "ACCEPT")


class DMTests(unittest.TestCase):
    def test_identical_forecasts_have_zero_delta(self) -> None:
        y = np.array([0, 1, 1, 0, 1, 0])
        p = np.array([0.4, 0.6, 0.7, 0.3, 0.55, 0.45])
        clusters = np.array(["a", "a", "b", "b", "c", "c"])
        out = diebold_mariano(y, p, p, clusters)
        self.assertAlmostEqual(out["delta_log_loss"], 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
