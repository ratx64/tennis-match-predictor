"""P0 audit fixes: odds keep-cols and sport_key surface mapping."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import surface_from_sport_key  # noqa: E402


def _load_src(modname: str, filename: str):
    path = ROOT / "src" / filename
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


_FEATURES = _load_src("moneyball_02_features", "02_features.py")
_BACKTEST = _load_src("moneyball_06_backtest", "06_backtest.py")


class KeepColsTests(unittest.TestCase):
    def test_master_keep_cols_include_pull_odds_names(self) -> None:
        for col in ("best_odds_w", "best_odds_l", "fair_prob_w", "fair_prob_l"):
            self.assertIn(col, _FEATURES._MASTER_KEEP_COLS)

    def test_ensure_odds_rematches_when_p1_odds_all_nan(self) -> None:
        tmp = Path("/tmp/audit-master-odds.csv")
        pd.DataFrame(
            {
                "best_odds_w": [1.8, 2.1],
                "best_odds_l": [2.1, 1.8],
                "fair_prob_w": [0.55, 0.45],
                "fair_prob_l": [0.45, 0.55],
            }
        ).to_csv(tmp, index=False)
        df = pd.DataFrame(
            {
                "match_id": [0, 0],
                "target": [1, 0],
                "p1_odds": [float("nan"), float("nan")],
                "p2_odds": [float("nan"), float("nan")],
                "p1_bookie_implied": [float("nan"), float("nan")],
                "p2_bookie_implied": [float("nan"), float("nan")],
            }
        )
        out = _BACKTEST._ensure_odds(df, tmp)
        self.assertAlmostEqual(float(out.loc[0, "p1_odds"]), 1.8)
        self.assertAlmostEqual(float(out.loc[1, "p1_odds"]), 2.1)


class SurfaceKeyTests(unittest.TestCase):
    def test_slam_and_masters_surfaces(self) -> None:
        self.assertEqual(surface_from_sport_key("tennis_atp_french_open"), "Clay")
        self.assertEqual(surface_from_sport_key("tennis_atp_italian_open"), "Clay")
        self.assertEqual(surface_from_sport_key("tennis_atp_wimbledon"), "Grass")
        self.assertEqual(surface_from_sport_key("tennis_atp_halle_open"), "Grass")
        self.assertEqual(surface_from_sport_key("tennis_atp_us_open"), "Hard")
        self.assertEqual(surface_from_sport_key("tennis_atp_finals"), "Hard")
        self.assertEqual(surface_from_sport_key(""), "Hard")


if __name__ == "__main__":
    unittest.main()
