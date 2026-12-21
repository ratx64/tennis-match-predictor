"""P0 integrity: identity join, ATP routing, one-row backtest, state Elo, RET void."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.odds_api_client import select_sport_keys_for_odds_pull  # noqa: E402
from src.utils import (  # noqa: E402
    identity_match_key,
    identity_match_keys,
    is_atp_singles_sport_key,
    is_atp_tour_level,
    is_futures_level,
    player_join_key,
    player_join_keys,
    week_monday,
)


def _load_src(modname: str, filename: str):
    path = ROOT / "src" / filename
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


class IdentityTests(unittest.TestCase):
    def test_player_join_key_unifies_formats(self) -> None:
        self.assertEqual(player_join_key("Carlos Alcaraz"), "alcaraz c")
        self.assertEqual(player_join_key("Alcaraz C."), "alcaraz c")
        self.assertEqual(player_join_key("Juan Martin Del Potro"), "del potro j")
        self.assertEqual(player_join_key("Del Potro J.M."), "del potro j")
        self.assertEqual(player_join_key("Felix Auger-Aliassime"), "auger_aliassime f")
        self.assertEqual(player_join_key("Auger-Aliassime F."), "auger_aliassime f")
        self.assertIn("davidovich fokina a", player_join_keys("Alejandro Davidovich Fokina"))
        self.assertIn("davidovich fokina a", player_join_keys("Davidovich Fokina A."))
        self.assertIn("bautista agut r", player_join_keys("Roberto Bautista Agut"))

    def test_identity_match_key_ignores_weekday(self) -> None:
        sack = identity_match_key("2024-05-27", "Carlos Alcaraz", "Jannik Sinner")
        kaggle = identity_match_key("2024-05-31", "Alcaraz C.", "Sinner J.")
        self.assertEqual(sack, kaggle)
        self.assertTrue(sack.startswith("2024-05-27|"))
        slam_week2 = identity_match_keys("2025-07-07", "Alcaraz C.", "Sinner J.")
        slam_week1 = identity_match_key("2025-06-30", "Carlos Alcaraz", "Jannik Sinner")
        self.assertIn(slam_week1, slam_week2)

    def test_week_monday(self) -> None:
        self.assertEqual(week_monday("2024-05-31"), "2024-05-27")


class SportKeyTests(unittest.TestCase):
    def test_atp_only(self) -> None:
        self.assertTrue(is_atp_singles_sport_key("tennis_atp_french_open"))
        self.assertTrue(is_atp_singles_sport_key("tennis_atp_united_cup"))
        self.assertFalse(is_atp_singles_sport_key("tennis_wta_french_open"))
        self.assertFalse(is_atp_singles_sport_key("tennis_atp_us_open_doubles"))
        self.assertFalse(is_atp_singles_sport_key("tennis_atp_wimbledon_winner"))

    def test_select_drops_wta(self) -> None:
        selected = select_sport_keys_for_odds_pull(
            ["tennis_wta_us_open", "tennis_atp_us_open", "tennis_atp_cincinnati_doubles"],
            configured=(),
            max_pulls=4,
        )
        self.assertEqual(selected, ["tennis_atp_us_open"])

    def test_tour_levels(self) -> None:
        self.assertTrue(is_atp_tour_level("G"))
        self.assertTrue(is_atp_tour_level("Masters 1000"))
        self.assertFalse(is_atp_tour_level("C"))
        self.assertTrue(is_futures_level("S"))
        self.assertFalse(is_futures_level("A"))


class BacktestDedupTests(unittest.TestCase):
    def test_build_decisions_one_row_per_match(self) -> None:
        backtest = _load_src("moneyball_06_backtest_p0", "06_backtest.py")
        df = pd.DataFrame(
            {
                "match_id": [1, 1],
                "p1_prob": [0.70, 0.28],
                "p1_odds": [1.80, 2.20],
                "p2_odds": [2.20, 1.80],
                "p1_bookie_implied": [0.55, 0.45],
                "p2_bookie_implied": [0.45, 0.55],
                "target": [1, 0],
            }
        )
        out = backtest.build_decisions(df)
        self.assertEqual(len(out), 1)
        self.assertEqual(int(out.iloc[0]["match_id"]), 1)


class RetirementVoidTests(unittest.TestCase):
    def test_set1_retirement_is_void(self) -> None:
        settle = _load_src("moneyball_07_auto_settle_p0", "07_auto_settle.py")
        event = {
            "completed": True,
            "scores": [
                {"name": "Player A", "score": "1"},
                {"name": "Player B", "score": "0"},
            ],
        }
        self.assertIsNone(settle._winner_from_event(event))

    def test_completed_straight_sets(self) -> None:
        settle = _load_src("moneyball_07_auto_settle_p0", "07_auto_settle.py")
        event = {
            "completed": True,
            "scores": [
                {"name": "Player A", "score": "2"},
                {"name": "Player B", "score": "0"},
            ],
        }
        self.assertEqual(settle._winner_from_event(event), "Player A")


if __name__ == "__main__":
    unittest.main()
