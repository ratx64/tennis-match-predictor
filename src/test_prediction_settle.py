"""Tests for historical prediction settle and stale Odds API score-pull gating."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prediction_tracking import (  # noqa: E402
    apply_winners_to_history,
    pending_prediction_sport_keys,
)
from src.settle_historical import resolve_predictions_from_master  # noqa: E402


def _pred(
    pid: str,
    p1: str,
    p2: str,
    predicted_winner: str,
    commence: str,
    sport_key: str = "tennis_atp_finals",
    result: str = "pending",
    event_id: str = "evt",
) -> dict[str, object]:
    return {
        "prediction_id": pid,
        "generated_at": commence,
        "prediction_date": commence[:10],
        "event_id": event_id,
        "sport_key": sport_key,
        "commence_time": commence,
        "surface": "Hard",
        "p1": p1,
        "p2": p2,
        "p1_prob": 0.6,
        "p2_prob": 0.4,
        "predicted_side": "p1",
        "predicted_winner": predicted_winner,
        "predicted_prob": 0.6,
        "p1_best_odds": 1.8,
        "p2_best_odds": 2.1,
        "result": result,
        "winner": "",
        "predicted_correct": "",
        "resolved_at": "",
    }


def _master_row(day: str, winner: str, loser: str) -> dict[str, object]:
    ts = pd.Timestamp(day)
    return {
        "match_date": ts,
        "winner_name": winner,
        "loser_name": loser,
        "tourney_name": "ATP Finals",
        "w": winner.lower(),
        "l": loser.lower(),
        "day": ts.normalize(),
    }


class PendingSportKeyAgeTests(unittest.TestCase):
    def test_max_age_days_drops_stale_and_keeps_recent(self) -> None:
        now = datetime(2026, 12, 21, 18, 0, tzinfo=timezone.utc)
        history = pd.DataFrame(
            [
                _pred(
                    "old",
                    "A",
                    "B",
                    "A",
                    "2026-05-10T09:00:00+00:00",
                    sport_key="tennis_wta_french_open",
                    event_id="old-evt",
                ),
                _pred(
                    "recent",
                    "C",
                    "D",
                    "C",
                    "2026-12-20T12:00:00+00:00",
                    sport_key="tennis_atp_united_cup",
                    event_id="new-evt",
                ),
                _pred(
                    "nodate",
                    "E",
                    "F",
                    "E",
                    "",
                    sport_key="tennis_atp_finals",
                    event_id="no-time",
                ),
            ]
        )
        history.loc[history["prediction_id"] == "nodate", "commence_time"] = ""

        # pending_prediction_sport_keys loads from disk; test the filter on a frame
        # by exercising the same cutoff used in production via a tiny monkeypatch.
        from src import prediction_tracking as pt

        original = pt.load_prediction_history
        pt.load_prediction_history = lambda path=None: history  # type: ignore[assignment]
        try:
            all_keys = pending_prediction_sport_keys(now=now)
            recent = pending_prediction_sport_keys(max_age_days=3, now=now)
        finally:
            pt.load_prediction_history = original  # type: ignore[assignment]

        self.assertIn("tennis_wta_french_open", all_keys)
        self.assertIn("tennis_atp_united_cup", all_keys)
        self.assertEqual(recent, {"tennis_atp_united_cup"})


class ResolvePredictionsTests(unittest.TestCase):
    def test_unique_match_uses_prediction_name_and_skips_wta(self) -> None:
        history = pd.DataFrame(
            [
                _pred(
                    "atp-1",
                    "Carlos Alcaraz",
                    "Alexander Zverev",
                    "Alexander Zverev",
                    "2026-11-22T17:00:00+00:00",
                ),
                _pred(
                    "wta-1",
                    "Iga Swiatek",
                    "Aryna Sabalenka",
                    "Iga Swiatek",
                    "2026-11-22T17:00:00+00:00",
                    sport_key="tennis_wta_finals",
                ),
            ]
        )
        master = pd.DataFrame(
            [
                _master_row("2026-11-22", "Carlos Alcaraz", "Alexander Zverev"),
                _master_row("2026-11-22", "Iga Swiatek", "Aryna Sabalenka"),
            ]
        )
        resolved = resolve_predictions_from_master(history, master, day_window=8)
        self.assertEqual(list(resolved["prediction_id"]), ["atp-1"])
        self.assertEqual(resolved.iloc[0]["winner"], "Carlos Alcaraz")

        updated, n = apply_winners_to_history(
            history, {"atp-1": "Carlos Alcaraz"}, resolved_at="2026-12-21T00:00:00+00:00"
        )
        self.assertEqual(n, 1)
        row = updated[updated["prediction_id"] == "atp-1"].iloc[0]
        self.assertEqual(row["result"], "incorrect")
        self.assertEqual(row["winner"], "Carlos Alcaraz")
        wta = updated[updated["prediction_id"] == "wta-1"].iloc[0]
        self.assertEqual(wta["result"], "pending")

    def test_last_initial_master_name_maps_back_to_p1(self) -> None:
        history = pd.DataFrame(
            [
                _pred(
                    "abbrev",
                    "Carlos Alcaraz",
                    "Jannik Sinner",
                    "Carlos Alcaraz",
                    "2026-06-08T12:00:00+00:00",
                    sport_key="tennis_atp_french_open",
                )
            ]
        )
        master = pd.DataFrame([_master_row("2026-06-08", "Alcaraz C.", "Sinner J.")])
        resolved = resolve_predictions_from_master(history, master, day_window=8)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved.iloc[0]["winner"], "Carlos Alcaraz")
        updated, n = apply_winners_to_history(history, {resolved.iloc[0]["prediction_id"]: resolved.iloc[0]["winner"]})
        self.assertEqual(n, 1)
        self.assertEqual(updated.iloc[0]["result"], "correct")

    def test_no_match_left_pending_and_closest_day_wins(self) -> None:
        history = pd.DataFrame(
            [
                _pred(
                    "miss",
                    "Ben Shelton",
                    "Arthur Fils",
                    "Ben Shelton",
                    "2026-11-15T19:30:00+00:00",
                ),
                _pred(
                    "dup",
                    "Daniil Medvedev",
                    "Flavio Cobolli",
                    "Daniil Medvedev",
                    "2026-11-16T19:30:00+00:00",
                ),
            ]
        )
        master = pd.DataFrame(
            [
                _master_row("2026-11-01", "Novak Djokovic", "Taylor Fritz"),
                _master_row("2026-11-14", "Daniil Medvedev", "Flavio Cobolli"),
                _master_row("2026-11-16", "Flavio Cobolli", "Daniil Medvedev"),
            ]
        )
        resolved = resolve_predictions_from_master(history, master, day_window=8)
        ids = set(resolved["prediction_id"])
        self.assertNotIn("miss", ids)
        self.assertIn("dup", ids)
        self.assertEqual(resolved[resolved["prediction_id"] == "dup"].iloc[0]["winner"], "Flavio Cobolli")


if __name__ == "__main__":
    unittest.main()
