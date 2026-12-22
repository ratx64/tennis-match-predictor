#!/usr/bin/env python3
"""Gate 1: nested walk-forward of the L2 market-residual logit vs Power-devigged odds.

Does not retune live filters, spend Odds API credits, or swap the production
XGBoost artifact. Writes research/gate1_* artifacts and prints ACCEPT/REJECT.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from src.market_residual import (  # noqa: E402
    RESIDUAL_FEATURES,
    attach_market_probs,
    calibration_slope,
    diebold_mariano,
    encompassing_test,
    gate_verdict,
    nested_walk_forward,
    score_holdout,
)

DEV_START = pd.Timestamp("2021-01-01")
HOLDOUT_START = pd.Timestamp("2025-01-01")
WARMUP_START = pd.Timestamp("2015-01-01")


def _print(msg: str) -> None:
    print(f"[gate1] {msg}", flush=True)


def _metrics_block(
    name: str, scored: pd.DataFrame, git_sha: str | None = None
) -> dict[str, object]:
    y = scored["target"].astype(int).to_numpy()
    p_hat = scored["p_model"].to_numpy()
    p_mkt = scored["p_market"].to_numpy()
    clusters = scored["match_week"].astype(str).to_numpy()
    dm = diebold_mariano(y, p_hat, p_mkt, clusters)
    enc = encompassing_test(y, p_hat, p_mkt)
    cal = calibration_slope(y, p_hat)
    cal_mkt = calibration_slope(y, p_mkt)
    verdict = gate_verdict(dm, enc, cal)
    return {
        "sample": name,
        "n": int(len(scored)),
        "date_min": str(pd.to_datetime(scored["match_date"]).min().date()),
        "date_max": str(pd.to_datetime(scored["match_date"]).max().date()),
        "diebold_mariano": dm,
        "encompassing": enc,
        "calibration_model": cal,
        "calibration_market": cal_mkt,
        "verdict": verdict,
        "git_sha": git_sha,
        "model_log_loss": dm["model_log_loss"],
        "market_log_loss": dm["market_log_loss"],
        "model_brier": dm["model_brier"],
        "market_brier": dm["market_brier"],
    }


def _git_sha() -> str:
    try:
        import subprocess

        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode()
            .strip()
        )
    except Exception:  # noqa: BLE001
        return "unknown"


def _median_lambda(windows: list[dict[str, object]]) -> float | None:
    vals = [w.get("lambda") for w in windows]
    numeric = [float(v) for v in vals if v is not None]
    n_market = sum(1 for v in vals if v is None)
    if n_market >= (len(vals) + 1) // 2:
        return None
    if not numeric:
        return None
    return float(np.median(numeric))


def _write_report(path: Path, payload: dict[str, object]) -> None:
    wf = payload["walk_forward_2021_2024"]
    ho = payload["holdout_2025_2026"]
    comb = payload["combined_oos"]
    lines = [
        "# Gate 1 — Market-residual logit vs Power no-vig market",
        "",
        f"**Run date:** {payload['run_date']}",
        f"**Git:** `{payload['git_sha']}`",
        f"**De-vig:** `{payload['devig_method']}` on repository closing odds (`p1_odds`/`p2_odds`).",
        f"**Features:** {', '.join(payload['features'])} (offset = logit p_market, no intercept).",
        f"**Frozen λ from nested 2021–2024 windows:** `{payload['frozen_lambda']}`",
        "",
        "> Live filters are unchanged. Production XGBoost was not swapped.",
        "",
        "## Verdicts",
        "",
        "| Sample | N | Model LogLoss | Market LogLoss | Δ | DM p (one-sided) | β_res | β_res p | Slope | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for block in (wf, ho, comb):
        dm = block["diebold_mariano"]
        enc = block["encompassing"]
        cal = block["calibration_model"]
        lines.append(
            "| {sample} | {n} | {mll:.5f} | {kll:.5f} | {d:.5f} | {p:.4f} | {b:.4f} | {bp:.4f} | {s:.3f} | **{v}** |".format(
                sample=block["sample"],
                n=block["n"],
                mll=dm["model_log_loss"],
                kll=dm["market_log_loss"],
                d=dm["delta_log_loss"],
                p=dm["p_one_sided"],
                b=enc["beta_res"],
                bp=enc["beta_res_p_one_sided_pos"],
                s=cal["slope"],
                v=block["verdict"],
            )
        )
    lines += [
        "",
        "## Decision",
        "",
        f"**Primary Gate 1 (combined OOS, N={comb['n']}): `{comb['verdict']}`**",
        "",
        "ACCEPT requires ΔLogLoss < 0 with cluster-robust one-sided DM p < 0.025, "
        "encompassing β_res > 0 at p < 0.025, and calibration slope in [0.92, 1.08], on "
        "N ≥ 3,000 ATP matches.",
        "",
        "Odds are still the repository's single-book closing overlay (Kaggle/tennis-data), "
        "not Pinnacle snapshots at 06:30. A REJECT/INCONCLUSIVE here already falsifies an "
        "edge against this closing line; beating Pinnacle would be strictly harder.",
        "",
        "## Nested window λ choices",
        "",
        f"Windows: {payload['n_windows']}. Market-only (θ=0) chosen in "
        f"{payload['n_windows_market_lambda']} of them.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 1 nested walk-forward vs Power market")
    parser.add_argument("--model-table", default=str(settings.model_matches_path))
    parser.add_argument("--method", default="power", choices=["power", "shin", "proportional"])
    parser.add_argument("--step-days", type=int, default=28)
    args = parser.parse_args()

    git_sha = _git_sha()
    df = pd.read_csv(args.model_table, low_memory=False)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.dropna(subset=["match_date", "target", "p1_odds", "p2_odds"]).copy()
    df = df[df["match_date"] >= WARMUP_START].copy()
    _print(f"Loaded {len(df)} rows from {WARMUP_START.date()} in {args.model_table}")

    df = attach_market_probs(df, method=args.method)
    _print(f"Rows with {args.method} fair probs: {len(df)}")

    wf_scored, windows = nested_walk_forward(
        df,
        dev_start=DEV_START,
        holdout_start=HOLDOUT_START,
        step_days=args.step_days,
    )
    _print(f"Walk-forward OOS rows 2021-2024: {len(wf_scored)} in {len(windows)} windows")
    frozen_lam = _median_lambda(windows)
    _print(f"Frozen λ (median of nested windows): {frozen_lam}")

    ho_scored = score_holdout(df, holdout_start=HOLDOUT_START, lam=frozen_lam)
    _print(f"Holdout 2025-2026 rows: {len(ho_scored)}")

    combined = pd.concat([wf_scored, ho_scored], ignore_index=True)

    wf_block = _metrics_block("walk_forward_2021_2024", wf_scored, git_sha)
    ho_block = _metrics_block("holdout_2025_2026", ho_scored, git_sha)
    comb_block = _metrics_block("combined_oos_2021_2026", combined, git_sha)

    lam_counts = Counter(
        "market" if w.get("lambda") is None else f"{w.get('lambda'):g}" for w in windows
    )
    payload = {
        "run_date": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"),
        "git_sha": git_sha,
        "devig_method": args.method,
        "features": RESIDUAL_FEATURES,
        "frozen_lambda": frozen_lam,
        "n_windows": len(windows),
        "n_windows_market_lambda": int(lam_counts.get("market", 0)),
        "lambda_histogram": dict(lam_counts),
        "walk_forward_2021_2024": wf_block,
        "holdout_2025_2026": ho_block,
        "combined_oos": comb_block,
        "production_model_swapped": False,
        "live_filters_changed": False,
        "windows": [
            {k: v for k, v in w.items() if k != "inner_scores"} for w in windows
        ],
    }

    research = ROOT / "research"
    research.mkdir(parents=True, exist_ok=True)
    json_path = research / "gate1_metrics_2026-12-22.json"
    md_path = research / "gate1-walkforward-2026-12-22.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_report(md_path, payload)

    _print(f"Wrote {json_path}")
    _print(f"Wrote {md_path}")
    _print(
        "WF {v}  N={n}  ΔLL={d:.5f}  p={p:.4f}".format(
            v=wf_block["verdict"],
            n=wf_block["n"],
            d=wf_block["diebold_mariano"]["delta_log_loss"],
            p=wf_block["diebold_mariano"]["p_one_sided"],
        )
    )
    _print(
        "Holdout {v}  N={n}  ΔLL={d:.5f}  p={p:.4f}".format(
            v=ho_block["verdict"],
            n=ho_block["n"],
            d=ho_block["diebold_mariano"]["delta_log_loss"],
            p=ho_block["diebold_mariano"]["p_one_sided"],
        )
    )
    _print(
        "PRIMARY combined {v}  N={n}  ΔLL={d:.5f}  p={p:.4f}  β_res={b:.4f}".format(
            v=comb_block["verdict"],
            n=comb_block["n"],
            d=comb_block["diebold_mariano"]["delta_log_loss"],
            p=comb_block["diebold_mariano"]["p_one_sided"],
            b=comb_block["encompassing"]["beta_res"],
        )
    )
    print(f"GATE1={comb_block['verdict']}")


if __name__ == "__main__":
    main()
