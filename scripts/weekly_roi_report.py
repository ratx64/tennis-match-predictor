#!/usr/bin/env python3
"""Weekly tennis paper ROI + filter digest (Telegram + optional email)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import smtplib
import sys
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from src.notifications import TelegramConfig, TelegramNotifier  # noqa: E402


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _email_send(subject: str, body: str) -> tuple[bool, str]:
    host = os.getenv("SMTP_HOST", "").strip()
    if not host:
        return False, "SMTP_HOST not set"
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip()
    mail_from = os.getenv("SMTP_FROM", user).strip()
    mail_to = os.getenv("SMTP_TO", "").strip() or os.getenv("PAPER_ROI_EMAIL_TO", "").strip()
    if not mail_to:
        return False, "SMTP_TO / PAPER_ROI_EMAIL_TO not set"
    use_tls = os.getenv("SMTP_TLS", "1").strip().lower() in {"1", "true", "yes", "on"}

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = mail_from
    msg["To"] = mail_to
    msg.set_content(body)

    try:
        with smtplib.SMTP(host, port, timeout=30) as smtp:
            if use_tls:
                smtp.starttls()
            if user:
                smtp.login(user, password)
            smtp.send_message(msg)
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def build_report() -> tuple[str, dict]:
    paper = _load(settings.paper_ledger_path)
    bankroll = _load(settings.bankroll_path)
    open_bets = _load(settings.open_bets_path)
    summary_path = settings.data_dir / "backtest" / "filter_edge" / "summary.json"
    filter_summary = {}
    if summary_path.exists():
        try:
            filter_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            filter_summary = {}

    def _paper_window(df: pd.DataFrame, days: int | None) -> dict:
        if df.empty or "paper_pnl_units" not in df.columns:
            return {"n": 0, "win_rate": None, "units_staked": 0.0, "units_pnl": 0.0, "roi": None}
        slice_df = df
        if days is not None and "settled_at" in df.columns:
            ts = pd.to_datetime(df["settled_at"], errors="coerce", utc=True)
            cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=int(days))
            slice_df = df[ts >= cut]
        if slice_df.empty:
            return {"n": 0, "win_rate": None, "units_staked": 0.0, "units_pnl": 0.0, "roi": None}
        n = len(slice_df)
        wr = (
            float(slice_df["result"].eq("win").mean())
            if "result" in slice_df.columns
            else None
        )
        staked = float(
            pd.to_numeric(slice_df.get("paper_stake_units", 1), errors="coerce")
            .fillna(1)
            .sum()
        )
        pnl = float(pd.to_numeric(slice_df["paper_pnl_units"], errors="coerce").fillna(0).sum())
        roi = pnl / staked if staked else 0.0
        return {
            "n": n,
            "win_rate": round(wr, 4) if wr is not None else None,
            "units_staked": round(staked, 2),
            "units_pnl": round(pnl, 2),
            "roi": round(roi, 4),
        }

    paper_stats = _paper_window(paper, None)
    paper_windows = {
        "7d": _paper_window(paper, 7),
        "14d": _paper_window(paper, 14),
        "30d": _paper_window(paper, 30),
        "all": paper_stats,
    }
    settled = (
        bankroll[bankroll["result"].isin(["win", "loss", "push"])]
        if not bankroll.empty
        else pd.DataFrame()
    )
    if not settled.empty:
        staked = float(pd.to_numeric(settled["stake"], errors="coerce").fillna(0).sum())
        pnl = float(pd.to_numeric(settled["pnl"], errors="coerce").fillna(0).sum())
        kelly = {
            "n": int(len(settled)),
            "wr": round(float(settled["result"].eq("win").mean()), 4),
            "pnl": round(pnl, 2),
            "roi": round(pnl / staked, 4) if staked else 0.0,
        }
    else:
        kelly = {"n": 0, "wr": None, "pnl": 0, "roi": None}

    open_n = 0
    if not open_bets.empty:
        if "status" in open_bets.columns:
            open_n = int(open_bets["status"].astype(str).str.lower().eq("open").sum())
        else:
            open_n = len(open_bets)

    live = filter_summary.get("current_live_summary") or {}
    best = filter_summary.get("best_positive_ci_cell") or filter_summary.get("best_grid_cell")
    cal_gap = filter_summary.get("calibration_overconfidence")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bot": "moneyball-tennis",
        "filters": {
            "min_value_prob": settings.min_value_prob,
            "max_value_prob": settings.max_value_prob,
            "min_edge": settings.min_edge,
            "min_bet_odds": settings.min_bet_odds,
            "max_bet_odds": settings.max_bet_odds,
            "enable_parlays": settings.enable_parlays,
        },
        "paper": paper_stats,
        "paper_windows": paper_windows,
        "kelly": kelly,
        "open_bets": open_n,
        "backtest_live_filter": live,
        "backtest_best_cell": best,
        "calibration_overconfidence": cal_gap,
    }

    def _fmt_paper(label: str, s: dict) -> str:
        return (
            f"  {label:5s} n={s['n']} wr={s['win_rate']} "
            f"pnl={s['units_pnl']}u roi={s['roi']}"
        )

    lines = [
        "Tennis weekly paper ROI",
        f"UTC {payload['generated_at_utc'][:19]}",
        "",
        "Live filters: "
        f"p[{settings.min_value_prob:.2f}-{settings.max_value_prob:.2f}] "
        f"edge≥{settings.min_edge:.2f} odds[{settings.min_bet_odds:.2f}-{settings.max_bet_odds:.2f}] "
        f"parlays={'on' if settings.enable_parlays else 'off'}",
        "",
        "Paper 1u (lifetime vs rolling):",
        _fmt_paper("all", paper_windows["all"]),
        _fmt_paper("30d", paper_windows["30d"]),
        _fmt_paper("14d", paper_windows["14d"]),
        _fmt_paper("7d", paper_windows["7d"]),
        f"Kelly: n={kelly['n']} wr={kelly['wr']} pnl={kelly['pnl']} roi={kelly['roi']}",
        f"Open bets remaining: {open_n}",
    ]
    if live:
        lines.append(
            f"Backtest under live filter: n={live.get('n_bets')} "
            f"roi={live.get('roi_flat')} ci=[{live.get('roi_ci_lo')},{live.get('roi_ci_hi')}]"
        )
    if cal_gap is not None:
        lines.append(f"Calibration overconfidence (pred-emp): {cal_gap}")
    if best:
        lines.append(
            f"Best grid cell: {best.get('label')} roi={best.get('roi_flat')} "
            f"ci_lo={best.get('roi_ci_lo')} n={best.get('n_bets')}"
        )
    lines.append("")
    n = int(paper_stats["n"] or 0)
    lines.append(f"Progress to 100 paper bets: {n}/100")
    if n < 100:
        lines.append("Status: SAMPLE TOO SMALL — paper only")
    elif float(paper_stats.get("roi") or 0) <= 0:
        lines.append("Status: paper ROI≤0 — do not scale")
    else:
        lines.append("Status: paper ROI>0 — continue tracking to 100+")

    return "\n".join(lines), payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-telegram", action="store_true")
    parser.add_argument("--no-email", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument(
        "--out",
        default=str(settings.logs_dir / "weekly_roi_report.json"),
    )
    parser.add_argument(
        "--refresh-filter-report",
        action="store_true",
        help="Re-run filter_edge_report.py before digest (slow)",
    )
    args = parser.parse_args()

    if args.refresh_filter_report:
        import subprocess

        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "filter_edge_report.py"),
            "--calibrate",
        ]
        print("Refreshing filter edge report…")
        subprocess.run(cmd, cwd=str(ROOT), check=False)

    text, payload = build_report()
    print(text)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nJSON -> {out}")

    if args.print_only:
        return 0

    if not args.no_telegram:
        logger = logging.getLogger("weekly_roi")
        logging.basicConfig(level=logging.INFO)
        notifier = TelegramNotifier(
            TelegramConfig(
                bot_token=settings.telegram_bot_token,
                chat_id=settings.telegram_chat_id,
                message_thread_id=settings.telegram_message_thread_id,
            ),
            logger,
        )
        if notifier.enabled:
            ok = notifier.send(text)
            print(f"Telegram: {'ok' if ok else 'fail'}")
        else:
            print("Telegram: not configured")
    else:
        print("Telegram: skipped")

    if not args.no_email:
        ok, detail = _email_send("Tennis weekly paper ROI", text)
        print(f"Email: {'ok' if ok else 'skip/fail'} ({detail})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
