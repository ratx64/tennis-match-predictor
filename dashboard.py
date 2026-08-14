from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

BANKROLL_PATH = ROOT / "bankroll.csv"
BETS_PATH = ROOT / "todays_bets.csv"
SUMMARY_PATH = ROOT / "data" / "bankroll_summary.csv"


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def projection(balance: float, monthly_roi_pct: float, months: int) -> float:
    m = monthly_roi_pct / 100.0
    return float(balance * ((1 + m) ** months))


def main() -> None:
    st.set_page_config(page_title="Moneyball Tennis BetBot v2", layout="wide")

    st.title("Moneyball Tennis BetBot v2.0")
    st.caption("Pure model probabilities + value filter + bankroll tracking")

    bankroll = load_csv(BANKROLL_PATH)
    bets = load_csv(BETS_PATH)
    summary = load_csv(SUMMARY_PATH)

    c1, c2, c3, c4 = st.columns(4)

    current_balance = 0.0
    if not bankroll.empty and "balance" in bankroll.columns:
        balances = pd.to_numeric(bankroll["balance"], errors="coerce").dropna()
        if not balances.empty:
            current_balance = float(balances.iloc[-1])

    if bets.empty:
        total_open = 0
    elif "type" in bets.columns:
        total_open = int((bets["type"] == "Single (Value)").sum())
    else:
        total_open = int(len(bets))
    avg_edge = 0.0
    if not bets.empty and "edge_pct" in bets.columns:
        avg_edge = float(pd.to_numeric(bets["edge_pct"], errors="coerce").dropna().mean())

    roi = 0.0
    if not summary.empty and "roi" in summary.columns:
        roi = float(pd.to_numeric(summary["roi"], errors="coerce").fillna(0).iloc[-1]) * 100.0

    c1.metric("Current Bankroll", f"${current_balance:,.2f}")
    c2.metric("Today Value Bets", str(total_open))
    c3.metric("Avg Edge %", f"{avg_edge:.2f}%")
    c4.metric("ROI (settled)", f"{roi:.2f}%")

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Bankroll Curve")
        if bankroll.empty or "date" not in bankroll.columns or "balance" not in bankroll.columns:
            st.info("No bankroll history yet. Run `python src/05_bankroll.py --init-only` first.")
        else:
            chart_df = bankroll.copy()
            chart_df["date"] = pd.to_datetime(chart_df["date"], errors="coerce")
            chart_df["balance"] = pd.to_numeric(chart_df["balance"], errors="coerce")
            chart_df = chart_df.dropna(subset=["date", "balance"])
            st.line_chart(chart_df.set_index("date")["balance"])

    with right:
        st.subheader("Growth Calculator")
        start = st.number_input("Starting balance", min_value=0.0, value=float(current_balance or 100.0), step=10.0)
        monthly_roi = st.slider("Monthly ROI %", min_value=1.0, max_value=15.0, value=5.0, step=0.5)
        months = st.slider("Months", min_value=1, max_value=36, value=12, step=1)
        projected = projection(start, monthly_roi, months)
        st.success(f"Projected bankroll after {months} months: ${projected:,.2f}")

    st.subheader("Today's Suggested Bets")
    if bets.empty:
        st.info("No value bets generated today.")
    else:
        display_cols = [
            c
            for c in [
                "bet_id",
                "commence_time",
                "match",
                "bet_on",
                "our_prob",
                "bookie_implied",
                "edge_pct",
                "odds",
                "stake",
                "type",
            ]
            if c in bets.columns
        ]
        show = bets[display_cols].copy()
        for col in ["our_prob", "bookie_implied", "edge_pct", "odds", "stake"]:
            if col in show.columns:
                show[col] = pd.to_numeric(show[col], errors="coerce")
        st.dataframe(show, use_container_width=True)


if __name__ == "__main__":
    main()
