from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.utils import (
    clean_player_name,
    ensure_project_dirs,
    identity_match_key,
    identity_match_keys,
    is_atp_singles_sport_key,
    match_key,
    parse_date,
    redact_secrets,
    remove_vig_two_way,
    surface_from_sport_key,
)

UPCOMING_COLUMNS = [
    "event_id",
    "sport_key",
    "commence_time",
    "surface",
    "p1",
    "p2",
    "p1_best_odds",
    "p2_best_odds",
    "p1_best_bookie",
    "p2_best_bookie",
    "p1_implied_fair",
    "p2_implied_fair",
    "favorite",
    "best_odds",
    "bookie_implied",
]


def _write_upcoming(rows: list[dict[str, object]] | pd.DataFrame) -> pd.DataFrame:
    """Always write a headered upcoming.csv so downstream predict never sees a 0-byte file."""
    upcoming = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if upcoming.empty:
        upcoming = pd.DataFrame(columns=UPCOMING_COLUMNS)
    else:
        for col in UPCOMING_COLUMNS:
            if col not in upcoming.columns:
                upcoming[col] = pd.NA
        upcoming = upcoming[UPCOMING_COLUMNS]
    settings.upcoming_path.parent.mkdir(parents=True, exist_ok=True)
    upcoming.to_csv(settings.upcoming_path, index=False)
    return upcoming


def _print(msg: str) -> None:
    print(f"[01_data_pull] {redact_secrets(msg)}")


def _redact_exc(exc: BaseException) -> str:
    return redact_secrets(exc)





def _first_present(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def _pick_cols(columns: Iterable[str], suffix: str) -> list[str]:
    preferred_prefixes = ("B365", "PS", "Max", "Avg", "SJ", "EX", "LB", "GB", "CB", "IW")
    selected: list[str] = []
    for col in columns:
        c = col.strip()
        if not c.endswith(suffix):
            continue
        if any(c.startswith(prefix) for prefix in preferred_prefixes):
            selected.append(c)
    return selected


def _sackmann_candidate_urls() -> list[str]:
    urls: list[str] = []
    for url in (settings.sackmann_repo_url, *settings.sackmann_repo_urls):
        cleaned = str(url or "").strip()
        if cleaned and cleaned not in urls:
            urls.append(cleaned)
    return urls


def _local_atp_match_files(local: Path | None = None) -> list[Path]:
    root = local or settings.sackmann_local_dir
    if not root.exists():
        return []
    # Prefer flat layout; also accept nested mirrors (e.g. data/raw/atp_matches_*.csv).
    files = sorted(root.glob("atp_matches_*.csv"))
    if files:
        return files
    return sorted(root.rglob("atp_matches_*.csv"))


def _flatten_nested_atp_csvs(local: Path) -> int:
    """If mirror stores CSVs under nested dirs, copy missing files to repo root."""
    copied = 0
    for path in sorted(local.rglob("atp_matches_*.csv")):
        if path.parent == local:
            continue
        dest = local / path.name
        if dest.exists() and dest.stat().st_mtime >= path.stat().st_mtime:
            continue
        shutil.copy2(path, dest)
        copied += 1
    return copied


def _git_set_origin(local: Path, url: str) -> None:
    try:
        from git import Repo

        repo = Repo(local)
        if "origin" in [r.name for r in repo.remotes]:
            repo.remotes.origin.set_url(url)
        else:
            repo.create_remote("origin", url)
        return
    except Exception:
        pass
    subprocess.run(["git", "-C", str(local), "remote", "set-url", "origin", url], check=False)
    # set-url fails if origin missing; add as fallback
    result = subprocess.run(
        ["git", "-C", str(local), "remote"],
        check=False,
        capture_output=True,
        text=True,
    )
    if "origin" not in (result.stdout or ""):
        subprocess.run(["git", "-C", str(local), "remote", "add", "origin", url], check=False)


def _git_pull(local: Path) -> None:
    try:
        from git import Repo

        Repo(local).remotes.origin.pull()
        return
    except Exception:
        subprocess.run(["git", "-C", str(local), "pull", "--ff-only"], check=True)


def _git_clone(url: str, local: Path) -> None:
    try:
        from git import Repo

        Repo.clone_from(url, local)
        return
    except Exception:
        subprocess.run(["git", "clone", "--depth", "1", url, str(local)], check=True)


def _tml_candidate_bases() -> list[str]:
    bases: list[str] = []
    extra = getattr(settings, "tml_raw_base_urls", ())
    for url in (settings.tml_raw_base_url, *extra):
        cleaned = str(url or "").strip().rstrip("/")
        if cleaned and cleaned not in bases:
            bases.append(cleaned)
    return bases


def _tml_row_count(text: str) -> int:
    return max(text.count("\n") - 1, 0)


def _sync_tml_year_overlays() -> int:
    """
    Download recent year CSVs from TennisMyLife (live Sackmann-compatible data).

    Jeff Sackmann's tennis_atp repo is gone from GitHub; TML keeps yearly files
    updated. We write them as atp_matches_YYYY.csv next to historical files.

    Prefer stats.tennismylife.org (current season) over the GitHub mirror, which
    can freeze mid-year. Never replace a local year file with a shorter download.
    """
    bases = _tml_candidate_bases()
    if not bases:
        return 0

    local = settings.sackmann_local_dir
    local.mkdir(parents=True, exist_ok=True)
    current_year = int(pd.Timestamp.now("UTC").year)
    years = range(current_year - max(0, settings.tml_overlay_years - 1), current_year + 1)
    updated = 0

    for year in years:
        dest = local / f"atp_matches_{year}.csv"
        best_text: str | None = None
        best_rows = -1
        best_url = ""
        last_error: Exception | None = None

        for base in bases:
            url = f"{base}/{year}.csv"
            try:
                _print(f"Overlay TML year {year}: {url}")
                response = requests.get(url, timeout=60)
                if response.status_code == 404:
                    _print(f"TML year {year} not published yet at {base} (404)")
                    continue
                response.raise_for_status()
                text = response.text
                header = text.splitlines()[0] if text else ""
                if "tourney_date" not in header or "winner_name" not in header:
                    raise RuntimeError(f"Unexpected TML header for {year} from {base}")
                rows = _tml_row_count(text)
                if rows > best_rows:
                    best_text = text
                    best_rows = rows
                    best_url = url
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _print(f"TML overlay candidate skipped for {year} ({base}): {exc}")

        if best_text is None:
            _print(f"TML overlay skipped for {year}: {last_error or 'no candidate succeeded'}")
            continue

        if dest.exists():
            try:
                existing_rows = _tml_row_count(dest.read_text(encoding="utf-8", errors="replace"))
            except Exception:  # noqa: BLE001
                existing_rows = -1
            if existing_rows > best_rows:
                _print(
                    f"TML overlay kept local {dest.name} ({existing_rows} rows) "
                    f"over shorter download ({best_rows} rows from {best_url})"
                )
                continue

        dest.write_text(best_text, encoding="utf-8")
        _print(f"TML overlay wrote {dest.name}: {best_rows} rows from {best_url}")
        updated += 1

    return updated


def pull_sackmann(force_clone: bool = False) -> None:
    """
    Refresh ATP match CSVs used by the model.

    Strategy:
      1) git clone/pull from candidate Sackmann-format remotes
      2) flatten nested mirror layouts
      3) overlay recent years from TennisMyLife raw CSVs
      4) if network fails but local CSVs exist, continue (non-fatal)
    """
    local = settings.sackmann_local_dir
    local.parent.mkdir(parents=True, exist_ok=True)
    candidates = _sackmann_candidate_urls()
    had_local = bool(_local_atp_match_files(local))

    if force_clone and local.exists():
        shutil.rmtree(local)
        had_local = False

    git_ok = False
    last_error: Exception | None = None

    if not local.exists() or not any(local.iterdir()):
        for url in candidates:
            try:
                _print(f"Cloning ATP data repo -> {local} ({url})")
                _git_clone(url, local)
                git_ok = True
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _print(f"Clone failed for {url}: {exc}")
                if local.exists():
                    shutil.rmtree(local, ignore_errors=True)
    else:
        for url in candidates:
            try:
                _print(f"Pulling latest ATP data ({url})")
                _git_set_origin(local, url)
                _git_pull(local)
                git_ok = True
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _print(f"Pull failed for {url}: {exc}")

    if local.exists():
        copied = _flatten_nested_atp_csvs(local)
        if copied:
            _print(f"Flattened {copied} nested atp_matches_*.csv file(s) to {local}")

    overlay_n = _sync_tml_year_overlays()
    if overlay_n:
        _print(f"Applied {overlay_n} TML year overlay(s)")

    files = _local_atp_match_files(local)
    if files:
        _print(f"ATP match files ready: {len(files)} (git_ok={git_ok})")
        return

    if had_local:
        _print(f"WARNING: refresh failed but previous local CSVs remain usable ({last_error})")
        return

    raise RuntimeError(
        "No ATP match CSVs available after clone/pull/overlay attempts. "
        f"Last error: {last_error}"
    )


def kaggle_supplement() -> None:
    """Download and unzip Kaggle supplemental ATP dataset."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    settings.kaggle_download_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    _print(f"Downloading Kaggle dataset: {settings.kaggle_dataset}")
    api.dataset_download_files(
        settings.kaggle_dataset,
        path=str(settings.kaggle_download_dir),
        unzip=True,
        quiet=False,
    )


def tennis_data_uk_odds(year: int | None = None) -> pd.DataFrame:
    """Pull latest yearly odds workbook from tennis-data.co.uk."""
    y = int(year or pd.Timestamp.now("UTC").year)
    urls = [f"https://www.tennis-data.co.uk/{y}/{y}.xlsx", f"http://www.tennis-data.co.uk/{y}/{y}.xlsx"]

    workbook: dict[str, pd.DataFrame] | None = None
    last_error: Exception | None = None
    for url in urls:
        try:
            _print(f"Downloading odds workbook: {url}")
            workbook = pd.read_excel(url, sheet_name=None)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if workbook is None:
        raise RuntimeError(f"Failed to download tennis-data workbook for {y}: {last_error}")

    frames: list[pd.DataFrame] = []
    for sheet, df in workbook.items():
        if df.empty:
            continue
        temp = df.copy()
        temp["source_sheet"] = sheet
        frames.append(temp)

    if not frames:
        raise RuntimeError("Workbook loaded but contained no rows")

    raw = pd.concat(frames, ignore_index=True)
    date_col = _first_present(raw.columns.tolist(), ["Date"])
    winner_col = _first_present(raw.columns.tolist(), ["Winner", "winner_name"])
    loser_col = _first_present(raw.columns.tolist(), ["Loser", "loser_name"])
    surface_col = _first_present(raw.columns.tolist(), ["Surface"])

    if not date_col or not winner_col or not loser_col:
        raise RuntimeError("Could not find Date/Winner/Loser columns in tennis-data workbook")

    winner_odds_cols = _pick_cols(raw.columns.tolist(), "W")
    loser_odds_cols = _pick_cols(raw.columns.tolist(), "L")

    odds = pd.DataFrame(
        {
            "match_date": pd.to_datetime(raw[date_col], dayfirst=True, errors="coerce"),
            "winner_name": raw[winner_col].astype(str),
            "loser_name": raw[loser_col].astype(str),
            "surface": raw[surface_col].astype(str) if surface_col else "Hard",
            "source_sheet": raw["source_sheet"].astype(str),
        }
    )

    if winner_odds_cols:
        winner_odds = raw[winner_odds_cols].apply(pd.to_numeric, errors="coerce")
        odds["best_odds_w"] = winner_odds.max(axis=1)
    else:
        odds["best_odds_w"] = np.nan

    if loser_odds_cols:
        loser_odds = raw[loser_odds_cols].apply(pd.to_numeric, errors="coerce")
        odds["best_odds_l"] = loser_odds.max(axis=1)
    else:
        odds["best_odds_l"] = np.nan

    fair_probs = odds.apply(
        lambda r: remove_vig_two_way(r.get("best_odds_w"), r.get("best_odds_l")),
        axis=1,
        result_type="expand",
    )
    odds[["fair_prob_w", "fair_prob_l"]] = fair_probs

    odds = odds.dropna(subset=["match_date", "winner_name", "loser_name"]).copy()
    odds["winner_clean"] = odds["winner_name"].map(clean_player_name)
    odds["loser_clean"] = odds["loser_name"].map(clean_player_name)
    odds["join_key"] = odds.apply(
        lambda r: match_key(r["match_date"], r["winner_name"], r["loser_name"]),
        axis=1,
    )
    odds = odds.drop_duplicates(subset=["join_key"], keep="last")

    out_path = settings.data_dir / "tennis_data_uk.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    odds.to_csv(out_path, index=False)
    _print(f"Saved tennis-data odds rows: {len(odds)} -> {out_path}")
    return odds


def _parse_sackmann_dates(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.to_datetime(numeric, format="%Y%m%d", errors="coerce")


def _load_sackmann_matches() -> pd.DataFrame:
    files = _local_atp_match_files()
    if not files:
        return pd.DataFrame()

    keep_cols = {
        "tourney_date",
        "surface",
        "winner_name",
        "loser_name",
        "winner_rank",
        "loser_rank",
        "winner_age",
        "loser_age",
        "winner_ht",
        "loser_ht",
        "winner_hand",
        "loser_hand",
        "w_ace",
        "l_ace",
        "w_df",
        "l_df",
        "w_svpt",
        "l_svpt",
        "w_1stWon",
        "l_1stWon",
        "w_2ndWon",
        "l_2ndWon",
        "w_bpSaved",
        "l_bpSaved",
        "w_bpFaced",
        "l_bpFaced",
        "best_of",
        "minutes",
        "round",
        "tourney_name",
        "tourney_level",
        "match_num",
        "score",
    }

    chunks: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_csv(path, low_memory=False)
        present = [c for c in df.columns if c in keep_cols]
        slim = df[present].copy()
        chunks.append(slim)

    atp = pd.concat(chunks, ignore_index=True)
    atp["match_date"] = _parse_sackmann_dates(atp["tourney_date"])
    atp = atp.dropna(subset=["match_date", "winner_name", "loser_name"]).copy()
    atp["source"] = "sackmann"
    _print(f"Loaded Sackmann rows: {len(atp)}")
    return atp


def _enrich_kaggle_two_player_schema(df: pd.DataFrame) -> pd.DataFrame:
    cols = df.columns.tolist()
    p1_col = _first_present(cols, ["Player_1", "player_1", "player1", "p1"])
    p2_col = _first_present(cols, ["Player_2", "player_2", "player2", "p2"])

    if "winner_name" not in df.columns:
        win_col = _first_present(cols, ["Winner", "winner"])
        if win_col:
            df = df.rename(columns={win_col: "winner_name"})

    if "loser_name" not in df.columns and p1_col and p2_col and "winner_name" in df.columns:
        p1 = df[p1_col].astype(str).str.strip()
        p2 = df[p2_col].astype(str).str.strip()
        w = df["winner_name"].astype(str).str.strip()
        loser = np.where(w.eq(p1), p2, np.where(w.eq(p2), p1, np.nan))
        df["loser_name"] = loser

    if p1_col and p2_col and "winner_name" in df.columns:
        p1 = df[p1_col].astype(str).str.strip()
        p2 = df[p2_col].astype(str).str.strip()
        w = df["winner_name"].astype(str).str.strip()
        w_is_p1 = w.eq(p1)

        r1_col = _first_present(df.columns.tolist(), ["Rank_1", "rank_1", "WRank"])
        r2_col = _first_present(df.columns.tolist(), ["Rank_2", "rank_2", "LRank"])
        if "winner_rank" not in df.columns and r1_col and r2_col:
            r1 = pd.to_numeric(df[r1_col], errors="coerce")
            r2 = pd.to_numeric(df[r2_col], errors="coerce")
            df["winner_rank"] = np.where(w_is_p1, r1, r2)
            df["loser_rank"] = np.where(w_is_p1, r2, r1)

        o1_col = _first_present(df.columns.tolist(), ["Odd_1", "odd_1"])
        o2_col = _first_present(df.columns.tolist(), ["Odd_2", "odd_2"])
        if "best_odds_w" not in df.columns and o1_col and o2_col:
            o1 = pd.to_numeric(df[o1_col], errors="coerce")
            o2 = pd.to_numeric(df[o2_col], errors="coerce")
            df["best_odds_w"] = np.where(w_is_p1, o1, o2)
            df["best_odds_l"] = np.where(w_is_p1, o2, o1)

    if "best_odds_w" in df.columns and "best_odds_l" in df.columns:
        imp_w = np.where(pd.to_numeric(df["best_odds_w"], errors="coerce") > 1, 1 / pd.to_numeric(df["best_odds_w"], errors="coerce"), np.nan)
        imp_l = np.where(pd.to_numeric(df["best_odds_l"], errors="coerce") > 1, 1 / pd.to_numeric(df["best_odds_l"], errors="coerce"), np.nan)
        total = imp_w + imp_l
        df["fair_prob_w"] = np.where(total > 0, imp_w / total, np.nan)
        df["fair_prob_l"] = np.where(total > 0, imp_l / total, np.nan)

    return df


def _load_kaggle_matches() -> pd.DataFrame:
    if not settings.kaggle_download_dir.exists():
        return pd.DataFrame()

    required = {"winner_name", "loser_name"}
    collected: list[pd.DataFrame] = []

    for path in sorted(settings.kaggle_download_dir.rglob("*.csv")):
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:  # noqa: BLE001
            continue

        rename_map = {}
        if "Date" in df.columns and "match_date" not in df.columns:
            rename_map["Date"] = "match_date"
        if "Surface" in df.columns and "surface" not in df.columns:
            rename_map["Surface"] = "surface"
        if "Winner" in df.columns and "winner_name" not in df.columns:
            rename_map["Winner"] = "winner_name"
        if "Loser" in df.columns and "loser_name" not in df.columns:
            rename_map["Loser"] = "loser_name"
        if rename_map:
            df = df.rename(columns=rename_map)

        df = _enrich_kaggle_two_player_schema(df)

        if not required.issubset(set(df.columns)):
            continue

        if "match_date" in df.columns:
            df["match_date"] = parse_date(df["match_date"])
        elif "tourney_date" in df.columns:
            df["match_date"] = _parse_sackmann_dates(df["tourney_date"])
        else:
            continue

        if "surface" not in df.columns:
            df["surface"] = "Hard"

        minimal = pd.DataFrame(
            {
                "match_date": df["match_date"],
                "surface": df["surface"],
                "winner_name": df["winner_name"],
                "loser_name": df["loser_name"],
                "winner_rank": pd.to_numeric(df["winner_rank"], errors="coerce") if "winner_rank" in df.columns else np.nan,
                "loser_rank": pd.to_numeric(df["loser_rank"], errors="coerce") if "loser_rank" in df.columns else np.nan,
                "winner_age": pd.to_numeric(df["winner_age"], errors="coerce") if "winner_age" in df.columns else np.nan,
                "loser_age": pd.to_numeric(df["loser_age"], errors="coerce") if "loser_age" in df.columns else np.nan,
                "winner_ht": pd.to_numeric(df["winner_ht"], errors="coerce") if "winner_ht" in df.columns else np.nan,
                "loser_ht": pd.to_numeric(df["loser_ht"], errors="coerce") if "loser_ht" in df.columns else np.nan,
                "winner_hand": df["winner_hand"] if "winner_hand" in df.columns else np.nan,
                "loser_hand": df["loser_hand"] if "loser_hand" in df.columns else np.nan,
                "w_ace": pd.to_numeric(df["w_ace"], errors="coerce") if "w_ace" in df.columns else np.nan,
                "l_ace": pd.to_numeric(df["l_ace"], errors="coerce") if "l_ace" in df.columns else np.nan,
                "w_df": pd.to_numeric(df["w_df"], errors="coerce") if "w_df" in df.columns else np.nan,
                "l_df": pd.to_numeric(df["l_df"], errors="coerce") if "l_df" in df.columns else np.nan,
                "w_svpt": pd.to_numeric(df["w_svpt"], errors="coerce") if "w_svpt" in df.columns else np.nan,
                "l_svpt": pd.to_numeric(df["l_svpt"], errors="coerce") if "l_svpt" in df.columns else np.nan,
                "w_1stWon": pd.to_numeric(df["w_1stWon"], errors="coerce") if "w_1stWon" in df.columns else np.nan,
                "l_1stWon": pd.to_numeric(df["l_1stWon"], errors="coerce") if "l_1stWon" in df.columns else np.nan,
                "w_2ndWon": pd.to_numeric(df["w_2ndWon"], errors="coerce") if "w_2ndWon" in df.columns else np.nan,
                "l_2ndWon": pd.to_numeric(df["l_2ndWon"], errors="coerce") if "l_2ndWon" in df.columns else np.nan,
                "w_bpSaved": pd.to_numeric(df["w_bpSaved"], errors="coerce") if "w_bpSaved" in df.columns else np.nan,
                "l_bpSaved": pd.to_numeric(df["l_bpSaved"], errors="coerce") if "l_bpSaved" in df.columns else np.nan,
                "w_bpFaced": pd.to_numeric(df["w_bpFaced"], errors="coerce") if "w_bpFaced" in df.columns else np.nan,
                "l_bpFaced": pd.to_numeric(df["l_bpFaced"], errors="coerce") if "l_bpFaced" in df.columns else np.nan,
                "best_of": pd.to_numeric(df["best_of"], errors="coerce") if "best_of" in df.columns else (pd.to_numeric(df["Best of"], errors="coerce") if "Best of" in df.columns else np.nan),
                "minutes": pd.to_numeric(df["minutes"], errors="coerce") if "minutes" in df.columns else np.nan,
                "round": df["round"] if "round" in df.columns else (df["Round"] if "Round" in df.columns else np.nan),
                "tourney_name": df["tourney_name"] if "tourney_name" in df.columns else (df["Tournament"] if "Tournament" in df.columns else np.nan),
                "tourney_level": df["tourney_level"] if "tourney_level" in df.columns else (df["Series"] if "Series" in df.columns else np.nan),
                "match_num": pd.to_numeric(df["match_num"], errors="coerce") if "match_num" in df.columns else np.nan,
                "best_odds_w": pd.to_numeric(df["best_odds_w"], errors="coerce") if "best_odds_w" in df.columns else np.nan,
                "best_odds_l": pd.to_numeric(df["best_odds_l"], errors="coerce") if "best_odds_l" in df.columns else np.nan,
                "fair_prob_w": pd.to_numeric(df["fair_prob_w"], errors="coerce") if "fair_prob_w" in df.columns else np.nan,
                "fair_prob_l": pd.to_numeric(df["fair_prob_l"], errors="coerce") if "fair_prob_l" in df.columns else np.nan,
            }
        )
        minimal["source"] = f"kaggle:{path.name}"
        collected.append(minimal)

    if not collected:
        return pd.DataFrame()

    kaggle = pd.concat(collected, ignore_index=True)
    kaggle = kaggle.dropna(subset=["match_date", "winner_name", "loser_name"])
    _print(f"Loaded Kaggle rows: {len(kaggle)}")
    return kaggle


_ODDS_OVERLAY_COLS = ("best_odds_w", "best_odds_l", "fair_prob_w", "fair_prob_l")


def _attach_identity_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["identity_key"] = [
        identity_match_key(date, winner, loser)
        for date, winner, loser in zip(out["match_date"], out["winner_name"], out["loser_name"])
    ]
    return out


def _odds_lookup_table(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Map every identity candidate key to a two-way odds record."""
    table: dict[str, dict[str, float]] = {}
    if df.empty or "best_odds_w" not in df.columns:
        return table
    for col in _ODDS_OVERLAY_COLS:
        if col not in df.columns:
            df = df.copy()
            df[col] = np.nan
    for date, winner, loser, ow, ol, fw, fl in zip(
        df["match_date"],
        df["winner_name"],
        df["loser_name"],
        pd.to_numeric(df["best_odds_w"], errors="coerce"),
        pd.to_numeric(df["best_odds_l"], errors="coerce"),
        pd.to_numeric(df["fair_prob_w"], errors="coerce"),
        pd.to_numeric(df["fair_prob_l"], errors="coerce"),
    ):
        if not np.isfinite(ow) or not np.isfinite(ol):
            continue
        rec = {
            "best_odds_w": float(ow),
            "best_odds_l": float(ol),
            "fair_prob_w": float(fw) if np.isfinite(fw) else float("nan"),
            "fair_prob_l": float(fl) if np.isfinite(fl) else float("nan"),
        }
        for key in identity_match_keys(date, winner, loser):
            table.setdefault(key, rec)
    return table


def _apply_odds_lookup(base: pd.DataFrame, table: dict[str, dict[str, float]]) -> pd.DataFrame:
    if not table or base.empty:
        return base
    out = base
    hits = np.zeros(len(out), dtype=bool)
    values = {col: np.full(len(out), np.nan, dtype=np.float64) for col in _ODDS_OVERLAY_COLS}
    for i, (date, winner, loser) in enumerate(
        zip(out["match_date"], out["winner_name"], out["loser_name"])
    ):
        rec = None
        for key in identity_match_keys(date, winner, loser):
            rec = table.get(key)
            if rec is not None:
                break
        if rec is None:
            continue
        hits[i] = True
        for col in _ODDS_OVERLAY_COLS:
            values[col][i] = rec[col]
    for col in _ODDS_OVERLAY_COLS:
        if col not in out.columns:
            out[col] = np.nan
        existing = pd.to_numeric(out[col], errors="coerce").to_numpy()
        out[col] = np.where(np.isfinite(existing), existing, values[col])
    _print(f"Odds lookup matched {int(hits.sum())} skeleton rows")
    return out


def merge_historical() -> pd.DataFrame:
    atp = _load_sackmann_matches()
    kaggle = _load_kaggle_matches()

    if atp.empty and kaggle.empty:
        raise RuntimeError("No historical rows loaded from Sackmann or Kaggle")

    # Sackmann is the match skeleton (serve/return/age/hand). Kaggle Last F. rows
    # are odds overlays, not a second Elo identity.
    base = atp.copy() if not atp.empty else kaggle.copy()
    base["match_date"] = pd.to_datetime(base["match_date"], errors="coerce")
    base = base.dropna(subset=["match_date", "winner_name", "loser_name"]).copy()
    base = _attach_identity_key(base)
    for col in _ODDS_OVERLAY_COLS:
        if col not in base.columns:
            base[col] = np.nan

    n_before = int(pd.to_numeric(base["best_odds_w"], errors="coerce").notna().sum())
    lookup: dict[str, dict[str, float]] = {}
    if not kaggle.empty:
        lookup.update(_odds_lookup_table(kaggle))
    odds_path = settings.data_dir / "tennis_data_uk.csv"
    if odds_path.exists():
        try:
            uk = pd.read_csv(odds_path)
        except Exception as exc:  # noqa: BLE001
            _print(f"tennis-data overlay skipped: {_redact_exc(exc)}")
            uk = pd.DataFrame()
        if not uk.empty:
            if "match_date" in uk.columns:
                uk["match_date"] = pd.to_datetime(uk["match_date"], errors="coerce")
            lookup.update(_odds_lookup_table(uk))

    if lookup:
        _print(f"Odds lookup keys: {len(lookup)}")
        base = _apply_odds_lookup(base, lookup)

    n_after = int(pd.to_numeric(base["best_odds_w"], errors="coerce").notna().sum())
    _print(f"Odds overlay onto Sackmann skeleton: {n_before} -> {n_after} rows with best_odds_w")

    # Keep exact-date match_key for downstream settlers that still use it.
    base["join_key"] = [
        match_key(date, winner, loser)
        for date, winner, loser in zip(base["match_date"], base["winner_name"], base["loser_name"])
    ]
    base = base.sort_values("match_date").reset_index(drop=True)
    settings.master_matches_path.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(settings.master_matches_path, index=False)
    _print(f"Saved master matches: {len(base)} rows -> {settings.master_matches_path}")
    return base


def scrape_upcoming_with_odds() -> pd.DataFrame:
    if not settings.odds_api_key:
        raise RuntimeError("ODDS_API_KEY missing in environment/.env")

    from src.odds_api_client import (
        OddsApiClient,
        describe_budget,
        list_active_tennis_sport_keys,
        select_sport_keys_for_odds_pull,
        upcoming_odds_pull_is_fresh,
    )

    rows: list[dict[str, object]] = []
    client = OddsApiClient()
    _print(f"Odds budget before pull: {describe_budget(client)}")

    if upcoming_odds_pull_is_fresh(settings.upcoming_path):
        _print(
            f"Skipping odds pull — {settings.upcoming_path.name} is fresh "
            f"(<{getattr(settings, 'odds_min_hours_between_odds_pulls', 20)}h)"
        )
        try:
            return pd.read_csv(settings.upcoming_path)
        except Exception:  # noqa: BLE001
            pass

    if not client.can_request(purpose="odds", need=1):
        _print(f"Skipping odds pulls — no budget left ({describe_budget(client)})")
        upcoming = pd.DataFrame(rows)
        # Keep prior file if present so predict can still run on stale slate.
        if settings.upcoming_path.exists() and settings.upcoming_path.stat().st_size > 32:
            try:
                return pd.read_csv(settings.upcoming_path)
            except Exception:  # noqa: BLE001
                pass
        upcoming.to_csv(settings.upcoming_path, index=False)
        return upcoming

    discovered: list[str] = []
    if settings.odds_discover_sports or not settings.odds_sports:
        try:
            discovered = list_active_tennis_sport_keys(client)
            _print(f"Active tennis keys available: {len(discovered)}")
        except Exception as exc:  # noqa: BLE001
            _print(f"Could not discover sports list from Odds API: {_redact_exc(exc)}")
            discovered = []
            msg = str(exc).lower()
            if "quota" in msg or "budget" in msg or "auth" in msg or "rejected" in msg:
                return _write_upcoming(rows)

    sport_keys = select_sport_keys_for_odds_pull(
        discovered,
        configured=settings.odds_sports,
        max_pulls=settings.odds_max_sport_pulls_per_run,
    )
    # Never spend more than remaining odds budget this run.
    odds_left = client.requests_left_for("odds")
    if odds_left <= 0:
        _print(f"Skipping odds pulls — no budget left ({describe_budget(client)})")
        return _write_upcoming(rows)
    if len(sport_keys) > odds_left:
        _print(
            f"Capping sport pulls {len(sport_keys)} -> {odds_left} to stay in daily budget"
        )
        sport_keys = sport_keys[:odds_left]

    if not sport_keys:
        _print("No tennis sport keys selected for odds pull")
        return _write_upcoming(rows)

    _print(f"Pulling odds for {len(sport_keys)} sport key(s): {', '.join(sport_keys)}")

    for sport in sport_keys:
        if not is_atp_singles_sport_key(sport):
            _print(f"Skipping non-ATP-singles sport key: {sport}")
            continue
        if not client.can_request(purpose="odds", need=1):
            _print(f"Stopping odds pulls early — budget exhausted ({describe_budget(client)})")
            break

        _print(f"Pulling live odds: {sport}")
        response = client.get(
            f"sports/{sport}/odds",
            {
                "regions": settings.odds_regions,
                "markets": settings.odds_markets,
                "oddsFormat": "decimal",
                "dateFormat": "iso",
            },
            purpose="odds",
        )
        if response.skipped:
            _print(f"Odds pull skipped for {sport}: {response.skipped} ({response.error})")
            break
        if response.remaining is not None:
            _print(f"Odds API remaining requests: {response.remaining}")
        if not response.ok:
            if response.status_code == 404:
                _print(f"Sport not available for this endpoint/key: {sport}")
                continue
            if response.status_code in {401, 402, 403}:
                _print(
                    f"Odds API auth/quota rejected for {sport} "
                    f"(HTTP {response.status_code}, remaining={response.remaining})"
                )
                break
            _print(f"Odds pull failed for {sport}: {response.error or response.status_code}")
            continue

        events = response.payload if isinstance(response.payload, list) else []
        stop_after_sport = response.remaining is not None and response.remaining <= 0
        if stop_after_sport:
            _print("Odds API quota hit 0 after this pull — stopping further sport pulls")

        for event in events:
            bookmakers = event.get("bookmakers", [])
            best_price_by_player: dict[str, float] = {}
            best_book_by_player: dict[str, str] = {}

            for bookmaker in bookmakers:
                book_key = bookmaker.get("key", "")
                for market in bookmaker.get("markets", []):
                    if market.get("key") != "h2h":
                        continue
                    for outcome in market.get("outcomes", []):
                        name = str(outcome.get("name", "")).strip()
                        price = outcome.get("price")
                        try:
                            price_f = float(price)
                        except (TypeError, ValueError):
                            continue
                        if price_f <= 1:
                            continue
                        prev = best_price_by_player.get(name, 0.0)
                        if price_f > prev:
                            best_price_by_player[name] = price_f
                            best_book_by_player[name] = str(book_key)

            participants = [
                str(event.get("home_team", "")).strip(),
                str(event.get("away_team", "")).strip(),
            ]
            participants = [p for p in participants if p]
            if len(participants) < 2:
                participants = list(best_price_by_player.keys())

            if len(participants) < 2:
                continue

            p1, p2 = participants[0], participants[1]
            if p1 not in best_price_by_player or p2 not in best_price_by_player:
                keys = list(best_price_by_player.keys())
                if len(keys) < 2:
                    continue
                p1, p2 = keys[0], keys[1]

            odds_1 = float(best_price_by_player[p1])
            odds_2 = float(best_price_by_player[p2])
            fair_1, fair_2 = remove_vig_two_way(odds_1, odds_2)

            favorite = p1 if fair_1 >= fair_2 else p2
            favorite_odds = odds_1 if favorite == p1 else odds_2
            favorite_implied = fair_1 if favorite == p1 else fair_2

            rows.append(
                {
                    "event_id": event.get("id"),
                    "sport_key": sport,
                    "commence_time": event.get("commence_time"),
                    "surface": surface_from_sport_key(
                        sport, fallback=str(event.get("surface") or "Hard")
                    ),
                    "p1": p1,
                    "p2": p2,
                    "p1_best_odds": odds_1,
                    "p2_best_odds": odds_2,
                    "p1_best_bookie": best_book_by_player.get(p1),
                    "p2_best_bookie": best_book_by_player.get(p2),
                    "p1_implied_fair": fair_1,
                    "p2_implied_fair": fair_2,
                    "favorite": favorite,
                    "best_odds": favorite_odds,
                    "bookie_implied": favorite_implied,
                }
            )

        if stop_after_sport:
            break

    upcoming = _write_upcoming(rows)
    if upcoming.empty:
        _print("No upcoming events returned from Odds API")
        return upcoming

    upcoming["commence_time"] = parse_date(upcoming["commence_time"])
    upcoming = upcoming.sort_values("commence_time").reset_index(drop=True)
    upcoming = _write_upcoming(upcoming)
    _print(f"Saved upcoming odds: {len(upcoming)} rows -> {settings.upcoming_path}")
    return upcoming


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull and refresh all data sources")
    parser.add_argument("--skip-sackmann", action="store_true", help="Skip Sackmann repo pull/clone")
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip Kaggle download")
    parser.add_argument("--skip-upcoming", action="store_true", help="Skip live upcoming odds pull")
    parser.add_argument("--skip-tennis-data", action="store_true", help="Skip tennis-data.co.uk historical odds pull")
    parser.add_argument("--year", type=int, default=None, help="Override tennis-data year")
    parser.add_argument("--force-clone", action="store_true", help="Re-clone Sackmann repo")
    args = parser.parse_args()

    ensure_project_dirs()

    if not args.skip_sackmann:
        pull_sackmann(force_clone=args.force_clone)

    if not args.skip_kaggle:
        try:
            kaggle_supplement()
        except Exception as exc:  # noqa: BLE001
            _print(f"Kaggle download skipped: {_redact_exc(exc)}")

    if not args.skip_tennis_data:
        try:
            tennis_data_uk_odds(year=args.year)
        except Exception as exc:  # noqa: BLE001
            _print(f"Historical odds pull skipped: {_redact_exc(exc)}")

    merge_historical()

    if not args.skip_upcoming:
        try:
            scrape_upcoming_with_odds()
        except Exception as exc:  # noqa: BLE001
            _print(f"Upcoming odds pull skipped: {_redact_exc(exc)}")

    _print("All available data pull steps completed")


if __name__ == "__main__":
    main()
