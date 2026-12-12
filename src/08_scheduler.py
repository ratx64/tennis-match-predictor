from __future__ import annotations

import argparse
import atexit
import csv
import errno
import json
import logging
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.notifications import TelegramConfig, TelegramNotifier
from src.prediction_tracking import format_prediction_feedback

WEEKDAY_MAP = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}

TELEGRAM_LEVELS = {"off", "failures", "jobs", "morning_digest"}

# Set by the main loop so long subprocess steps can refresh ops heartbeats.
_STEP_HEARTBEAT_CB: Callable[[], None] | None = None


def _set_step_heartbeat_cb(cb: Callable[[], None] | None) -> None:
    global _STEP_HEARTBEAT_CB
    _STEP_HEARTBEAT_CB = cb


@dataclass(frozen=True)
class RuntimeConfig:
    morning_time: str
    eod_time: str
    days_from: int
    timezone_name: str
    poll_seconds: int
    grace_minutes: int
    step_timeout_seconds: int
    step_retries: int
    step_retry_delay_seconds: int
    train_mode: str
    backtest_mode: str
    weekly_day: int
    state_file: Path
    heartbeat_file: Path
    lock_file: Path
    telegram_notify_level: str


@dataclass(frozen=True)
class StepResult:
    ok: bool
    attempts: int
    error: str | None


class SchedulerState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = self._load()

    def _load(self) -> dict[str, object]:
        if not self.path.exists():
            return self._empty_state()

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return self._empty_state()

        if not isinstance(raw, dict):
            return self._empty_state()

        raw.setdefault("version", 1)
        raw.setdefault("jobs", {})
        raw.setdefault("last_startup_utc", None)
        raw.setdefault("updated_at_utc", None)
        return raw

    @staticmethod
    def _empty_state() -> dict[str, object]:
        return {
            "version": 1,
            "jobs": {},
            "last_startup_utc": None,
            "updated_at_utc": None,
        }

    def job(self, name: str) -> dict[str, object]:
        jobs = self.data.setdefault("jobs", {})
        if not isinstance(jobs, dict):
            self.data["jobs"] = {}
            jobs = self.data["jobs"]
        return jobs.setdefault(name, {})  # type: ignore[return-value]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at_utc"] = utc_now_iso()
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)


class SingleInstanceLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if self.path.exists():
            stale = True
            existing_pid = self._read_pid()
            if existing_pid and self._pid_alive(existing_pid):
                stale = False
            if stale:
                try:
                    self.path.unlink()
                except Exception:
                    pass

        payload = {
            "pid": os.getpid(),
            "acquired_at_utc": utc_now_iso(),
            "cwd": str(ROOT),
        }

        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(self.path), flags)
        except FileExistsError as exc:
            owner = self._read_pid()
            msg = f"Another scheduler instance is already running (pid={owner}). Lock: {self.path}"
            raise RuntimeError(msg) from exc

        try:
            os.write(fd, json.dumps(payload).encode("utf-8"))
        finally:
            os.close(fd)

        self.held = True

    def release(self) -> None:
        if not self.held:
            return
        try:
            if self.path.exists():
                self.path.unlink()
        finally:
            self.held = False

    def _read_pid(self) -> int | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        pid = payload.get("pid")
        try:
            return int(pid)
        except Exception:
            return None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError as exc:
            if exc.errno == errno.EPERM:
                return True
            return False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_hhmm(value: str) -> tuple[int, int]:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid time '{value}'. Use HH:MM.")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time '{value}'. Use HH:MM (24h).")
    return hour, minute


def combine_local(day: datetime, hhmm: str) -> datetime:
    hour, minute = parse_hhmm(hhmm)
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def resolve_timezone(name: str):
    if name.lower() in {"local", "system"}:
        return datetime.now().astimezone().tzinfo

    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {name}") from exc


def setup_logger(log_file: Path, verbose: bool) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("scheduler_08")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers = []
    logger.propagate = False

    fmt = logging.Formatter("[%(asctime)s] [08_scheduler] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=10, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def run_step(
    name: str,
    args: list[str],
    cfg: RuntimeConfig,
    logger: logging.Logger,
    heartbeat_cb: Callable[[], None] | None = None,
) -> StepResult:
    total_attempts = max(1, cfg.step_retries + 1)
    last_error: str | None = None
    heartbeat_every = 60
    active_cb = heartbeat_cb or _STEP_HEARTBEAT_CB

    for attempt in range(1, total_attempts + 1):
        logger.info("Step start [%s] attempt %s/%s -> %s", name, attempt, total_attempts, " ".join(args))
        try:
            # Poll so long steps (esp. build_features) keep the ops heartbeat fresh.
            with subprocess.Popen(args, cwd=str(ROOT)) as proc:
                deadline = time.monotonic() + max(1, int(cfg.step_timeout_seconds))
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        proc.kill()
                        try:
                            proc.wait(timeout=10)
                        except Exception:  # noqa: BLE001
                            pass
                        raise subprocess.TimeoutExpired(args, cfg.step_timeout_seconds)
                    try:
                        returncode = proc.wait(timeout=min(heartbeat_every, max(1.0, remaining)))
                        break
                    except subprocess.TimeoutExpired:
                        if active_cb is not None:
                            try:
                                active_cb()
                            except Exception:  # noqa: BLE001
                                logger.debug("Heartbeat callback failed during step [%s]", name, exc_info=True)
                if returncode == 0:
                    logger.info("Step done [%s]", name)
                    return StepResult(ok=True, attempts=attempt, error=None)
                last_error = f"exit_code={returncode}"
                logger.error("Step failed [%s]: %s", name, last_error)
        except subprocess.TimeoutExpired:
            last_error = f"timeout>{cfg.step_timeout_seconds}s"
            logger.error("Step failed [%s]: %s", name, last_error)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            logger.exception("Step failed [%s] with exception", name)

        if attempt < total_attempts:
            delay = cfg.step_retry_delay_seconds * (2 ** (attempt - 1))
            logger.warning("Retrying step [%s] in %ss", name, delay)
            time.sleep(delay)

    return StepResult(ok=False, attempts=total_attempts, error=last_error)


def is_weekly_day(now_local: datetime, weekday: int) -> bool:
    return now_local.weekday() == weekday


def morning_pipeline(cfg: RuntimeConfig, logger: logging.Logger, now_local: datetime) -> bool:
    steps: list[tuple[str, list[str]]] = [
        ("auto_settle_overnight", [sys.executable, "src/07_auto_settle.py", "--days-from", str(cfg.days_from)]),
        ("pull_data", [sys.executable, "src/01_data_pull.py"]),
        (
            "settle_historical",
            [sys.executable, "src/settle_historical.py", "--apply-bankroll", "--expire-days", "5"],
        ),
        ("apply_overnight_settlement", [sys.executable, "src/05_bankroll.py"]),
        ("build_features", [sys.executable, "src/02_features.py"]),
    ]

    weekly_today = is_weekly_day(now_local, cfg.weekly_day)

    if cfg.train_mode == "daily":
        steps.append(("train_model_daily", [sys.executable, "src/03_train.py"]))
    elif cfg.train_mode == "weekly":
        if weekly_today:
            steps.append(("train_model_weekly", [sys.executable, "src/03_train.py"]))
        else:
            logger.info("Skipping model training (train_mode=weekly, today=%s)", now_local.strftime("%a"))
    else:
        logger.info("Skipping model training (train_mode=never)")

    if cfg.backtest_mode == "daily":
        steps.append(("backtest_daily", [sys.executable, "src/06_backtest.py"]))
    elif cfg.backtest_mode == "weekly":
        if weekly_today:
            steps.append(("backtest_weekly", [sys.executable, "src/06_backtest.py"]))
        else:
            logger.info("Skipping backtest (backtest_mode=weekly, today=%s)", now_local.strftime("%a"))
    else:
        logger.info("Skipping backtest (backtest_mode=never)")

    steps.extend(
        [
            ("predict_value", [sys.executable, "src/04_predict_value.py"]),
            ("register_open_bets", [sys.executable, "src/05_bankroll.py"]),
        ]
    )

    # Weekly train/backtest must not block live predict when the slate is empty
    # or a non-critical eval step fails.
    # Historical settle scans master_matches. A failure must not skip predict.
    soft_fail_steps = {
        "train_model_weekly",
        "train_model_daily",
        "backtest_weekly",
        "backtest_daily",
        "settle_historical",
    }

    for step_name, cmd in steps:
        result = run_step(step_name, cmd, cfg, logger)
        if not result.ok:
            if step_name in soft_fail_steps:
                logger.error(
                    "Morning step [%s] failed (%s) — continuing so predict/register still run",
                    step_name,
                    result.error,
                )
                continue
            logger.error("Morning pipeline stopped after failed step [%s]", step_name)
            return False

    return True


def end_of_day_pipeline(cfg: RuntimeConfig, logger: logging.Logger, _now_local: datetime) -> bool:
    steps: list[tuple[str, list[str]]] = [
        ("auto_settle", [sys.executable, "src/07_auto_settle.py", "--days-from", str(cfg.days_from)]),
        (
            "settle_historical",
            [sys.executable, "src/settle_historical.py", "--apply-bankroll", "--expire-days", "5"],
        ),
        ("apply_settlement", [sys.executable, "src/05_bankroll.py"]),
    ]
    # Keep applying the 3-day Odds API scores if the historical scan fails.
    soft_fail_steps = {"settle_historical"}

    for step_name, cmd in steps:
        result = run_step(step_name, cmd, cfg, logger)
        if not result.ok:
            if step_name in soft_fail_steps:
                logger.error(
                    "EOD step [%s] failed (%s) — continuing so API settlements still apply",
                    step_name,
                    result.error,
                )
                continue
            logger.error("EOD pipeline stopped after failed step [%s]", step_name)
            return False

    return True


def latest_due_slot(now_local: datetime, hhmm: str) -> datetime:
    today_slot = combine_local(now_local, hhmm)
    if now_local >= today_slot:
        return today_slot
    return today_slot - timedelta(days=1)


def next_due_slot(now_local: datetime, hhmm: str) -> datetime:
    today_slot = combine_local(now_local, hhmm)
    if now_local < today_slot:
        return today_slot
    return today_slot + timedelta(days=1)


def should_run_slot(
    now_local: datetime,
    slot: datetime,
    grace_minutes: int,
    last_slot_key: str | None,
) -> bool:
    lag = now_local - slot
    if lag.total_seconds() < 0:
        return False
    if lag > timedelta(minutes=max(0, grace_minutes)):
        return False

    slot_key = slot.isoformat()
    return slot_key != last_slot_key


def write_heartbeat(
    path: Path,
    now_local: datetime,
    cfg: RuntimeConfig,
    state: SchedulerState,
    active_job: str | None,
) -> None:
    jobs = state.data.get("jobs", {})
    if not isinstance(jobs, dict):
        jobs = {}

    payload = {
        "version": 1,
        "updated_at_utc": utc_now_iso(),
        "pid": os.getpid(),
        "timezone": cfg.timezone_name,
        "local_time": now_local.isoformat(),
        "active_job": active_job,
        "next_run_local": {
            "morning": next_due_slot(now_local, cfg.morning_time).isoformat(),
            "eod": next_due_slot(now_local, cfg.eod_time).isoformat(),
        },
        "jobs": jobs,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def record_job_result(
    state: SchedulerState,
    job_name: str,
    slot: datetime,
    ok: bool,
    started_at_utc: str,
    duration_seconds: float,
    error: str | None,
) -> None:
    job_state = state.job(job_name)
    slot_key = slot.isoformat()
    job_state["last_slot_key"] = slot_key
    job_state["last_attempt_started_at_utc"] = started_at_utc
    job_state["last_attempt_finished_at_utc"] = utc_now_iso()
    job_state["last_status"] = "success" if ok else "failed"
    job_state["last_duration_seconds"] = round(duration_seconds, 3)
    job_state["last_error"] = error

    if ok:
        job_state["last_success_slot_key"] = slot_key


def format_bet_summary(todays_bets_path: Path) -> str:
    if not todays_bets_path.exists():
        return "Bets: file not found"

    try:
        with todays_bets_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return "Bets: could not read todays_bets.csv"

    if not rows:
        return "Bets: 0"

    lines = [f"Bets: {len(rows)}"]
    for row in rows[:5]:
        bet_on = str(row.get("bet_on", "")).strip() or "unknown"
        odds = str(row.get("odds", "")).strip() or "?"
        stake = str(row.get("stake", "")).strip() or "?"
        edge = str(row.get("edge_pct", "")).strip()
        edge_txt = f" edge={edge}%" if edge else ""
        lines.append(f"- {bet_on} @ {odds} stake={stake}{edge_txt}")

    if len(rows) > 5:
        lines.append(f"- ...and {len(rows) - 5} more")

    return "\n".join(lines)


def should_send_startup_notification(level: str) -> bool:
    return level == "jobs"


def should_send_job_notification(level: str, job_name: str, ok: bool) -> bool:
    if level == "off":
        return False

    if not ok:
        return True

    if level == "jobs":
        return True

    if level == "morning_digest":
        return job_name == "morning"

    return False


def send_startup_notification(
    notifier: TelegramNotifier,
    cfg: RuntimeConfig,
    host_name: str,
) -> None:
    if not notifier.enabled:
        return
    if not should_send_startup_notification(cfg.telegram_notify_level):
        return

    message = (
        f"Moneyball scheduler started on {host_name}\n"
        f"Timezone: {cfg.timezone_name}\n"
        f"Morning: {cfg.morning_time}\n"
        f"EOD: {cfg.eod_time}\n"
        f"Train mode: {cfg.train_mode}\n"
        f"Backtest mode: {cfg.backtest_mode}"
    )
    notifier.send(message)


def send_job_notification(
    notifier: TelegramNotifier,
    cfg: RuntimeConfig,
    host_name: str,
    job_name: str,
    slot: datetime,
    ok: bool,
    duration_seconds: float,
    error: str | None,
) -> None:
    if not notifier.enabled:
        return
    if not should_send_job_notification(cfg.telegram_notify_level, job_name, ok):
        return

    status = "SUCCESS" if ok else "FAILED"
    message = (
        f"[{host_name}] {job_name} {status}\n"
        f"Slot: {slot.strftime('%Y-%m-%d %H:%M')} {cfg.timezone_name}\n"
        f"Duration: {duration_seconds:.1f}s"
    )

    if error:
        message += f"\nError: {error}"

    if ok and job_name == "morning":
        message += f"\n{format_bet_summary(settings.todays_bets_path)}"

    notifier.send(message)


def send_prediction_feedback_notifications(
    notifier: TelegramNotifier,
    cfg: RuntimeConfig,
    state: SchedulerState,
    now_local: datetime,
) -> None:
    if not notifier.enabled or cfg.telegram_notify_level == "off":
        return

    feedback_state = state.data.setdefault("prediction_feedback", {})
    if not isinstance(feedback_state, dict):
        feedback_state = {}
        state.data["prediction_feedback"] = feedback_state

    periods: list[tuple[str, str]] = []
    iso_year, iso_week, _ = now_local.isocalendar()
    weekly_key = f"{iso_year}-W{iso_week:02d}"
    if now_local.weekday() == cfg.weekly_day and feedback_state.get("weekly_key") != weekly_key:
        periods.append(("weekly", weekly_key))

    monthly_key = now_local.strftime("%Y-%m")
    if feedback_state.get("monthly_key") != monthly_key:
        periods.append(("monthly", monthly_key))

    changed = False
    for period, key in periods:
        message = format_prediction_feedback(period)
        if not message:
            continue
        if notifier.send(message):
            feedback_state[f"{period}_key"] = key
            feedback_state[f"{period}_sent_at_utc"] = utc_now_iso()
            changed = True

    if changed:
        state.save()


def run_job(
    name: str,
    slot: datetime,
    fn: Callable[[RuntimeConfig, logging.Logger, datetime], bool],
    cfg: RuntimeConfig,
    logger: logging.Logger,
    state: SchedulerState,
    now_local: datetime,
    notifier: TelegramNotifier,
    host_name: str,
) -> None:
    started_at_utc = utc_now_iso()
    start_monotonic = time.monotonic()
    logger.info("Job start [%s] | slot=%s", name, slot.isoformat())

    ok = False
    error: str | None = None
    try:
        ok = fn(cfg, logger, now_local)
        if not ok:
            error = "pipeline_failed"
    except Exception as exc:  # noqa: BLE001
        ok = False
        error = str(exc)
        logger.exception("Job crashed [%s]", name)

    duration = time.monotonic() - start_monotonic
    record_job_result(
        state=state,
        job_name=name,
        slot=slot,
        ok=ok,
        started_at_utc=started_at_utc,
        duration_seconds=duration,
        error=error,
    )
    state.save()

    if ok:
        logger.info("Job success [%s] duration=%.1fs", name, duration)
    else:
        logger.error("Job failed [%s] duration=%.1fs error=%s", name, duration, error)

    send_job_notification(
        notifier=notifier,
        cfg=cfg,
        host_name=host_name,
        job_name=name,
        slot=slot,
        ok=ok,
        duration_seconds=duration,
        error=error,
    )

    if ok and name == "eod":
        send_prediction_feedback_notifications(
            notifier=notifier,
            cfg=cfg,
            state=state,
            now_local=now_local,
        )


def run_once(
    mode: str,
    cfg: RuntimeConfig,
    logger: logging.Logger,
    tz,
    notifier: TelegramNotifier,
) -> None:
    """Run pipeline(s) immediately and persist job results for healthcheck."""
    now_local = datetime.now(tz)
    state = SchedulerState(cfg.state_file)
    host_name = socket.gethostname()

    def _run(name: str, fn: Callable[[RuntimeConfig, logging.Logger, datetime], bool]) -> bool:
        # Mirror scheduled runs so heartbeat last_status updates for ops healthchecks.
        run_job(
            name=name,
            slot=now_local.replace(second=0, microsecond=0),
            fn=fn,
            cfg=cfg,
            logger=logger,
            state=state,
            now_local=now_local,
            notifier=notifier,
            host_name=host_name,
        )
        write_heartbeat(cfg.heartbeat_file, now_local, cfg, state, active_job=None)
        job = state.data.get("jobs", {}).get(name, {})
        return str(job.get("last_status") or "") == "success"

    if mode == "morning":
        if not _run("morning", morning_pipeline):
            raise RuntimeError("Morning run_once failed")
        return
    if mode == "eod":
        if not _run("eod", end_of_day_pipeline):
            raise RuntimeError("EOD run_once failed")
        return

    ok_morning = _run("morning", morning_pipeline)
    ok_eod = _run("eod", end_of_day_pipeline)
    if not (ok_morning and ok_eod):
        raise RuntimeError("Run-once 'both' failed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resilient 24/7 scheduler for morning betting + EOD settlement")
    parser.add_argument("--morning-time", default=settings.morning_run_time, help="Local HH:MM")
    parser.add_argument("--eod-time", default=settings.eod_settle_time, help="Local HH:MM")
    parser.add_argument("--days-from", type=int, default=settings.settle_days_from, help="Score history window for auto-settle")
    parser.add_argument("--timezone", default=settings.scheduler_timezone, help="IANA timezone (e.g., Europe/Helsinki) or local")
    parser.add_argument("--poll-seconds", type=int, default=settings.scheduler_poll_seconds)
    parser.add_argument("--grace-minutes", type=int, default=settings.scheduler_grace_minutes)
    parser.add_argument("--step-timeout-seconds", type=int, default=settings.scheduler_step_timeout_seconds)
    parser.add_argument("--step-retries", type=int, default=settings.scheduler_step_retries)
    parser.add_argument("--step-retry-delay-seconds", type=int, default=settings.scheduler_step_retry_delay_seconds)
    parser.add_argument("--train-mode", choices=["daily", "weekly", "never"], default=settings.scheduler_train_mode)
    parser.add_argument("--backtest-mode", choices=["daily", "weekly", "never"], default=settings.scheduler_backtest_mode)
    parser.add_argument("--weekly-day", choices=list(WEEKDAY_MAP.keys()), default=settings.weekly_model_day)
    parser.add_argument("--state-file", default=str(settings.logs_dir / "scheduler_state.json"))
    parser.add_argument("--heartbeat-file", default=str(settings.logs_dir / "scheduler_heartbeat.json"))
    parser.add_argument("--lock-file", default=str(settings.logs_dir / "scheduler.lock"))
    parser.add_argument("--log-file", default=str(settings.logs_dir / "scheduler.log"))
    parser.add_argument("--telegram-notify-level", choices=sorted(TELEGRAM_LEVELS), default=settings.telegram_notify_level)
    parser.add_argument("--run-once", choices=["morning", "eod", "both"], default=None)
    parser.add_argument("--skip-backtest", action="store_true", help="Legacy flag: equivalent to --backtest-mode never")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    tz = resolve_timezone(args.timezone)
    timezone_name = args.timezone if args.timezone.lower() not in {"local", "system"} else str(tz)

    parse_hhmm(args.morning_time)
    parse_hhmm(args.eod_time)

    notify_level = (args.telegram_notify_level or "off").strip().lower()
    if notify_level not in TELEGRAM_LEVELS:
        notify_level = "failures"

    backtest_mode = "never" if args.skip_backtest else args.backtest_mode

    cfg = RuntimeConfig(
        morning_time=args.morning_time,
        eod_time=args.eod_time,
        days_from=max(1, int(args.days_from)),
        timezone_name=timezone_name,
        poll_seconds=max(5, int(args.poll_seconds)),
        grace_minutes=max(0, int(args.grace_minutes)),
        step_timeout_seconds=max(60, int(args.step_timeout_seconds)),
        step_retries=max(0, int(args.step_retries)),
        step_retry_delay_seconds=max(1, int(args.step_retry_delay_seconds)),
        train_mode=args.train_mode,
        backtest_mode=backtest_mode,
        weekly_day=WEEKDAY_MAP[args.weekly_day],
        state_file=Path(args.state_file),
        heartbeat_file=Path(args.heartbeat_file),
        lock_file=Path(args.lock_file),
        telegram_notify_level=notify_level,
    )

    logger = setup_logger(Path(args.log_file), verbose=args.verbose)

    notifier = TelegramNotifier(
        TelegramConfig(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            message_thread_id=settings.telegram_message_thread_id,
        ),
        logger,
    )

    if cfg.telegram_notify_level != "off" and not notifier.enabled:
        logger.warning("Telegram notify level is '%s' but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not configured", cfg.telegram_notify_level)

    if args.run_once:
        logger.info("Running once mode=%s", args.run_once)
        run_once(args.run_once, cfg, logger, tz, notifier)
        return

    lock = SingleInstanceLock(cfg.lock_file)
    lock.acquire()
    atexit.register(lock.release)

    state = SchedulerState(cfg.state_file)
    state.data["last_startup_utc"] = utc_now_iso()
    state.save()

    host_name = socket.gethostname()

    logger.info(
        "Scheduler started | tz=%s | morning=%s | eod=%s | train_mode=%s | backtest_mode=%s | weekly_day=%s | telegram=%s",
        cfg.timezone_name,
        cfg.morning_time,
        cfg.eod_time,
        cfg.train_mode,
        cfg.backtest_mode,
        args.weekly_day,
        cfg.telegram_notify_level,
    )
    send_startup_notification(notifier, cfg, host_name)

    job_defs: dict[str, tuple[str, Callable[[RuntimeConfig, logging.Logger, datetime], bool]]] = {
        "morning": (cfg.morning_time, morning_pipeline),
        "eod": (cfg.eod_time, end_of_day_pipeline),
    }

    active_job: str | None = None

    try:
        while True:
            now_local = datetime.now(tz)

            due_jobs: list[tuple[datetime, str, Callable[[RuntimeConfig, logging.Logger, datetime], bool]]] = []
            for job_name, (hhmm, fn) in job_defs.items():
                slot = latest_due_slot(now_local, hhmm)
                job_state = state.job(job_name)
                last_slot_key = str(job_state.get("last_slot_key")) if job_state.get("last_slot_key") is not None else None
                if should_run_slot(now_local, slot, cfg.grace_minutes, last_slot_key):
                    due_jobs.append((slot, job_name, fn))

            due_jobs.sort(key=lambda item: item[0])

            for slot, job_name, fn in due_jobs:
                active_job = job_name
                write_heartbeat(cfg.heartbeat_file, now_local, cfg, state, active_job)

                def _hb(job=job_name) -> None:
                    write_heartbeat(
                        cfg.heartbeat_file,
                        datetime.now(tz),
                        cfg,
                        state,
                        active_job=job,
                    )

                _set_step_heartbeat_cb(_hb)
                try:
                    run_job(job_name, slot, fn, cfg, logger, state, now_local, notifier, host_name)
                finally:
                    _set_step_heartbeat_cb(None)
                active_job = None

            write_heartbeat(cfg.heartbeat_file, now_local, cfg, state, active_job)
            time.sleep(cfg.poll_seconds)

    except KeyboardInterrupt:
        logger.info("Scheduler interrupted by user")
    finally:
        write_heartbeat(cfg.heartbeat_file, datetime.now(tz), cfg, state, active_job)
        lock.release()


if __name__ == "__main__":
    main()

