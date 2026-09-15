from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


def parse_iso_utc(value: str) -> datetime:
    normalized = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fail(message: str) -> int:
    print(f"UNHEALTHY: {message}")
    return 1


def ok(message: str) -> int:
    print(f"HEALTHY: {message}")
    return 0


def to_float(value: str, default: float) -> float:
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return float(default)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError as exc:
        if exc.errno == errno.EPERM:
            return True
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Healthcheck for moneyball scheduler heartbeat")
    parser.add_argument("--heartbeat-file", default="logs/scheduler_heartbeat.json")
    parser.add_argument("--max-age-seconds", type=int, default=900, help="Max allowed heartbeat age")
    parser.add_argument(
        "--active-job-max-age-seconds",
        type=int,
        default=7200,
        help="Max heartbeat age while scheduler reports an active_job (long features/train)",
    )
    parser.add_argument("--require-jobs", default="morning,eod", help="Comma-separated job keys to verify")
    parser.add_argument("--allow-last-failed", action="store_true", help="Allow last job status to be failed")
    parser.add_argument("--skip-pid-check", action="store_true", help="Skip scheduler PID liveness validation")
    parser.add_argument("--disk-path", default=os.getenv("MONITOR_DISK_PATH", "."), help="Path used for free disk check")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=to_float(os.getenv("MONITOR_MIN_FREE_GB", "2"), 2.0),
        help="Minimum required free disk space in GB",
    )
    parser.add_argument(
        "--min-free-pct",
        type=float,
        default=to_float(os.getenv("MONITOR_MIN_FREE_PCT", "10"), 10.0),
        help="Minimum required free disk space in percent",
    )
    parser.add_argument("--skip-disk-check", action="store_true", help="Skip disk capacity validation")
    args = parser.parse_args()

    heartbeat_path = Path(args.heartbeat_file)
    if not heartbeat_path.exists():
        return fail(f"heartbeat file missing: {heartbeat_path}")

    try:
        payload = json.loads(heartbeat_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return fail(f"heartbeat is not valid JSON: {exc}")

    if not isinstance(payload, dict):
        return fail("heartbeat root is not an object")

    updated_at = str(payload.get("updated_at_utc", "")).strip()
    if not updated_at:
        return fail("heartbeat missing updated_at_utc")

    try:
        updated_dt = parse_iso_utc(updated_at)
    except Exception as exc:  # noqa: BLE001
        return fail(f"invalid updated_at_utc: {exc}")

    now = datetime.now(timezone.utc)
    age_seconds = (now - updated_dt).total_seconds()
    if age_seconds < 0:
        age_seconds = 0

    active_job = str(payload.get("active_job") or "").strip()
    max_age = max(1, int(args.max_age_seconds))
    if active_job:
        max_age = max(max_age, max(1, int(args.active_job_max_age_seconds)))

    if age_seconds > max_age:
        suffix = f" active_job={active_job}" if active_job else ""
        return fail(f"heartbeat stale ({int(age_seconds)}s old){suffix}")

    jobs = payload.get("jobs", {})
    if not isinstance(jobs, dict):
        return fail("heartbeat jobs field is not an object")

    required_jobs = [j.strip() for j in str(args.require_jobs).split(",") if j.strip()]
    for job_name in required_jobs:
        job = jobs.get(job_name)
        if not isinstance(job, dict):
            return fail(f"missing job section: {job_name}")

        status = str(job.get("last_status", "")).strip().lower()
        if not status:
            return fail(f"missing last_status for job: {job_name}")
        if status == "failed" and not args.allow_last_failed:
            error = str(job.get("last_error", "")).strip()
            suffix = f" | error={error}" if error else ""
            return fail(f"last status is failed for job: {job_name}{suffix}")

    host_pid = payload.get("pid")
    if not args.skip_pid_check:
        try:
            pid = int(host_pid)
        except Exception:  # noqa: BLE001
            return fail("heartbeat missing valid pid")
        if not pid_alive(pid):
            return fail(f"scheduler pid is not alive: {pid}")

    free_gb = None
    free_pct = None
    if not args.skip_disk_check:
        disk_path = Path(args.disk_path).expanduser()
        if not disk_path.exists():
            return fail(f"disk path does not exist: {disk_path}")

        usage = shutil.disk_usage(disk_path)
        free_gb = usage.free / (1024**3)
        free_pct = (usage.free / usage.total * 100.0) if usage.total > 0 else 0.0
        if free_gb < max(0.0, float(args.min_free_gb)):
            return fail(f"low disk free space: {free_gb:.2f}GB < {float(args.min_free_gb):.2f}GB")
        if free_pct < max(0.0, float(args.min_free_pct)):
            return fail(f"low disk free space: {free_pct:.2f}% < {float(args.min_free_pct):.2f}%")

    summary = f"heartbeat age={int(age_seconds)}s"
    if host_pid is not None:
        summary += f" | pid={host_pid}"
    if free_gb is not None and free_pct is not None:
        summary += f" | disk_free={free_gb:.2f}GB ({free_pct:.2f}%)"

    return ok(summary)


if __name__ == "__main__":
    raise SystemExit(main())

