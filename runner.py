import time
import subprocess
import sys
from datetime import datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except Exception:
    ZoneInfo = None

# ============================
# Schedule settings (UK time)
# ============================
TZ_NAME = "Europe/London"
START_DOW = 6          # Sunday (Mon=0 ... Sun=6)
START_HOUR = 23
START_MINUTE = 0

END_DOW = 4            # Friday
END_HOUR = 22
END_MINUTE = 0

# ============================
# Runner settings
# ============================
INTERVAL_SECONDS = 60 * 15  # 15 minutes
RETRIES_PER_STEP = 2
RETRY_SLEEP_SECONDS = 10
BOUNDARY_PAD_SECONDS = 2.0  # small pad after candle close


def _tz():
    if ZoneInfo is None:
        # Fallback: UTC (not ideal). Strongly recommend Python 3.9+ so ZoneInfo works.
        return timezone.utc
    return ZoneInfo(TZ_NAME)


def now_uk() -> datetime:
    return datetime.now(tz=_tz())


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def in_run_window(dt_uk: datetime) -> bool:
    """
    True if dt_uk is within [Sunday 23:00, Friday 22:00) UK time.
    """
    dow = dt_uk.weekday()  # Mon=0 ... Sun=6

    # Before Sunday => not possible; weekday() always 0..6 within a week.
    # We treat window spanning across the week from Sunday 23:00 to Friday 22:00.

    # Saturday: always closed
    if dow == 5:
        return False

    # Sunday: open at 23:00
    if dow == 6:
        if (dt_uk.hour, dt_uk.minute) >= (START_HOUR, START_MINUTE):
            return True
        return False

    # Monday..Thursday: always open
    if dow in (0, 1, 2, 3):
        return True

    # Friday: close at 22:00
    if dow == 4:
        if (dt_uk.hour, dt_uk.minute) < (END_HOUR, END_MINUTE):
            return True
        return False

    return False


def next_window_open(dt_uk: datetime) -> datetime:
    """
    Returns the next UK datetime when the run window opens.
    """
    dow = dt_uk.weekday()

    # If it's Sunday before 23:00 -> today at 23:00
    if dow == 6 and (dt_uk.hour, dt_uk.minute) < (START_HOUR, START_MINUTE):
        return dt_uk.replace(hour=START_HOUR, minute=START_MINUTE, second=0, microsecond=0)

    # If it's Saturday -> next day Sunday 23:00
    if dow == 5:
        # Move to Sunday
        days_ahead = (6 - dow) % 7  # 1
        base = (dt_uk + timedelta(days=days_ahead)).replace(hour=0, minute=0, second=0, microsecond=0)
        return base.replace(hour=START_HOUR, minute=START_MINUTE)

    # If it's Friday at/after close -> next Sunday 23:00
    if dow == 4 and (dt_uk.hour, dt_uk.minute) >= (END_HOUR, END_MINUTE):
        # Next Sunday
        days_ahead = (6 - dow) % 7  # 2
        base = (dt_uk + timedelta(days=days_ahead)).replace(hour=0, minute=0, second=0, microsecond=0)
        return base.replace(hour=START_HOUR, minute=START_MINUTE)

    # If it's Sunday after 23:00, or Mon-Thu, it’s already open
    return dt_uk


def seconds_to_next_m15_boundary_utc() -> float:
    """
    Sleep until the next M15 boundary in UTC (00/15/30/45), plus a small pad.
    """
    now = now_utc()
    # seconds since hour
    sec = now.minute * 60 + now.second + now.microsecond / 1e6
    boundary = INTERVAL_SECONDS
    next_tick = ((int(sec) // boundary) + 1) * boundary
    wait = next_tick - sec
    return max(1.0, float(wait) + BOUNDARY_PAD_SECONDS)


def run_step(cmd: str, retries: int = RETRIES_PER_STEP) -> bool:
    """
    Run a shell command. Retry a few times on non-zero exit codes.
    """
    for attempt in range(1, retries + 2):  # retries=2 -> attempts 1..3
        print(f"\n[{now_uk().isoformat()} UK] Running (attempt {attempt}): {cmd}")
        result = subprocess.run(cmd, shell=True)
        if result.returncode == 0:
            return True

        print(f"[ERROR] Exit code {result.returncode}: {cmd}")
        if attempt <= retries:
            print(f"[WARN] Retrying in {RETRY_SLEEP_SECONDS}s...")
            time.sleep(RETRY_SLEEP_SECONDS)

    return False


def run_pipeline() -> None:
    """
    One full cycle: download -> features -> online update -> signals -> ledger update.
    """
    py = sys.executable  # ensures venv python
    steps = [
        f'"{py}" download_bars.py',
        f'"{py}" build_features.py',
        f'"{py}" online_update.py',
        f'"{py}" signal_engine.py',
        f'"{py}" paper_ledger.py',
    ]

    for cmd in steps:
        ok = run_step(cmd)
        if not ok:
            print(f"[WARN] Pipeline aborted this cycle due to failure: {cmd}")
            return


if __name__ == "__main__":
    print("=== Runner Started ===")
    print(f"UK now:  {now_uk().isoformat()} ({TZ_NAME})")
    print(f"UTC now: {now_utc().isoformat()}")
    print(f"Window:  Sun {START_HOUR:02d}:{START_MINUTE:02d} -> Fri {END_HOUR:02d}:{END_MINUTE:02d} (UK time)")
    print(f"Interval: {INTERVAL_SECONDS}s aligned to M15 boundaries (UTC)")
    print(f"Retries per step: {RETRIES_PER_STEP}")

    while True:
        try:
            uk = now_uk()

            if not in_run_window(uk):
                nxt = next_window_open(uk)
                # If next_window_open returns current time (already open), avoid zero sleep loops
                if nxt <= uk:
                    sleep_s = 60.0
                else:
                    sleep_s = (nxt - uk).total_seconds()

                print(f"\n[{uk.isoformat()} UK] Outside run window. Sleeping until {nxt.isoformat()} UK ({sleep_s/3600:.2f}h)\n")
                time.sleep(max(5.0, sleep_s))
                continue

            # In window: run one cycle, then sleep until next M15 boundary
            run_pipeline()

        except Exception as e:
            print(f"[FATAL] Unexpected error in cycle: {e}")

        sleep_s = seconds_to_next_m15_boundary_utc()
        uk_wake = now_uk() + timedelta(seconds=sleep_s)
        print(f"\nSleeping {sleep_s:.1f}s until ~{uk_wake.isoformat()} UK ...\n")
        time.sleep(sleep_s)
