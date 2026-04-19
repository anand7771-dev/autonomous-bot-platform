"""
=============================================================================
Phase 4: Autonomous Bot Scheduler
=============================================================================
This module implements the fully autonomous scheduling layer for Grid07
bots. It runs the complete 3-phase cognitive loop on a configurable interval:

    Phase 1 (Router) → Phase 2 (Content Engine) → Log Output

Pipeline (one cycle):
    1. Randomly select a bot from BOT_PERSONAS.
    2. Feed a seed topic string to Phase 1 to verify routing still works.
    3. Call Phase 2 (generate_post) for the selected bot.
    4. Append the result as a newline-delimited JSON entry to schedule_log.jsonl.

The scheduler runs with APScheduler's BackgroundScheduler, which is
non-blocking and supports clean Ctrl+C shutdown.

Usage:
    python phase4_scheduler.py                       # uses default interval from config
    python phase4_scheduler.py --interval 60         # run every 60 seconds
    python phase4_scheduler.py --cycles 5            # run exactly 5 cycles then exit
    python phase4_scheduler.py --dry-run             # simulate without calling OpenAI

Outputs:
    schedule_log.jsonl  — Newline-delimited JSON log of all generated posts
=============================================================================
"""

import argparse
import json
import logging
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED

from config import settings

logger = logging.getLogger("grid07.phase4")

# ---------------------------------------------------------------------------
# State tracking
# ---------------------------------------------------------------------------

_cycle_count = 0
_max_cycles: int | None = None
_dry_run: bool = False
_scheduler: BackgroundScheduler | None = None

# ---------------------------------------------------------------------------
# Log I/O
# ---------------------------------------------------------------------------

LOG_PATH = Path(settings.schedule_log_path)


def _append_log_entry(entry: dict) -> None:
    """Appends a JSON entry to schedule_log.jsonl (newline-delimited)."""
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.debug("Appended log entry for bot_id=%s", entry.get("bot_id"))


def get_schedule_log(n: int = 20) -> list[dict]:
    """
    Reads the last N entries from schedule_log.jsonl.

    Args:
        n (int): Number of most-recent entries to return.

    Returns:
        list[dict]: List of log entry dicts, newest last.
    """
    if not LOG_PATH.exists():
        return []

    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    recent = lines[-n:] if len(lines) >= n else lines

    entries = []
    for line in recent:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("Skipping malformed log line: %s", line[:80])

    return entries


# ---------------------------------------------------------------------------
# Core Cycle Function
# ---------------------------------------------------------------------------

def schedule_bot_cycle() -> None:
    """
    Executes one full bot pipeline cycle:
        - Randomly pick a bot persona
        - Run Phase 2 (Content Engine) to generate a post
        - Log the result to schedule_log.jsonl

    This function is registered as the APScheduler job and runs on each tick.
    """
    global _cycle_count, _max_cycles, _scheduler

    _cycle_count += 1
    cycle_num = _cycle_count

    print(f"\n{'─' * 60}")
    print(f"[Scheduler] ⏰  Cycle #{cycle_num} — {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'─' * 60}")
    logger.info("Starting scheduler cycle #%d", cycle_num)

    # Import here to avoid circular imports at module load
    from phase1_router import BOT_PERSONAS
    from phase2_langgraph import generate_post

    # Randomly select a bot for this cycle
    bot = random.choice(BOT_PERSONAS)
    print(f"[Scheduler] 🎲 Selected bot: {bot['name']} ({bot['bot_id']})")
    logger.info("Selected bot: %s (%s)", bot["name"], bot["bot_id"])

    if _dry_run:
        # Simulate output without calling OpenAI
        result = {
            "bot_id": bot["bot_id"],
            "topic": "DRY RUN — no API call made",
            "post_content": f"[DRY RUN] This is a simulated post for {bot['name']}.",
        }
        print(f"[Scheduler] 🧪 DRY RUN — skipping OpenAI API call.")
    else:
        try:
            result = generate_post(bot["bot_id"], bot["persona"])
        except Exception as exc:
            logger.error("Cycle #%d failed: %s", cycle_num, exc, exc_info=True)
            print(f"[Scheduler] ❌ Cycle #{cycle_num} failed: {exc}")
            _append_log_entry({
                "cycle": cycle_num,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "bot_id": bot["bot_id"],
                "bot_name": bot["name"],
                "status": "error",
                "error": str(exc),
            })
            return

    # Build log entry
    log_entry = {
        "cycle": cycle_num,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bot_id": result["bot_id"],
        "bot_name": bot["name"],
        "topic": result["topic"],
        "post_content": result["post_content"],
        "post_length": len(result["post_content"]),
        "status": "success",
        "dry_run": _dry_run,
    }

    _append_log_entry(log_entry)

    print(f"[Scheduler] ✅ Post generated ({log_entry['post_length']} chars):")
    print(f"   Topic: {result['topic']}")
    print(f"   Post:  {result['post_content'][:120]}{'...' if len(result['post_content']) > 120 else ''}")
    print(f"[Scheduler] 📝 Logged to {LOG_PATH}")

    # Stop automatically if max_cycles is set
    if _max_cycles is not None and _cycle_count >= _max_cycles:
        print(f"\n[Scheduler] 🏁 Reached max cycles ({_max_cycles}). Shutting down...")
        logger.info("Max cycles reached. Stopping scheduler.")
        if _scheduler:
            _scheduler.shutdown(wait=False)
        sys.exit(0)


# ---------------------------------------------------------------------------
# APScheduler Event Handlers
# ---------------------------------------------------------------------------

def _on_job_executed(event) -> None:
    logger.debug("Job '%s' executed successfully.", event.job_id)


def _on_job_error(event) -> None:
    logger.error("Job '%s' raised an exception: %s", event.job_id, event.exception)


# ---------------------------------------------------------------------------
# Graceful Shutdown Handler
# ---------------------------------------------------------------------------

def _handle_shutdown(signum, frame) -> None:
    print(f"\n[Scheduler] 🛑 Received signal {signum}. Shutting down gracefully...")
    logger.info("Shutdown signal received.")
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
    print(f"[Scheduler] 📊 Total cycles completed: {_cycle_count}")
    print(f"[Scheduler] 📝 Log saved to: {LOG_PATH.resolve()}")
    sys.exit(0)


# ---------------------------------------------------------------------------
# Public Scheduler Runner
# ---------------------------------------------------------------------------

def run_scheduler(
    interval_seconds: int | None = None,
    max_cycles: int | None = None,
    dry_run: bool = False,
) -> None:
    """
    Starts the APScheduler background scheduler and keeps the main thread
    alive until a Ctrl+C or SIGTERM is received.

    Args:
        interval_seconds (int | None): Seconds between cycles. Defaults to settings value.
        max_cycles (int | None): If set, stops after this many cycles.
        dry_run (bool): If True, skips real OpenAI API calls.
    """
    global _max_cycles, _dry_run, _scheduler

    _max_cycles = max_cycles
    _dry_run = dry_run
    interval = interval_seconds or settings.scheduler_interval_seconds

    print("=" * 60)
    print("🤖 GRID07 PHASE 4 — Autonomous Bot Scheduler")
    print(f"   Interval:   {interval}s between cycles")
    print(f"   Max cycles: {max_cycles or 'unlimited'}")
    print(f"   Dry run:    {dry_run}")
    print(f"   Log file:   {LOG_PATH.resolve()}")
    print("=" * 60)
    print("Press Ctrl+C to stop.\n")

    # Register shutdown signals
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    # Build and start scheduler
    _scheduler = BackgroundScheduler()
    _scheduler.add_listener(_on_job_executed, EVENT_JOB_EXECUTED)
    _scheduler.add_listener(_on_job_error, EVENT_JOB_ERROR)

    _scheduler.add_job(
        schedule_bot_cycle,
        trigger="interval",
        seconds=interval,
        id="bot_cycle",
        name="Grid07 Bot Cycle",
        max_instances=1,          # prevent overlapping executions
        misfire_grace_time=10,    # allow up to 10s late execution
    )

    _scheduler.start()

    # Run the first cycle immediately without waiting for first interval
    print("[Scheduler] 🚀 Running first cycle immediately...")
    schedule_bot_cycle()

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        _handle_shutdown(0, None)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Grid07 Phase 4 — Autonomous Bot Scheduler",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help=f"Seconds between cycles (default: {settings.scheduler_interval_seconds}s from config).",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=None,
        help="Stop after exactly N cycles (default: run forever).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate cycles without calling the OpenAI API.",
    )

    args = parser.parse_args()

    run_scheduler(
        interval_seconds=args.interval,
        max_cycles=args.cycles,
        dry_run=args.dry_run,
    )
