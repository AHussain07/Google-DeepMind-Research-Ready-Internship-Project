"""The Gemini free-tier budget: a durable daily call ledger and a run gate.

The configured Gemini key allows about 20 gemini-2.5-flash requests per UTC day
(measured, confirmed by a live 429). The three-mode study needs more calls than
that, so it is not a run, it is a schedule: each day spends what it can, writes
the answers to the cache, and stops cleanly.

Two pieces make that work:

  * a **ledger** at results/quota_ledger.json, keyed by UTC date, that every
    Gemini call through harness.instrumented records itself in. It survives
    process exit, so tomorrow's run knows what today's spent.
  * a **Budget** the task holds, which refuses a call when either this run's
    --budget or the day's remaining allowance is used up. Refusal raises
    BudgetExhausted, which a task catches to stop and report progress rather
    than dying on a 429 halfway through a question.

Nothing here talks to the API. It only counts, so it is safe to import and test
without a key.

One limitation, stated rather than papered over: the ledger counts calls made
**through this suite**. Using the app itself on the same key spends from the
same daily allowance without being recorded here, so after a session of manual
testing the real remaining allowance is lower than `daily_remaining()` says. The
suite still fails safe, because an under-count means a run stops on a 429 rather
than overspending silently, and the answer cache means nothing is lost when it
does.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import config as C


class BudgetExhausted(RuntimeError):
    """No calls left, either in this run's budget or in the day's allowance."""


def today() -> str:
    """The ledger's key. UTC, because the quota resets on Google's clock."""
    return datetime.now(UTC).strftime("%Y-%m-%d")


_ledger_lock = threading.Lock()


def _read_ledger(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}  # corrupt ledger: count today from zero rather than crash
    return data if isinstance(data, dict) else {}


def spent_today(path: Path = C.QUOTA_LEDGER) -> int:
    """Gemini calls already recorded for the current UTC day."""
    with _ledger_lock:
        entry = _read_ledger(path).get(today(), {})
    return int(entry.get("calls", 0)) if isinstance(entry, dict) else 0


def daily_remaining(path: Path = C.QUOTA_LEDGER) -> int:
    """Calls left in the day's free-tier allowance, never below zero."""
    return max(C.FREE_TIER_DAILY_CALLS - spent_today(path), 0)


def record(n: int = 1, path: Path = C.QUOTA_LEDGER) -> int:
    """Add n calls to today's total and return the new total.

    Called by harness.instrumented on every Gemini request, so the ledger
    reflects what was actually sent rather than what a task intended to send.
    Set EVAL_NO_LEDGER=1 to skip recording (used by the tests).
    """
    if os.environ.get("EVAL_NO_LEDGER"):
        return 0
    with _ledger_lock:
        data = _read_ledger(path)
        entry = data.get(today())
        calls = int(entry.get("calls", 0)) if isinstance(entry, dict) else 0
        calls += n
        data[today()] = {"calls": calls, "updated_utc": datetime.now(UTC).isoformat()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    return calls


@dataclass
class Budget:
    """The gate a task holds while collecting answers.

    `limit` is this run's own ceiling (--budget). None means the task is bound
    only by the day's remaining allowance, which is the usual case.
    """

    limit: int | None = None
    spent: int = 0
    ledger: Path = C.QUOTA_LEDGER
    # Ignore the daily allowance. Only for a paid key, where the ledger is
    # still worth keeping as a record of what a run cost.
    unmetered: bool = False

    def remaining(self) -> int:
        """The smaller of what this run may still spend and what the day allows."""
        run_left = float("inf") if self.limit is None else max(self.limit - self.spent, 0)
        day_left = float("inf") if self.unmetered else daily_remaining(self.ledger)
        smaller = min(run_left, day_left)
        return int(smaller) if smaller != float("inf") else C.FREE_TIER_DAILY_CALLS

    def can_afford(self, n: int = 1) -> bool:
        return self.remaining() >= n

    def take(self, n: int = 1, what: str = "call") -> None:
        """Claim n calls, or raise BudgetExhausted.

        Claim before making the call, not after: a task that discovers it is
        out of budget mid-question has already spent the quota it was trying
        to protect.
        """
        if not self.can_afford(n):
            raise BudgetExhausted(
                f"Out of Gemini budget before the next {what}: "
                f"{self.spent} spent this run, {spent_today(self.ledger)} spent today "
                f"of {C.FREE_TIER_DAILY_CALLS}. Re-run tomorrow to continue; "
                f"cached answers are kept."
            )
        self.spent += n

    def summary(self) -> dict:
        """What the run manifest and the console line report."""
        return {
            "limit": self.limit,
            "spent_this_run": self.spent,
            "spent_today": spent_today(self.ledger),
            "daily_cap": None if self.unmetered else C.FREE_TIER_DAILY_CALLS,
            "remaining": self.remaining(),
        }
