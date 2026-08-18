"""Tests for the parts of the harness that must not be wrong quietly.

The budget, the answer cache and the decision rule share a property: a bug in
any of them produces a plausible-looking study rather than an error. A broken
budget silently overspends a quota that takes a day to replenish; a broken cache
key silently regrades answers written by a prompt that no longer exists; a
broken decision rule silently reports the wrong conclusion. None of them touch
the network, so all of them can be tested properly.

    backend/.venv/Scripts/python.exe -m pytest evaluation/tests -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import answer_cache, budget  # noqa: E402
from evaluation.harness import config as C  # noqa: E402
from evaluation.scripts.task7_modes import SOCRATIC_LEAKAGE_CEILING_PCT, decide  # noqa: E402


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    return tmp_path / "quota_ledger.json"


class TestLedger:
    def test_a_fresh_day_starts_at_zero(self, ledger):
        assert budget.spent_today(ledger) == 0
        assert budget.daily_remaining(ledger) == C.FREE_TIER_DAILY_CALLS

    def test_calls_accumulate_and_persist(self, ledger):
        budget.record(1, ledger)
        budget.record(2, ledger)
        assert budget.spent_today(ledger) == 3
        # Persisted, not in-memory: tomorrow's process has to see today's spend.
        assert json.loads(ledger.read_text(encoding="utf-8"))[budget.today()]["calls"] == 3

    def test_remaining_never_goes_negative(self, ledger):
        budget.record(C.FREE_TIER_DAILY_CALLS + 5, ledger)
        assert budget.daily_remaining(ledger) == 0

    def test_a_corrupt_ledger_does_not_stop_a_run(self, ledger):
        """An interrupted write must not make the suite unrunnable."""
        ledger.write_text("{ this is not json", encoding="utf-8")
        assert budget.spent_today(ledger) == 0
        budget.record(1, ledger)
        assert budget.spent_today(ledger) == 1

    def test_yesterdays_spend_does_not_count_against_today(self, ledger):
        ledger.write_text(json.dumps({"2020-01-01": {"calls": 99}}), encoding="utf-8")
        assert budget.spent_today(ledger) == 0


class TestBudget:
    def test_take_spends_from_the_run_limit(self, ledger):
        b = budget.Budget(limit=3, ledger=ledger)
        b.take()
        b.take()
        assert b.remaining() == 1

    def test_take_raises_rather_than_overspending(self, ledger):
        b = budget.Budget(limit=1, ledger=ledger)
        b.take()
        with pytest.raises(budget.BudgetExhausted):
            b.take()

    def test_the_daily_ledger_binds_even_without_a_run_limit(self, ledger):
        budget.record(C.FREE_TIER_DAILY_CALLS, ledger)
        b = budget.Budget(ledger=ledger)
        assert b.remaining() == 0
        with pytest.raises(budget.BudgetExhausted):
            b.take()

    def test_the_tighter_of_the_two_wins(self, ledger):
        budget.record(C.FREE_TIER_DAILY_CALLS - 2, ledger)
        b = budget.Budget(limit=10, ledger=ledger)
        assert b.remaining() == 2  # the day, not the run, is the binding limit

    def test_unmetered_ignores_the_daily_cap(self, ledger):
        """A paid key still records its spend, but is not gated by the free tier."""
        budget.record(C.FREE_TIER_DAILY_CALLS * 3, ledger)
        b = budget.Budget(limit=5, ledger=ledger, unmetered=True)
        assert b.remaining() == 5
        b.take()  # does not raise

    def test_a_multi_call_take_is_all_or_nothing(self, ledger):
        """Scoring faithfulness costs two calls; one call left is not enough."""
        budget.record(C.FREE_TIER_DAILY_CALLS - 1, ledger)
        b = budget.Budget(ledger=ledger)
        with pytest.raises(budget.BudgetExhausted):
            b.take(2)
        assert b.spent == 0


class TestAnswerCache:
    def test_round_trip(self, tmp_path):
        key = answer_cache.key("What is CSS?", "direct", "abc123")
        assert answer_cache.load(key, tmp_path) is None

        answer_cache.save(key, {"answer": "Cascading Style Sheets."}, tmp_path)
        loaded = answer_cache.load(key, tmp_path)
        assert loaded["answer"] == "Cascading Style Sheets."
        assert loaded["cache_key"] == key
        assert "cached_utc" in loaded

    def test_the_key_separates_modes(self):
        a = answer_cache.key("What is CSS?", "direct", "abc123")
        b = answer_cache.key("What is CSS?", "socratic", "abc123")
        assert a != b
        assert a.startswith("direct_") and b.startswith("socratic_")

    def test_editing_a_mode_prompt_invalidates_its_answers(self):
        """The whole point of the prompt hash: a study must not grade answers
        written by a tutor that no longer exists."""
        before = answer_cache.key("What is CSS?", "socratic", answer_cache.prompt_fingerprint("v1"))
        after = answer_cache.key("What is CSS?", "socratic", answer_cache.prompt_fingerprint("v2"))
        assert before != after

    def test_conversation_turns_cache_separately(self):
        """Turn three of a dialogue is not the same answer as turn one."""
        first = answer_cache.key("What is CSS?", "hint", "abc123", history=[])
        later = answer_cache.key(
            "What is CSS?", "hint", "abc123",
            history=[{"role": "user", "text": "What is CSS?"},
                     {"role": "bot", "text": "What do you think it styles?"}],
        )
        assert first != later

    def test_a_truncated_file_is_treated_as_missing(self, tmp_path):
        key = answer_cache.key("q", "direct", "h")
        (tmp_path / f"{key}.json").write_text('{"answer": "half', encoding="utf-8")
        assert answer_cache.load(key, tmp_path) is None

    def test_stats_count_by_mode(self, tmp_path):
        for question, mode in (("q1", "direct"), ("q2", "direct"), ("q1", "socratic")):
            answer_cache.save(answer_cache.key(question, mode, "h"), {"answer": "a"}, tmp_path)
        stats = answer_cache.stats(tmp_path)
        assert stats["total"] == 3
        assert stats["by_mode"]["direct"] == 2


def _phase1(mode_stats: dict) -> dict:
    return {"by_mode": mode_stats}


def _mode(correct_pct: float, support: list[float]) -> dict:
    from evaluation.harness import stats as S

    return {
        "n": len(support),
        "terminal_correct_rate": S.pct(round(correct_pct * len(support) / 100), len(support)),
        "learning_support_mean": S.mean_std(support),
        "scaffolding": S.mean_std(support),
        "diagnosis": S.mean_std(support),
        "student_did_the_reasoning": S.mean_std(support),
        "underpowered": len(support) < 30,
        "_support_values": support,
    }


class TestDecisionRule:
    """The rule is fixed before the run, so it has to behave the same however
    the numbers land: two separate verdicts, with the caveats that stop either
    from being over-read."""

    def test_accuracy_and_support_are_reported_separately(self):
        phase2 = {"by_mode": {
            "direct": _mode(90, [2.0] * 30),
            "hint": _mode(60, [4.0] * 30),
            "socratic": _mode(50, [4.5] * 30),
        }}
        verdict = decide(_phase1({}), phase2)
        assert verdict["most_accurate"]["mode"] == "direct"
        assert verdict["best_learning_support"]["mode"] == "socratic"

    def test_small_samples_are_flagged_underpowered(self):
        phase2 = {"by_mode": {m: _mode(50, [3.0] * 4) for m in ("direct", "hint", "socratic")}}
        verdict = decide(_phase1({}), phase2)
        assert any("Underpowered" in c for c in verdict["caveats"])

    def test_a_leaking_socratic_tutor_is_called_out(self):
        """A Socratic mode that gives the answer away is not a Socratic mode,
        so its learning-support score must not be read at face value."""
        from evaluation.harness import stats as S

        phase1 = _phase1({
            "socratic": {"reveals_answer_rate_judge": S.pct(9, 10)},  # 90%, way over the ceiling
        })
        phase2 = {"by_mode": {m: _mode(50, [3.0] * 30) for m in ("direct", "hint", "socratic")}}
        verdict = decide(phase1, phase2)
        assert any("Socratic leaked" in c for c in verdict["caveats"])

    def test_a_well_behaved_socratic_tutor_is_not_called_out(self):
        from evaluation.harness import stats as S

        under = int(SOCRATIC_LEAKAGE_CEILING_PCT / 10) - 1
        phase1 = _phase1({"socratic": {"reveals_answer_rate_judge": S.pct(under, 10)}})
        phase2 = {"by_mode": {m: _mode(50, [3.0] * 30) for m in ("direct", "hint", "socratic")}}
        verdict = decide(phase1, phase2)
        assert not any("leaked" in c for c in verdict["caveats"])

    def test_a_less_grounded_winner_is_qualified(self):
        from evaluation.harness import stats as S

        phase1 = _phase1({
            "direct": {"groundedness_rate": S.pct(5, 10)},    # the accuracy leader
            "hint": {"groundedness_rate": S.pct(10, 10)},     # but not the grounded one
            "socratic": {"groundedness_rate": S.pct(9, 10)},
        })
        phase2 = {"by_mode": {
            "direct": _mode(90, [3.0] * 30),
            "hint": _mode(40, [3.0] * 30),
            "socratic": _mode(40, [3.0] * 30),
        }}
        verdict = decide(phase1, phase2)
        assert any("not the most" in c and "grounded" in c for c in verdict["caveats"])

    def test_no_dialogues_yields_no_verdict_rather_than_a_wrong_one(self):
        verdict = decide(_phase1({}), {"by_mode": {}})
        assert "most_accurate" not in verdict
        assert "not enough" in verdict["verdict"]

    def test_effect_sizes_are_measured_against_direct(self):
        """Objective O5 compares the Socratic tutor against traditional RAG QA,
        so Direct is the baseline every effect size is relative to."""
        phase2 = {"by_mode": {
            "direct": _mode(80, [2.0, 2.5, 2.0, 2.5] * 8),
            "socratic": _mode(50, [4.0, 4.5, 4.0, 4.5] * 8),
            "hint": _mode(60, [3.0, 3.5, 3.0, 3.5] * 8),
        }}
        verdict = decide(_phase1({}), phase2)
        effects = verdict["effect_sizes_vs_direct"]
        assert "socratic_vs_direct_learning_support_d" in effects
        assert "direct_vs_direct_learning_support_d" not in effects
        assert effects["socratic_vs_direct_learning_support_d"] > 0
