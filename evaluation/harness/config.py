"""Central configuration for the evaluation suite.

Every number this suite reports is meant to be reproducible, so every knob
that could change a result lives here and is copied verbatim into each run
directory (see runio.write_run_manifest). Nothing here reads the live app
config: the point is that the evaluation pins its own parameters rather than
inheriting whatever the running server happens to be set to.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# --- Global determinism ------------------------------------------------------
# The embedding model and FAISS search are deterministic on CPU. The Gemini
# calls are NOT reproducible bit for bit even at temperature 0 (the server does
# not honour a seed), which is exactly why every LLM-touching metric is run
# three times and reported as mean +/- std rather than as a single number.
GLOBAL_SEED = 20260724


def ensure_ca_bundle() -> None:
    """Point the SSL stack at a bundle the local TLS interceptor is signed by.

    This machine runs Avast, which MITMs HTTPS. Python's certifi bundle does not
    trust Avast's root, so both the Gemini SDK and the Anthropic SDK fail to
    verify the connection. Setting SSL_CERT_FILE to Avast's CA (which httpx
    loads on top of certifi) fixes both. Harmless on machines without Avast, and
    it never overrides a bundle the environment already specifies.
    """
    if os.environ.get("SSL_CERT_FILE"):
        return
    candidates = [
        os.environ.get("NODE_EXTRA_CA_CERTS"),
        r"C:\ProgramData\Avast Software\Avast\wscert.pem",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            os.environ["SSL_CERT_FILE"] = candidate
            os.environ.setdefault("REQUESTS_CA_BUNDLE", candidate)
            return


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


# --- Paths -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
UPLOADS_DIR = BACKEND_DIR / "data" / "uploads"
RECORDS_PATH = BACKEND_DIR / "data" / "records.json"

EVAL_DIR = REPO_ROOT / "evaluation"
INDEX_ROOT = EVAL_DIR / "index"          # dedicated, reproducible indexes live here
BENCHMARK_DIR = EVAL_DIR / "benchmark"
RESULTS_DIR = EVAL_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
# Expensive LLM outputs (tutor answers with confidence) are generated once and
# reused across tasks to conserve the free-tier quota. These are canonical
# artefacts, not raw-per-run, so they live outside raw/.
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
# One file per (question, mode, pipeline config) tutor answer. At ~20 Gemini
# calls a day, a three-mode study takes more than a week to collect, so an
# answer is generated once and every later pass reads it from here.
ANSWER_CACHE_DIR = ARTIFACTS_DIR / "answers"


# --- Models and pricing ------------------------------------------------------
# Recorded, not guessed. Update these here and the whole suite follows.
GEMINI_GEN_MODEL = "gemini-2.5-flash"      # answer generation (system under test)
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# The judge runs on Anthropic, a different provider from the tutor. That kills
# the self-preference caveat that capped every judged metric at MODERATE while
# the judge was Gemini 2.5 Pro, and it keeps judging off the Gemini free-tier
# quota, which is what bounds this whole study (see FREE_TIER_* below).
JUDGE_MODEL = "claude-opus-5"
# Thinking is on by default on this model and its tokens count against
# max_tokens, so max_tokens sits well above the size of the JSON a verdict
# actually contains.
JUDGE_MAX_TOKENS = 16_000
# Effort controls thinking depth. "high" is the API default; the judge runs at
# "medium" because grading against a written rubric is not the kind of work
# that rewards deep deliberation, and a study of this size is a few hundred
# calls. Raise it when a metric's verdicts look shallow.
JUDGE_EFFORT = "medium"

# The simulated student in the multi-turn phase also runs on Claude, so the
# tutor is never both sides of the conversation, and so a dialogue costs one
# Gemini call per turn instead of two. Low effort: the point is to play a
# plausible confused first year, not to reason hard.
# Most judged volume is extraction against a fixed list (does this transcript
# contain this proposition?), which is a mechanical, near-binary task. Running
# it on the strong model was the single largest cost in the previous protocol
# and bought nothing. The strong model is kept for the pedagogy ratings, which
# are genuine judgement, plus an agreement sample that checks the split was safe.
SMALL_JUDGE_MODEL = "claude-haiku-4-5"
SMALL_JUDGE_MAX_TOKENS = 4_000
# Share of small-model items re-graded by the strong model to measure agreement.
AGREEMENT_SAMPLE_RATE = 0.20

# The simulated student runs on the small model too: cheaper, closer to a
# confused first year than a frontier model pretending to be one, and it reduces
# how much strong-judge-family text ends up in the transcript being graded.
STUDENT_MODEL = SMALL_JUDGE_MODEL
STUDENT_EFFORT = None  # effort is not a parameter on this model

# Tutor turns per dialogue. Six rather than four: four censors Socratic
# asymmetrically, because a mode that diagnoses before explaining needs more
# turns to reach the same place, and a slow success scored as a failure is a
# measurement artefact rather than a finding.
MAX_TUTOR_TURNS = 6

# Gemini API list pricing, USD per 1,000,000 tokens, captured 2026-07-24 from
# ai.google.dev/gemini-api/docs/pricing. These are the paid-tier standard
# (non-batch) prices. If they are wrong, every cost figure is wrong, so they
# are stated openly and rated no better than MODERATE in CV_METRICS.
PRICING_USD_PER_MTOK = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
}

# Anthropic list pricing, USD per 1,000,000 tokens, captured 2026-08-12 from
# platform.claude.com/docs/en/pricing. Judging cost is reported separately from
# the tutor's cost: it is the price of measuring the system, not of running it.
JUDGE_PRICING_USD_PER_MTOK = {
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}

# FX used to convert USD costs to GBP. Recorded with its date so the number is
# reproducible; re-run with the rate on your reporting day if it has moved.
USD_TO_GBP = 0.78
USD_TO_GBP_DATE = "2026-07-24"

# Projection scenario for the cost section.
PROJECTION_STUDENTS = 100
PROJECTION_QUESTIONS_PER_WEEK = 20
PROJECTION_WEEKS = 12  # a typical single-semester module


# --- The Gemini free tier, which is the binding constraint -------------------
# Measured against the configured key, not read off a pricing page: 5 requests
# per minute, and a hard ceiling of about 20 gemini-2.5-flash requests per UTC
# day (confirmed by a live 429). Every LLM-touching task is designed around it:
# answers are generated once and cached as artefacts, runs stop cleanly at
# --budget calls and resume the next day, and judging runs on Anthropic so the
# day's Gemini allowance is spent entirely on the system under test.
FREE_TIER_RPM = 5
FREE_TIER_DAILY_CALLS = 20
# Where the day's spend is recorded, so a resumed run knows what is left.
QUOTA_LEDGER = RESULTS_DIR / "quota_ledger.json"


# --- Pipeline defaults (the "current system" configuration) ------------------
# These mirror backend/app/config.py at the time of writing and are the
# baseline every ablation is measured against. min_similarity records the
# *shipped* value; Task 5 re-derives what it should be for the indexed corpus
# rather than assuming it transfers from the deck it was originally tuned on,
# and the shipped value now reflects that re-derivation.
@dataclass(frozen=True)
class PipelineConfig:
    chunk_size: int = 600        # words
    chunk_overlap: int = 100     # words
    top_k: int = 5
    min_similarity: float = 0.48
    embedding_model: str = EMBEDDING_MODEL
    gemini_model: str = GEMINI_GEN_MODEL
    # Temperatures are set explicitly and recorded, per the ground rules.
    gen_temperature: float = 0.2        # llm.generate default in production
    faithfulness_temperature: float = 0.0
    judge_temperature: float = 0.0

    def slug(self) -> str:
        return (
            f"cs{self.chunk_size}_ov{self.chunk_overlap}"
            f"_{self.embedding_model.split('/')[-1]}"
        )


DEFAULT = PipelineConfig()


@dataclass
class RunManifest:
    """Everything needed to reproduce a run, written to every run directory."""

    task: str
    started_utc: str
    seed: int = GLOBAL_SEED
    gen_model: str = GEMINI_GEN_MODEL
    judge_model: str = JUDGE_MODEL
    judge_effort: str = JUDGE_EFFORT
    student_model: str = STUDENT_MODEL
    embedding_model: str = EMBEDDING_MODEL
    embedding_dim: int = EMBEDDING_DIM
    pipeline: dict = field(default_factory=lambda: asdict(DEFAULT))
    pricing_usd_per_mtok: dict = field(default_factory=lambda: dict(PRICING_USD_PER_MTOK))
    judge_pricing_usd_per_mtok: dict = field(
        default_factory=lambda: dict(JUDGE_PRICING_USD_PER_MTOK)
    )
    usd_to_gbp: float = USD_TO_GBP
    usd_to_gbp_date: str = USD_TO_GBP_DATE
    # The quota the run was executed under, so a number produced across several
    # days of free-tier slices is not mistaken for one uninterrupted run.
    free_tier_rpm: int = FREE_TIER_RPM
    free_tier_daily_calls: int = FREE_TIER_DAILY_CALLS
    extra: dict = field(default_factory=dict)
