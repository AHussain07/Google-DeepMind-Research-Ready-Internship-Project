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


# --- Models and pricing ------------------------------------------------------
# Recorded, not guessed. Update these here and the whole suite follows.
GEMINI_GEN_MODEL = "gemini-2.5-flash"      # answer generation (system under test)
GEMINI_JUDGE_MODEL = "gemini-2.5-pro"      # LLM judge (must differ from generator)
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# Gemini API list pricing, USD per 1,000,000 tokens, captured 2026-07-24 from
# ai.google.dev/gemini-api/docs/pricing. These are the paid-tier standard
# (non-batch) prices. If they are wrong, every cost figure is wrong, so they
# are stated openly and rated no better than MODERATE in CV_METRICS.
PRICING_USD_PER_MTOK = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},  # <=200k context tier
}
# FX used to convert USD costs to GBP. Recorded with its date so the number is
# reproducible; re-run with the rate on your reporting day if it has moved.
USD_TO_GBP = 0.78
USD_TO_GBP_DATE = "2026-07-24"

# Projection scenario for the cost section.
PROJECTION_STUDENTS = 100
PROJECTION_QUESTIONS_PER_WEEK = 20
PROJECTION_WEEKS = 12  # a typical single-semester module


# --- Pipeline defaults (the "current system" configuration) ------------------
# These mirror backend/app/config.py at the time of writing and are the
# baseline every ablation is measured against. min_similarity is deliberately
# recorded as the *shipped* value; Task 5 re-derives what it should be for this
# corpus rather than assuming it transfers from the deck it was tuned on.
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
    judge_model: str = GEMINI_JUDGE_MODEL
    embedding_model: str = EMBEDDING_MODEL
    embedding_dim: int = EMBEDDING_DIM
    pipeline: dict = field(default_factory=lambda: asdict(DEFAULT))
    pricing_usd_per_mtok: dict = field(default_factory=lambda: dict(PRICING_USD_PER_MTOK))
    usd_to_gbp: float = USD_TO_GBP
    usd_to_gbp_date: str = USD_TO_GBP_DATE
    extra: dict = field(default_factory=dict)
