from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "BAAI/bge-m3"

    top_k: int = 5
    # Chunk sizes are measured in words, a close enough proxy for tokens here.
    chunk_size: int = 600
    chunk_overlap: int = 100

    # Faithfulness based confidence scoring. The extra Gemini call can be
    # switched off to save latency and quota.
    enable_confidence: bool = True
    # Retrieved chunks below this cosine similarity do not count as evidence.
    # If nothing clears it, the tutor refuses instead of answering.
    #
    # Derived, not guessed: `python -m eval.run --corpus <deck>` sweeps this
    # threshold over a gold set of 26 answerable and 10 out-of-scope questions.
    # On the week 1 Cloud Computing deck the two score distributions separate
    # cleanly (out-of-scope top-1 peaks at 0.460, in-scope bottoms out at
    # 0.512), so anything in 0.46-0.51 answers every in-scope question and
    # refuses every out-of-scope one. 0.48 sits inside that band.
    #
    # The previous default of 0.30 sat below every out-of-scope score, so the
    # threshold never fired and the tutor answered out-of-scope questions from
    # loosely related chunks. Re-run the sweep when the corpus changes: this is
    # tuned against one deck.
    min_similarity: float = 0.48

    allowed_origins: str = "http://localhost:5173"
    data_dir: Path = Path("data")
    eager_load_embeddings: bool = True

    # Log request timings for the list endpoints (Bug 2 diagnosis aid).
    debug_timing: bool = False

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "faiss.index"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.json"

    @property
    def records_path(self) -> Path:
        return self.data_dir / "records.json"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
