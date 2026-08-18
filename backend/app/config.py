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

    # --- Figure descriptions --------------------------------------------------
    # Lecture slides put their content in pictures. With this on, ingestion
    # renders each picture-bearing slide and writes what it shows into that
    # page's text before chunking, so diagrams become searchable and slides that
    # extract to nothing at all stop being dropped from the index.
    #
    # It costs one extra model call per qualifying page, once, at upload. On a
    # 485 page deck that is roughly 440 calls: minutes and pennies on a paid
    # key, but more than a day's allowance on the free tier, which is why it can
    # be switched off.
    enable_image_descriptions: bool = True
    # Multimodal, and the same model the tutor uses, so there is no second
    # provider to configure.
    vision_model: str = "gemini-2.5-flash"
    # Describe a page when its images cover at least this share of it. Overlapping
    # images can push the ratio above 1, so this is a floor, not a proportion.
    vision_min_image_area: float = 0.15
    # ...or when the page has an image and fewer than this many words, which is
    # the "slide is one screenshot in the corner" case the area test misses.
    vision_sparse_text_words: int = 25
    # Render scale. 1.5 puts a 720x540 slide at 1080x810, which is legible for
    # diagram labels. Raise it if descriptions report the figure as unreadable;
    # it costs image tokens.
    vision_zoom: float = 1.5
    # Concurrent description calls. Small by default so a free-tier key is not
    # driven straight into its 5 requests/minute limit.
    vision_workers: int = 4

    # Faithfulness based confidence scoring. The extra Gemini call can be
    # switched off to save latency and quota.
    enable_confidence: bool = True
    # Retrieved chunks below this cosine similarity do not count as evidence.
    # If nothing clears it, the tutor refuses instead of answering.
    #
    # Swept on the indexed corpus (CO3219 Internet and Cloud Computing, 10
    # lectures, 499 chunks including figure descriptions) over 24 in-scope and
    # 6 out-of-scope questions with known ground truth.
    #
    # The two score distributions do NOT separate on this corpus: the lowest
    # in-scope question scores 0.495 and the highest out-of-scope one scores
    # 0.551, so no threshold is clean. Two values tie for best F1 (0.800) with
    # opposite failure modes:
    #
    #   0.48  refuses no genuine question, but answers 2 of 6 out-of-scope ones
    #   0.56  refuses all 6 out-of-scope, but wrongly refuses 3 genuine ones
    #
    # 0.48 is chosen. For a study tutor, telling a student "that is not in your
    # materials" when it is, is the worse failure: it blocks revision and
    # teaches the student to distrust the tool. Answering an adjacent
    # out-of-scope question is bounded by the grounding rules, which still
    # forbid using outside knowledge.
    #
    # The two that get through at 0.48 are Terraform (0.500) and Kubernetes
    # (0.551), both adjacent cloud topics absent from these lectures.
    # Re-run evaluation/scripts/task5_scope.py when the corpus changes.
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

    @property
    def instructor_manual_path(self) -> Path:
        """Optional instructor written rules, layered onto every tutor and
        material prompt. Absent means the built in prompts run unchanged."""
        return self.data_dir / "instructor_manual.md"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
