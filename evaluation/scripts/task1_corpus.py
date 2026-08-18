"""Task 1 - corpus and index statistics.

Everything here is measured directly and is deterministic, so it is the most
defensible section of the whole suite. The one number that varies run to run is
the index *build time* (it includes a one-time model load and CPU embedding),
so that alone is measured across 3 cold rebuilds and reported as mean +/- std.

Run from the repo root with the backend venv:
    backend/.venv/Scripts/python.exe -m evaluation.scripts.task1_corpus
"""

from __future__ import annotations

import contextlib
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config, runio  # noqa: E402
from evaluation.harness import stats as S  # noqa: E402

TASK = "task1_corpus"
BUILD_TIME_REPEATS = 3


def load_documents() -> list[dict]:
    """The 28 uploads with their real filenames, in deterministic order."""
    records = json.loads(config.RECORDS_PATH.read_text(encoding="utf-8"))["documents"]
    docs = []
    for d in records.values():
        pdf = config.UPLOADS_DIR / f"{d['id']}.pdf"
        if pdf.exists():
            docs.append({"id": d["id"], "filename": d["filename"], "path": pdf})
    return sorted(docs, key=lambda d: d["filename"])


def bge_token_counter():
    """Real subword token counting with the embedding model's own tokenizer,
    offline. Falls back to a words/0.75 estimate if the tokenizer is missing."""
    try:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)

        def count(text: str) -> tuple[int, bool]:
            return len(tok.encode(text, add_special_tokens=False)), True

        return count
    except Exception:
        def count(text: str) -> tuple[int, bool]:
            return int(len(text.split()) / 0.75), False

        return count


def corpus_stats(docs: list[dict], count_tokens) -> dict:
    per_doc = []
    total_pages = total_words = total_tokens = 0
    tokens_exact = True
    for d in docs:
        with fitz.open(d["path"]) as doc:
            pages = doc.page_count
            text = "\n".join(page.get_text() for page in doc)
        words = len(text.split())
        toks, exact = count_tokens(text)
        tokens_exact = tokens_exact and exact
        per_doc.append({"filename": d["filename"], "pages": pages, "words": words, "tokens": toks})
        total_pages += pages
        total_words += words
        total_tokens += toks
    return {
        "documents": len(docs),
        "total_pages": total_pages,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "tokens_exact": tokens_exact,
        "tokens_method": "BAAI/bge-m3 tokenizer" if tokens_exact else "words/0.75 estimate",
        "per_document": per_doc,
    }


def chunk_stats(index_dir: Path) -> dict:
    raw = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))["chunks"]
    word_lens = [len(c["text"].split()) for c in raw.values()]
    # Chunks never cross a page boundary (see ingestion.py), so one page is
    # at least one chunk and the distribution below is per page.
    buckets = Counter()
    for n in word_lens:
        b = (n // 100) * 100
        buckets[f"{b}-{b + 99}"] += 1
    return {
        "chunks": len(word_lens),
        "chunk_size_setting_words": config.DEFAULT.chunk_size,
        "chunk_overlap_setting_words": config.DEFAULT.chunk_overlap,
        "chunk_words_min": min(word_lens),
        "chunk_words_mean": round(statistics.mean(word_lens), 1),
        "chunk_words_median": statistics.median(word_lens),
        "chunk_words_max": max(word_lens),
        "chunk_words_std": round(statistics.pstdev(word_lens), 1),
        "histogram_words": dict(sorted(buckets.items(), key=lambda kv: int(kv[0].split("-")[0]))),
        "note": (
            "One page/slide becomes exactly one chunk here: almost every page holds "
            "fewer than the 600-word chunk_size, and chunks never cross a page "
            "boundary, so chunk_overlap (100) never actually fires."
        ),
    }


def build_time(default_slug: str) -> dict:
    """Cold index build time across repeats, via isolated subprocesses so each
    is a true cold start (fresh model load + full re-embed)."""
    seconds = []
    for _ in range(BUILD_TIME_REPEATS):
        out = subprocess.run(
            [sys.executable, "-m", "evaluation.harness.build_worker",
             "--slug", default_slug, "--temp"],
            capture_output=True, text=True, cwd=str(_REPO_ROOT),
        )
        line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "{}"
        # A build that failed or printed something unexpected is dropped rather
        # than counted as a zero, which would drag the mean down silently. The
        # surviving count is reported as n alongside the mean.
        with contextlib.suppress(ValueError, KeyError, TypeError):
            seconds.append(json.loads(line)["seconds"])
    return {
        "cold_build_seconds": S.mean_std(seconds),
        "raw_seconds": seconds,
        "note": "Cold build includes one-time BGE-M3 load; CPU embedding, no GPU.",
    }


_STOP = set(["a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "with", "as", "by", "from", "at", "into", "it", "its", "their", "our", "your", "his", "her", "they", "we", "you", "i", "he", "she", "them", "us", "not", "no", "nor", "but", "if", "then", "than", "so", "such", "can", "could", "will", "would", "should", "may", "might", "must", "do", "does", "did", "done", "have", "has", "had", "having", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "own", "same", "only", "very", "just", "also", "too", "then", "once", "here", "there", "about", "above", "below", "up", "down", "out", "off", "over", "under", "again", "further", "both", "between", "during", "before", "after", "can't", "cannot", "use", "used", "using", "e.g", "i.e", "etc", "within", "via", "per"])


def topic_coverage(docs: list[dict], top_n: int = 30) -> dict:
    """Deterministic vocabulary summary: most frequent content terms across the
    corpus, plus the module code and document families. No LLM, so STRONG."""
    counts: Counter = Counter()
    for d in docs:
        with fitz.open(d["path"]) as doc:
            text = " ".join(page.get_text() for page in doc).lower()
        for word in re.findall(r"[a-z][a-z\-']{2,}", text):
            if word not in _STOP:
                counts[word] += 1
    families = Counter()
    for d in docs:
        name = d["filename"]
        if re.search(r"lecture", name, re.I):
            families["lectures"] += 1
        elif re.search(r"lab", name, re.I):
            families["labs"] += 1
        else:
            families["assessment/overview"] += 1
    return {
        "top_terms": counts.most_common(top_n),
        "document_families": dict(families),
    }


def quotable_paragraph(cs: dict, ch: dict, bt: dict) -> str:
    build = bt["cold_build_seconds"]
    return (
        f"The corpus is a single first-year university computing module (CO1101, "
        f"Introduction to Computer Systems / Computing): {cs['documents']} PDF documents "
        f"spanning {cs['total_pages']} pages, {cs['total_words']:,} words and "
        f"{cs['total_tokens']:,} tokens ({cs['tokens_method']}). Ingestion produces "
        f"{ch['chunks']} chunks (mean {ch['chunk_words_mean']} words, median "
        f"{ch['chunk_words_median']}, range {ch['chunk_words_min']}-{ch['chunk_words_max']}), "
        f"stored as {config.EMBEDDING_DIM}-dimensional BGE-M3 vectors in a FAISS "
        f"inner-product index of {cs.get('index_bytes_mb', '?')} MB. A cold rebuild of the "
        f"index takes {build['mean']:.0f} s (SD {build['std']:.0f}, n={build['n']}) on CPU "
        f"with no GPU. It is a deliberately small, slide-dense corpus, which bounds every "
        f"scale claim that follows."
    )


def main() -> None:
    config.seed_everything()
    appctx.load_backend_env()

    default_slug = config.DEFAULT.slug()
    # Ensure the reusable default index exists (built earlier; reuse is instant).
    index_dir = appctx.configure_index(
        slug=default_slug,
        chunk_size=config.DEFAULT.chunk_size,
        chunk_overlap=config.DEFAULT.chunk_overlap,
        embedding_model=config.DEFAULT.embedding_model,
        top_k=config.DEFAULT.top_k,
        min_similarity=config.DEFAULT.min_similarity,
    )
    build_info = appctx.build_index_if_needed(index_dir)

    docs = load_documents()
    count_tokens = bge_token_counter()
    cs = corpus_stats(docs, count_tokens)
    cs["index_bytes"] = build_info["index_bytes"]
    cs["index_bytes_mb"] = round(build_info["index_bytes"] / 1e6, 2)
    ch = chunk_stats(index_dir)
    cov = topic_coverage(docs)
    bt = build_time(default_slug)

    summary = {
        "config": {
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_dim": config.EMBEDDING_DIM,
            "chunk_size": config.DEFAULT.chunk_size,
            "chunk_overlap": config.DEFAULT.chunk_overlap,
        },
        "corpus": cs,
        "chunks": ch,
        "index": {
            "build": bt,
            "index_bytes": build_info["index_bytes"],
            "index_bytes_mb": cs["index_bytes_mb"],
            "embedding_dim": config.EMBEDDING_DIM,
        },
        "coverage": cov,
    }
    summary["quotable_paragraph"] = quotable_paragraph(cs, ch, bt)

    run_dir = runio.new_run_dir(TASK)
    runio.write_run_manifest(run_dir, config.RunManifest(task=TASK, started_utc=runio.utc_stamp()))
    runio.save_raw(run_dir, "corpus_stats", summary)
    runio.update_results(TASK, summary)

    print("\n=== TASK 1: CORPUS & INDEX ===")
    print(f"documents={cs['documents']} pages={cs['total_pages']} words={cs['total_words']:,} "
          f"tokens={cs['total_tokens']:,} ({cs['tokens_method']})")
    print(f"chunks={ch['chunks']} mean_words={ch['chunk_words_mean']} "
          f"median={ch['chunk_words_median']} range={ch['chunk_words_min']}-{ch['chunk_words_max']}")
    print(f"index={cs['index_bytes_mb']} MB dim={config.EMBEDDING_DIM}")
    print(f"cold build s: {bt['cold_build_seconds']} raw={bt['raw_seconds']}")
    print(f"top terms: {[t for t, _ in cov['top_terms'][:15]]}")
    print(f"\n{summary['quotable_paragraph']}")
    print(f"\nraw -> {run_dir}")


if __name__ == "__main__":
    main()
