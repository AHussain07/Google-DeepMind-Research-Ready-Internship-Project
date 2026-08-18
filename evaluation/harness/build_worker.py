"""Build one FAISS index configuration in an isolated process.

The app's vector/record stores are module singletons and app.config caches
settings, so a single process can only host one index configuration. This
worker builds exactly one (default or an ablation variant) and prints its build
stats as JSON. Task 1 uses it to measure build-time variance across repeats;
Task 9 uses it to build each ablation index.

Usage:
    python -m evaluation.harness.build_worker \
        --slug cs600_ov100_bge-m3 --chunk-size 600 --chunk-overlap 100 \
        --embedding-model BAAI/bge-m3 --top-k 5 --min-similarity 0.48 [--temp]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

# Ensure repo root is importable when run as a plain script path too.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.harness import appctx, config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--chunk-size", type=int, default=config.DEFAULT.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=config.DEFAULT.chunk_overlap)
    ap.add_argument("--embedding-model", default=config.DEFAULT.embedding_model)
    ap.add_argument("--top-k", type=int, default=config.DEFAULT.top_k)
    ap.add_argument("--min-similarity", type=float, default=config.DEFAULT.min_similarity)
    ap.add_argument("--temp", action="store_true", help="Build into a throwaway dir and delete it after.")
    args = ap.parse_args()

    config.seed_everything()
    appctx.load_backend_env()

    temp_root = None
    if args.temp:
        temp_root = Path(tempfile.mkdtemp(prefix="eval-buildtime-"))
        config.INDEX_ROOT = temp_root  # redirect the build target

    index_dir = appctx.configure_index(
        slug=args.slug,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )
    stats = appctx.build_index_if_needed(index_dir)
    stats["slug"] = args.slug
    stats["index_dir"] = str(index_dir)
    print(json.dumps(stats))

    if temp_root is not None:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
