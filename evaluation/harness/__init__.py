"""Evaluation harness for the RAG study tutor.

Modules:
  config        pinned parameters, models, pricing, seeds (copied into each run)
  appctx        brings the real backend pipeline in against a dedicated index
  instrumented  Gemini calls that capture tokens / TTFT (production discards them)
  judge         Gemini 2.5 Pro judge (different model from the generator)
  runio         timestamped run dirs, raw-output persistence, merged results.json
  stats         shared statistics (mean/std, percentiles, effect size)
"""
