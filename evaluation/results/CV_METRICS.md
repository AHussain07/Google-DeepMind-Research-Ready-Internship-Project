# Metric defensibility

Every number this suite produces, with a rating for how hard it would be to
defend if someone pushed back on it. The point of this file is to make it
impossible to quote a weak number as a strong one.

| Rating | Means |
|---|---|
| **STRONG** | Deterministic, reproducible, and derived from something countable. Would survive an audit. |
| **MODERATE** | Real measurement, but bounded by sample size, by a judgement call, or by a figure taken from a published price list. Quote with its caveat attached. |
| **WEAK** | Indicative only. Do not lead with it. |
| **NOT MEASURED** | Built and runnable; not yet run. Never quote. |

Last updated: 2026-08-12.

---

## Task 1 — corpus and index

| Metric | Value | Rating | Why |
|---|---|---|---|
| Documents, pages, words | 28 / 542 / 32,073 | **STRONG** | Counted from the files by the same extractor the app ingests with. |
| Tokens | 51,485 | **STRONG** | The actual BGE-M3 tokenizer, not an estimate. `tokens_exact: true` in the results. |
| Chunk count and size distribution | 542 chunks, mean 59.2 words | **STRONG** | Read out of the built index. |
| Index size | 2.51 MB | **STRONG** | File size on disk. |
| Cold build time | 387 s, SD 70 | **MODERATE** | Real, but n = 2 and it is one CPU with no GPU. A hardware claim, not a software one. |
| "The 100-word overlap never fires" | — | **STRONG** | Follows from the chunker: chunks never cross a page boundary and no page reaches 600 words. Verifiable by reading `ingestion.py`. |

## Task 3 — retrieval

| Metric | Value | Rating | Why |
|---|---|---|---|
| Hit rate@k, recall@k, precision@k | @5 = 100%, recall 1.00 | **MODERATE** | Deterministic given the index, but n = 16. Underpowered. |
| MRR | 0.896 | **MODERATE** | Same n. |
| Per-category MRR | factual 0.94, multi-hop 1.00, inferential 0.71 | **WEAK** | n = 8, 4 and 4. The ordering is plausible and matches expectation, but four questions cannot establish it. |
| Multi-hop scoring | — | **MODERATE** | Deliberately lenient: a hit needs any one expected page, not all of them. Stated wherever the number appears. |
| "Retrieval is not the bottleneck" | — | **MODERATE** | Follows from recall@5 = 1.00, so it is only as strong as the 16-question set it rests on. |

## Task 5 — scope control and the refusal threshold

| Metric | Value | Rating | Why |
|---|---|---|---|
| Top-1 similarity distributions | in-scope 0.589–0.765, out-of-scope 0.332–0.594 | **STRONG** | Deterministic: the embedding model and FAISS search are reproducible on CPU. No LLM involved. |
| Distributions do not separate | overlap of 0.005 | **STRONG** | A direct consequence of the two numbers above. |
| Threshold sweep (P/R/F1 per threshold) | F1 peaks 0.947 on 0.54–0.58 | **MODERATE** | Deterministic arithmetic over a 26-question set. The curve is real; its resolution is limited by n. |
| Choice of 0.56 | — | **MODERATE** | The midpoint of the optimal plateau — a stated tie-break, not a fitted parameter. |
| "Strictly better than 0.48" | +2 correct refusals, 0 regressions | **MODERATE** | True on this set. Not a claim about other corpora. |
| Tuned and evaluated on the same 26 questions | — | **WEAK as a generalisation** | No held-out split; the set is too small to divide. Quote as the best *observed* operating point. |
| Context-free questions refused (0% → 80%) | 4/5 | **WEAK** | n = 5. The direction is clear and the mechanism is obvious; the percentage is not. |

## Task 6 — latency and cost

| Metric | Rating | Why |
|---|---|---|
| Per-stage latency, TTFT, tokens per query | **NOT MEASURED** | Wired and runnable; not run for this report, to keep the day's Gemini quota for the mode study. |
| Judging cost (~£0.008 per judged case) | **MODERATE** | Measured from two real calls with token counts from the API response, priced at Anthropic's published list rate for `claude-opus-5` ($5/$25 per MTok, captured 2026-08-12). Real usage, list-price arithmetic. |
| Any projected Gemini cost | **MODERATE at best** | List prices, captured with their date in `config.PRICING_USD_PER_MTOK`, converted at a recorded FX rate. If the prices moved, the projection is wrong; it is stated openly rather than presented as a measurement. |
| Real cost incurred today | **STRONG** | £0.00 for generation: the tutor runs on the free tier. Only judging costs anything. |

## Task 7 — the three-mode comparison

Nothing here has been collected. Every row is **NOT MEASURED**, and the table
exists so the ratings are fixed before the numbers exist rather than after.

| Metric | Rating when collected | Why that ceiling |
|---|---|---|
| Groundedness, faithfulness | **MODERATE** | Cross-provider judging removes self-preference bias, but a judge is still a model. n will be small. |
| Citation presence and validity | **STRONG** | LLM-free: a regex over `[Sn]` markers checked against the number of sources actually supplied. |
| Response length, question-to-statement ratio | **STRONG** | LLM-free text features, deterministic. |
| Reading level | **MODERATE** | Flesch-Kincaid via `textstat` when installed; a labelled words-per-sentence proxy when not. The method used is recorded per row. |
| Socratic leakage | **MODERATE** | Measured twice, by judge and by heuristic, with agreement reported. Stronger than a single judged number precisely because the two can disagree in public. |
| Refusal correctness per mode | **MODERATE** | Deterministic gate, small n. |
| Terminal correctness (Phase 2) | **MODERATE** | The fairest accuracy comparison available here, but it rests on a simulated student, not a human one. |
| Turns to resolution | **MODERATE** | Counted, not judged — but "resolved" is a judged verdict, so the denominator is judged. |
| Scaffolding / diagnosis / student-did-the-reasoning | **WEAK to MODERATE** | Rubric ratings of a teaching quality, by one judge, on a small sample. The strongest available proxy for RQ2 without human participants, and no substitute for them. |
| Cohen's d between modes | **WEAK** | An effect size on an underpowered sample is a description of the sample, not an inference about tutoring. |

## Cross-cutting

| Claim | Rating | Why |
|---|---|---|
| "The judge is a different provider from the tutor" | **STRONG** | Verifiable in `harness/judge.py`: `claude-opus-5` against `gemini-2.5-flash`. |
| "The judge is calibrated" | **MODERATE** | Demonstrated on one grounded / hallucinated pair, which it separates correctly with reasoning that quotes the invented claims. Two cases is a smoke test, not a calibration study. |
| "The suite measures the real system" | **STRONG** | Every stage calls the application's own functions. The single substitution is the LLM call, which goes through an instrumented copy purely to capture tokens and TTFT; production code is not modified during measurement. |
| "Answers are reused, never regenerated" | **STRONG** | The cache key includes the hash of the system prompt that produced the answer, so editing a mode prompt invalidates its answers. Covered by tests. |
| "Runs stop cleanly on an exhausted quota" | **STRONG** | The budget is claimed *before* each call, and the daily ledger is durable. Covered by tests. |
| Reproducibility of LLM-touching numbers | **MODERATE by construction** | Seeds are fixed and temperatures recorded, but the Gemini API does not honour a seed, so no LLM-touching number is bit-reproducible. This is why they carry n and, where repeated, SD. |
| The free-tier ceiling (~20 calls/day) | **MODERATE** | Measured against one key and confirmed by a live 429, not read from documentation. It could differ per account. |
