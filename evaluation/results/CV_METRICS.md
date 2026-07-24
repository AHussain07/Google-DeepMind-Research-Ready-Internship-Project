# CV metrics — every number, with a defensibility rating

For each metric: the number (with raw counts and n), one plain-English sentence, a
**defensibility rating**, and the single hardest question an interviewer could ask
with the honest answer.

**Ratings**
- **STRONG** — measured directly, deterministic or large n, fully reproducible.
- **MODERATE** — measured but small n, or judged by an LLM, or model-dependent.
- **WEAK** — do not cite as a headline; underpowered or assumption-heavy.
- **PENDING** — built and validated but not yet executed (free-tier quota); no
  number to cite until the paid run.

> Context that caps several ratings: the evaluation ran on a **free-tier Gemini
> key (20 Flash requests/day)**, so the large auto-generated benchmark could not
> be authored and the LLM-graded tasks could not run. LLM-free tasks were run
> against a **hand-authored 31-question validation set**, so their n is tiny and
> they are capped at MODERATE/WEAK. This is honest, not a hedge: the framework
> produces STRONG numbers at full scale on a paid key.

---

## MEASURED — safe to cite (with the stated caveats)

### 1. Corpus scale — **STRONG**
28 documents, 542 pages, 32,073 words, 51,485 tokens (n = full corpus).
*Plain English:* the tutor's knowledge is one first-year computing module — 28
PDFs, about 32k words.
*Hardest question:* "Is 'tokens' real or a guess?" — Real: counted with BGE-M3's
own tokenizer, not a words×1.3 estimate. Word and page counts are exact from the
PDFs.

### 2. Chunking — **STRONG**
542 chunks, mean 59.2 / median 44.5 / range 1–586 words; overlap 100 words never
fires (n = 542).
*Plain English:* each slide becomes one small chunk (≈59 words), and the overlap
setting does nothing.
*Hardest question:* "How can overlap do nothing?" — Chunks never cross a page
boundary and almost no page reaches the 600-word chunk size, so no page is ever
split; the overlap only applies within a split. Verified against the built index.

### 3. Index size & dimension — **STRONG**
2.51 MB on disk, 1024-dim BGE-M3 vectors (n = full index).
*Plain English:* the whole searchable index is 2.5 MB.
*Hardest question:* "Does that include the raw text?" — Yes: FAISS vectors plus the
chunk-text/metadata JSON. Stated in the manifest.

### 4. Index cold-build time — **MODERATE** (hardware-dependent)
295 s, SD 26 (n = 3 cold rebuilds), CPU, no GPU, incl. one-time model load.
*Plain English:* rebuilding the index from scratch takes about 5 minutes on this
laptop.
*Hardest question:* "Would that hold on other hardware?" — No — it's CPU-bound with
no GPU and includes an ~60 s model load; on a GPU box it would be far faster. It is
a machine-specific figure, reported with its hardware.

### 5. Per-stage latency — **MODERATE** (n = 3, underpowered)
Warm: generate 2.49 s, faithfulness 4.92 s, embed 0.11 s, retrieve 0.004 s,
end-to-end 7.51 s, TTFT 1.75 s (n = 3). Cold start 21.5 s (n = 1).
*Plain English:* a warm answer takes ~7.5 s end-to-end, but the student sees text
after ~1.7 s; the confidence check adds ~5 s on top.
*Hardest question:* "n = 3 — is that a real distribution?" — No. It is underpowered
(the 20-query run hit the daily quota); p95/p99 are not defensible at this n. The
*ordering* of the stages (faithfulness > generation) is robust; the exact seconds
are indicative. Flagged in the report.

### 6. Faithfulness call is the latency bottleneck — **STRONG** (structural)
Post-processing 4.92 s > generation 2.49 s; it also doubles API calls per answer.
*Plain English:* scoring the answer's confidence costs more time than writing the
answer.
*Hardest question:* "Does that hurt the user?" — Not directly: it runs after
streaming, so the answer appears at TTFT (~1.7 s); only the confidence badge waits.
But it doubles cost and quota per query — a real scaling cost.

### 7. Cost per query — **MODERATE** (list-price assumption; free tier = £0 real)
£0.00162/query at Gemini paid list price (2,487 in / 531 out tokens, n = 3);
**actual spend £0** on the free tier.
*Plain English:* at paid rates each answer would cost about a sixth of a penny;
today it costs nothing because it's on the free tier.
*Hardest question:* "Real or projected?" — Projected. Nothing is billed today. The
per-query token counts are measured; the money is list-price arithmetic on top,
and it is two API calls per answer, not one.

### 8. Semester cost projection — **WEAK** (assumption-stacked)
£38.84/semester for 100 students × 20 q/week × 12 weeks (£3.24/week).
*Plain English:* at paid rates, a class of 100 for a semester would cost roughly
£40.
*Hardest question:* "How many assumptions is that?" — Several: uniform usage,
current list pricing, 2 calls/query, no caching, no retries. It's a planning model,
not a measurement. I'd present it as "order tens of pounds", not £38.84 exactly.

### 9. Retrieval Hit Rate & MRR — **MODERATE** (n = 16, hand-authored)
Hit@1 81.2% (13/16), Hit@3/5/10 100% (16/16), MRR 0.896 (n = 16 in-scope).
*Plain English:* the right page is in the top 5 every time, and is the very first
result about 8 times in 10.
*Hardest question:* "n = 16 and you wrote the questions — isn't that circular?" —
Yes, partly: I hand-authored the validation set because the quota blocked the auto
benchmark, so it may unconsciously favour retrievable phrasings. It's underpowered
and preliminary. The full ≥240-question benchmark (author + ground-truth pages) is
built and removes the hand-authoring; run it for the real number.

### 10. Retrieval by category — **WEAK** (n = 4–8 per category)
MRR: factual 0.94 (n=8), multi-hop 1.00 (n=4), inferential 0.71 (n=4).
*Plain English:* reasoning-style questions are ranked slightly worse than fact
look-ups.
*Hardest question:* "Multi-hop MRR 1.0 — really the hardest category?" — No, that's
an artefact: a "hit" needs only *one* of the two expected pages, so multi-hop looks
easy under lenient scoring and n=4. Don't cite multi-hop from this set; the full
benchmark scores both hops.

### 11. Scope-control precision/recall/F1 — **MODERATE** (n = 26, underpowered)
At shipped min_similarity 0.48: precision 1.00, recall 0.70, F1 0.82, accuracy
0.88 (tp 7, fp 0, tn 16, fn 3; n = 26).
*Plain English:* it never wrongly refuses a real question, but it lets through 3 in
10 out-of-scope ones.
*Hardest question:* "Precision 1.0 — perfect?" — On 26 questions only, and it's the
*easy* direction (in-scope questions score high). The failure is recall: adjacent
out-of-scope questions leak through. n < 30, underpowered.

### 12. The refusal threshold is mis-tuned for this corpus — **MODERATE** (real finding)
In-scope top-1 min 0.589 vs out-of-scope max 0.594 → **not separable**; best-F1 at
0.54, not the shipped 0.48 (n = 26).
*Plain English:* the confidence cut-off was tuned on a different module and no
single cut-off cleanly separates in- from out-of-scope here.
*Hardest question:* "So is 0.54 the answer?" — It's the best grid point on 26
questions, not a robust recommendation; the distributions overlap, so *some* errors
are unavoidable at any threshold. The honest takeaway is "re-tune per corpus and
expect overlap on adjacent topics", not "change 0.48 to 0.54".

### 13. Adjacent vs unrelated refusal — **WEAK** (n = 5 each)
Adjacent OOS refused 40% (2/5); unrelated OOS refused 100% (5/5).
*Plain English:* it reliably refuses nonsense but is fooled by advanced-but-related
computing questions.
*Hardest question:* "n = 5?" — Yes, illustrative only. The direction (adjacent is
the hard case) is expected and matches the threshold overlap; the percentages need
the full benchmark.

### 14. Ambiguous questions are never refused — **WEAK number / STRONG mechanism** (n = 5)
0/5 ambiguous questions refused.
*Plain English:* vague questions with no clear referent get answered anyway.
*Hardest question:* "Is 0/5 meaningful?" — The 0/5 is tiny, but the *mechanism* is
certain: the tutor has no clarification path — it only answers or refuses on
similarity — so it structurally cannot handle ambiguity. That design gap is the
citable point, not the 0/5.

### 15. Chunk-size ablation — **WEAK** (n = 16, within noise)
cs256 MRR 0.927 (Hit@1 14/16) vs cs600 MRR 0.896 (13/16); halving the size adds
only 20 chunks.
*Plain English:* smaller chunks help a hair, but the corpus is too sparse for chunk
size to matter much.
*Hardest question:* "Is +0.03 MRR real?" — Not distinguishable from noise at n=16.
The citable finding is the *insensitivity* (20 extra chunks from halving the size),
which follows structurally from the 59-word mean chunk.

### 16. top-k ablation — **WEAK** (n = 16, trivial on this set)
Hit@5 100% and MRR 0.896 identical at k = 3/5/10.
*Plain English:* on this small set the answer is already in the top 3, so fetching
more doesn't change retrieval.
*Hardest question:* "Then why report it?" — To show k's real effect is on answer
noise, not hit rate — an answer-quality question that needs the paid run and a
bigger benchmark. As retrieval-only on n=16 it's uninformative, and I say so.

---

## PENDING — built and validated, no number yet (**do not cite**)

Each is implemented, imports clean, and passes `--dry-run`; blocked only by the
20-Flash/day quota. Run `run_all --paid`.

| # | Metric | Task | Why not yet |
|---|---|---|---|
| 17 | Faithfulness / groundedness (judge) | 4 | needs generation + Pro judge |
| 18 | Answer relevance | 4 | " |
| 19 | Context precision / recall | 4 | " |
| 20 | Hallucination rate (+ saved examples) | 4 | " |
| 21 | Answer correctness vs reference | 4 | " |
| 22 | RAGAS / DeepEval cross-check | 4 | needs libs + quota |
| 23 | Confidence-vs-correctness calibration (+ plot, point-biserial r) | 5B | needs Task 4 answers |
| 24 | Socratic answer-leakage rate (rule + judge) | 7 | needs generation |
| 25 | Length / question:statement ratio / reading level per mode | 7 | needs generation (text features are LLM-free but need answers) |
| 26 | Groundedness & citation accuracy per mode | 7 | " |
| 27 | Persona turns-to-resolution (3 personas × 2 modes) | 7 | needs multi-turn generation |
| 28 | Baseline vs tutor: correctness, hallucination, refusal, citations, overhead (+ Cohen's d, paired t) | 8 | needs both systems generating |
| 29 | Generate-feature accuracy / coverage / hallucination | 10 | needs generation + judge |
| 30 | Embedding-model & reranking ablation | 9 | model download blocked in this env |

**Caps that will apply even after the paid run:** every judged metric (17–21,
24, 28, 29) is capped at **MODERATE** because the judge (Gemini 2.5 Pro) shares a
provider with the generator (Flash) — a shared-bias risk. Cross-family judging
(Claude/GPT) would be needed for STRONG. The benchmark is Flash-authored, so the
SUT partly authors its own test (mitigated by chunk-grounding).

---

## The one-line honest summary

Today's citable, defensible numbers are the **corpus scale** (STRONG) and the
**structural findings** — the inert overlap, the faithfulness-call latency
bottleneck, the mis-tuned refusal threshold, and the missing clarification path.
The retrieval/scope percentages are real but **underpowered (n ≤ 26)** and should
be quoted with their counts and "on a 31-question validation set". Everything
answer-quality is **built but unrun** — do not put a faithfulness or hallucination
number on a CV until `run_all --paid` has produced it.
