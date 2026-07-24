"""Adapters for the named third-party answer-quality libraries, RAGAS and
DeepEval, both pointed at Gemini (the free-tier judge) rather than their default
OpenAI backend. They are optional: if a library or its config is missing, the
adapter returns {"available": False, "reason": ...} and Task 4 falls back to the
in-house metrics in quality_metrics.py. When present, Task 4 reports both and
flags disagreements.

Install:  backend/.venv/Scripts/python.exe -m pip install -r evaluation/requirements-eval.txt
"""

from __future__ import annotations

from . import config as C


def _gemini_langchain_llm():
    """A LangChain chat model backed by the Gemini judge, for RAGAS/DeepEval."""
    import os

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=C.GEMINI_JUDGE_MODEL, temperature=0.0,
                                  google_api_key=os.environ["GEMINI_API_KEY"])


def ragas_scores(samples: list[dict]) -> dict:
    """samples: [{question, answer, contexts:[str], ground_truth}].
    Returns per-metric means for faithfulness, answer_relevancy, context_precision,
    context_recall, or an unavailable marker."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (answer_relevancy, context_precision,
                                    context_recall, faithfulness)
    except Exception as e:
        return {"available": False, "reason": f"ragas/datasets not installed: {e}"}

    try:
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        # RAGAS needs local embeddings too; reuse the app's BGE-M3 via a tiny
        # LangChain-compatible wrapper would be ideal, but to keep dependencies
        # light we let RAGAS use its default embeddings and only override the LLM.
        llm = LangchainLLMWrapper(_gemini_langchain_llm())
    except Exception as e:
        return {"available": False, "reason": f"ragas LLM wrapper failed: {e}"}

    ds = Dataset.from_list([{
        "question": s["question"], "answer": s["answer"],
        "contexts": s["contexts"], "ground_truth": s.get("ground_truth", ""),
    } for s in samples])
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for m in metrics:
        if hasattr(m, "llm"):
            m.llm = llm
    try:
        result = evaluate(ds, metrics=metrics)
        df = result.to_pandas()
        return {"available": True, "n": len(samples),
                "faithfulness": _safe_mean(df, "faithfulness"),
                "answer_relevancy": _safe_mean(df, "answer_relevancy"),
                "context_precision": _safe_mean(df, "context_precision"),
                "context_recall": _safe_mean(df, "context_recall")}
    except Exception as e:
        return {"available": False, "reason": f"ragas evaluate failed: {e}"}


def deepeval_scores(samples: list[dict]) -> dict:
    """Faithfulness, answer-relevancy and hallucination via DeepEval, judged by
    Gemini. Returns per-metric means or an unavailable marker."""
    try:
        from deepeval.metrics import (AnswerRelevancyMetric, FaithfulnessMetric,
                                       HallucinationMetric)
        from deepeval.test_case import LLMTestCase
    except Exception as e:
        return {"available": False, "reason": f"deepeval not installed: {e}"}

    try:
        model = _make_deepeval_gemini()
    except Exception as e:
        return {"available": False, "reason": f"deepeval Gemini wrapper failed: {e}"}

    faith, rel, hall = [], [], []
    for s in samples:
        tc = LLMTestCase(input=s["question"], actual_output=s["answer"],
                         retrieval_context=s["contexts"], context=s["contexts"])
        try:
            fm = FaithfulnessMetric(model=model); fm.measure(tc); faith.append(fm.score)
            rm = AnswerRelevancyMetric(model=model); rm.measure(tc); rel.append(rm.score)
            hm = HallucinationMetric(model=model); hm.measure(tc); hall.append(hm.score)
        except Exception:
            continue
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None
    return {"available": True, "n": len(faith), "faithfulness": mean(faith),
            "answer_relevancy": mean(rel), "hallucination": mean(hall)}


def _safe_mean(df, col):
    try:
        return round(float(df[col].mean()), 4)
    except Exception:
        return None


def _make_deepeval_gemini():
    """Build a DeepEvalBaseLLM subclass backed by the Gemini judge. Defined
    inside a factory so the deepeval base class is only referenced when deepeval
    is installed."""
    from deepeval.models.base_model import DeepEvalBaseLLM

    from . import instrumented

    class _Gemini(DeepEvalBaseLLM):
        def load_model(self):
            return self

        def generate(self, prompt: str) -> str:
            return instrumented.generate("", prompt, model=C.GEMINI_JUDGE_MODEL,
                                         temperature=0.0).text

        async def a_generate(self, prompt: str) -> str:
            return self.generate(prompt)

        def get_model_name(self):
            return C.GEMINI_JUDGE_MODEL

    return _Gemini()
