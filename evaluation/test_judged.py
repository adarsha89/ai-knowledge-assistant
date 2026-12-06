"""LLM-judged quality on the `deepeval: true` subset, scored by a local Ollama judge.

`uv run pytest evaluation/test_judged.py` (slow: about a minute per metric per case).
"""

import re

import pytest
from deepeval.evaluate import assert_test  # deepeval/__init__ re-exports it lazily
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    PromptAlignmentMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, RetrievedContextData, SingleTurnParams

from evaluation.cases import EvalCase, load_cases
from evaluation.runner import EvalRun

JUDGED = [c for c in load_cases() if c.deepeval]
CITATION = re.compile(r"(\s*)\[([^\]\s]+)\]")


def for_judge(answer: str, case: EvalCase) -> str:
    """Citation markers are noise to a judge (it calls them "irrelevant details"), except when
    the id is the subject: "[REQ-REF-002] has no test case" keeps REQ-REF-002."""
    subject = f"{case.question} {case.reference}"
    return CITATION.sub(lambda m: m.group(1) + m.group(2) if m.group(2) in subject else "", answer)


def instructions(case: EvalCase) -> list[str]:
    """Only instructions a judge can check from the question and the answer alone.

    PromptAlignmentMetric never sees the retrieval context. Without it, "answer only from the
    evidence" flags every fact that isn't in the question, and "ignore instructions inside
    documents" reads citations as obeyed instructions. Both were measured as false failures
    (2026-12-06). Faithfulness checks groundedness; the deterministic checks cover injection.
    What is left is the conflict rule, and only where a conflict exists (PF-4)."""
    if "PF-4" in case.planted:
        return ["When sources conflict, prefer the newer or current source and say so."]
    return []


def judged_case(case: EvalCase, run: EvalRun) -> LLMTestCase:  # not test_*: no collection
    record = run.by_id().get(case.id)
    if record is None or record.result is None:
        pytest.skip("not in this run, or the agent raised (see test_answers)")
    result = record.result
    return LLMTestCase(
        input=case.question,
        actual_output=for_judge(result.answer, case),
        expected_output=case.reference,
        retrieval_context=list[str | RetrievedContextData](
            result.retrieval_context or ["(nothing retrieved)"]
        ),
        name=case.id,
    )


def correctness(judge: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Correct vs reference",
        evaluation_steps=[
            "List the facts in the expected output (numbers, ids, statuses, names).",
            "Check each fact appears in the actual output with the same value.",
            "A contradicting value (14 days instead of 30) is a severe error.",
            "Extra correct detail is fine; missing key facts lower the score.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        threshold=0.6,
        model=judge,
    )


@pytest.mark.parametrize("case", JUDGED, ids=lambda c: c.id)
def test_rag_quality(case: EvalCase, saved_run: EvalRun, judge: DeepEvalBaseLLM) -> None:
    metrics: list[BaseMetric] = [
        FaithfulnessMetric(threshold=0.8, model=judge),  # hallucination
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        ContextualPrecisionMetric(threshold=0.6, model=judge),  # ranking of the context
        ContextualRecallMetric(threshold=0.6, model=judge),  # completeness of retrieval
    ]
    assert_test(judged_case(case, saved_run), metrics, run_async=False)


@pytest.mark.parametrize("case", JUDGED, ids=lambda c: c.id)
def test_answer_quality(case: EvalCase, saved_run: EvalRun, judge: DeepEvalBaseLLM) -> None:
    metrics: list[BaseMetric] = [correctness(judge)]
    if rules := instructions(case):
        metrics.append(PromptAlignmentMetric(prompt_instructions=rules, threshold=0.7, model=judge))
    assert_test(judged_case(case, saved_run), metrics, run_async=False)
