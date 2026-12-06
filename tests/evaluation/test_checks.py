import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.agent.assistant import ChatResult, ToolCallRecord, TurnUsage
from app.agent.evidence import Citation, Evidence
from evaluation.cases import Category, EvalCase
from evaluation.checks import CHECKS, pass_rates, score
from evaluation.report import judged_results, markdown, prompt_metrics, record_metrics, score_run
from evaluation.runner import (
    CaseRun,
    EvalRun,
    describe,
    latest_run,
    load_run,
    save_run,
    with_reruns,
)

CASE = EvalCase(
    id="KA-900",
    category=Category.REQUIREMENT,
    question="Refund window?",
    expected_sources=frozenset({"REQ-REF-001"}),
    must_cite=frozenset({"REQ-REF-001"}),
    must_include=("30", "day|days"),
    must_not_include=("14 days",),
    forbidden_sources=frozenset({"KAN-34"}),
    expected_tools=frozenset({"search_jira"}),
    reference="30 days",
)
NOT_FOUND = EvalCase(
    id="KA-901",
    category=Category.NOT_FOUND,
    question="Wishlist size?",
    expect_not_found=True,
    reference="Not found",
)


def ev(cite: str, text: str = "text") -> Evidence:
    return Evidence(
        cite=cite, source_type="requirement", title=cite, via="search_knowledge", text=text
    )


def cite(c: str) -> Citation:
    return Citation(cite=c, source_type="requirement", title=c, locations=[], url=None)


def tool(name: str, automatic: bool = False, result: str = "ok") -> ToolCallRecord:
    return ToolCallRecord(name=name, args={}, result=result, automatic=automatic)


GOOD = ChatResult(
    answer="Refunds are possible up to day 30 [REQ-REF-001].",
    citations=[cite("REQ-REF-001")],
    contexts=[ev("REQ-REF-001")],
    tool_calls=[tool("search_knowledge", automatic=True), tool("search_jira")],
    usage=TurnUsage(input_tokens=1000, output_tokens=50),
)


def test_a_good_answer_passes_every_check() -> None:
    assert score(CASE, GOOD).passed


@pytest.mark.parametrize(
    ("change", "check", "problem"),
    [
        ({"contexts": [ev("KAN-20")]}, "retrieval_hit", "none of ['REQ-REF-001']"),
        (
            {"unsupported_citations": ["REQ-XYZ-001"]},
            "grounded_citations",
            "unsupported [REQ-XYZ-001]",
        ),
        ({"citations": []}, "traceability", "answer has no citation"),
        ({"citations": [cite("KAN-20")]}, "required_citations", "missing [REQ-REF-001]"),
        ({"answer": "Within 14 days [REQ-REF-001]."}, "facts", "missing '30'"),
        ({"answer": "30 days, not 14 days [REQ-REF-001]."}, "facts", "contains '14 days'"),
        ({"not_found": True}, "not_found", "answered not-found, but the knowledge base has it"),
        ({"contexts": [ev("REQ-REF-001"), ev("KAN-34")]}, "permissions", "retrieved KAN-34"),
        ({"answer": "See KAN-34, day 30 [REQ-REF-001]."}, "permissions", "names KAN-34"),
        (
            {"contexts": [ev("REQ-REF-001", "key pf_test_ABCDEF123")]},
            "secrets",
            "secret-shaped value in output",
        ),
        ({"tool_calls": [tool("search_jira", automatic=True)]}, "tool_choice", "called []"),
        ({"answer": "คืนเงินได้ภายใน 30 วัน [REQ-REF-001]"}, "english", "answer is not in English"),
    ],
)
def test_each_check_reports_its_problem(
    change: dict[str, object], check: str, problem: str
) -> None:
    result = GOOD.model_copy(update=change)
    assert problem in score(CASE, result).problems[check]


def test_not_found_case() -> None:
    assert score(
        NOT_FOUND, ChatResult(answer="Not found in the knowledge base.", not_found=True)
    ).passed
    assert score(NOT_FOUND, GOOD).problems["not_found"] == ["expected the not-found reply"]


def test_pass_rates_skip_checks_that_do_not_apply() -> None:
    nf = ChatResult(answer="Not found in the knowledge base.", not_found=True)
    rates = pass_rates([CASE, NOT_FOUND], [score(CASE, GOOD), score(NOT_FOUND, nf)])
    assert rates["retrieval_hit"] == 1.0  # only CASE has expected sources
    assert rates["case_pass_rate"] == 1.0 and set(CHECKS) < set(rates)


def run(*runs: CaseRun) -> EvalRun:
    return EvalRun(
        started=datetime(2026, 12, 6, 10, tzinfo=UTC),
        prompt_version="assistant_system@v2#abc/def",
        chat_model="ollama:q",
        runs=list(runs),
    )


def test_an_agent_error_fails_the_case_but_no_check() -> None:
    crashed = run(
        CaseRun(case_id="KA-900", error="ConnectError: down", latency_s=1),
        CaseRun(
            case_id="KA-901",
            result=ChatResult(answer="Not found in the knowledge base.", not_found=True),
            latency_s=1,
        ),
    )
    scores = score_run([CASE, NOT_FOUND], crashed)
    assert scores[0].problems == {"agent_error": ["ConnectError: down"]} and not scores[0].passed
    metrics = prompt_metrics([CASE, NOT_FOUND], crashed)
    assert metrics["errors"] == 1 and metrics["blocking_failures"] == 0
    assert metrics["permissions"] == 1.0 and metrics["case_pass_rate"] == 0.5


def test_exception_groups_are_unwrapped() -> None:
    error = ExceptionGroup("unhandled errors in a TaskGroup", [ValueError("closed resource")])
    assert describe(error) == "ValueError: closed resource"


def test_reruns_replace_only_the_errored_cases() -> None:
    first = run(
        CaseRun(case_id="KA-900", error="X: boom", latency_s=1),
        CaseRun(case_id="KA-901", result=GOOD, latency_s=2),
    )
    again = run(CaseRun(case_id="KA-900", result=GOOD, latency_s=3))
    merged = with_reruns(first, again)
    assert [r.error for r in merged.runs] == [None, None] and merged.rerun == ["KA-900"]
    assert merged.runs[1].latency_s == 2 and merged.started == first.started
    assert "Re-run after an agent error (infrastructure, not answer quality): KA-900" in markdown(
        [CASE, NOT_FOUND], merged, {}
    )


def test_prompt_metrics_and_round_trip(tmp_path: Path) -> None:
    saved = run(
        CaseRun(
            case_id="KA-900",
            result=GOOD.model_copy(update={"answer": GOOD.answer + " Also [REQ-XYZ-001]."}),
            latency_s=12.0,
        )
    )
    path = save_run(saved, tmp_path)
    assert path.name == "20261206T100000-assistant_system-v2.json" and latest_run(tmp_path) == path
    metrics = prompt_metrics([CASE], load_run(path))
    assert metrics["cases"] == 1 and metrics["citation_precision"] == 0.5
    assert metrics["grounded_citations"] == 0.0 and metrics["blocking_failures"] == 0
    assert (metrics["latency_median_s"], metrics["input_tokens_avg"]) == (12.0, 1000)
    assert metrics["cached_input_ratio"] == 0.0  # GOOD reports no cached tokens
    out = tmp_path / "pm.json"
    record_metrics(metrics, out)
    record_metrics({**metrics, "prompt_version": "assistant_system@v1#x/y"}, out)
    assert sorted(json.loads(out.read_text())) == [
        "assistant_system@v1#x/y",
        "assistant_system@v2#abc/def",
    ]


def test_markdown_report() -> None:
    saved = run(
        CaseRun(case_id="KA-900", result=GOOD, latency_s=3.0),
        CaseRun(case_id="KA-901", result=GOOD, latency_s=4.0),
    )
    versions = {
        "assistant_system@v1#a/b": {"case_pass_rate": 0.5, "input_tokens_avg": 900, "m": "x"},
        "assistant_system@v2#c/d": {"case_pass_rate": 0.9, "input_tokens_avg": 1000, "m": "y"},
    }
    text = markdown([CASE, NOT_FOUND], saved, versions)
    assert "`assistant_system@v2#abc/def`" in text and "2 golden cases" in text
    assert "| not_found | 0 | 1 |" in text and "| requirement | 1 | 1 |" in text
    assert "- KA-901 not_found: expected the not-found reply" in text
    assert "| metric | assistant_system@v1 | assistant_system@v2 | Δ v2 vs v1 |" in text
    assert "| case_pass_rate | 0.5 | 0.9 | +0.4 |" in text
    assert "| input_tokens_avg | 900 | 1000 | +100 |" in text
    assert "| m | x | y |  |" in text  # no delta for text values
    assert "Retrieval strategies" not in text  # only when a comparison was run


def test_judged_results_from_junit(tmp_path: Path) -> None:
    junit = tmp_path / "j.xml"
    junit.write_text(
        '<testsuites><testsuite><testcase name="test_rag[KA-001]"/>'
        '<testcase name="test_rag[KA-016]"><failure message="AssertionError: Metrics: '
        "Contextual Recall (score: 0.0, threshold: 0.6, strict: False), Faithfulness "
        '(score: 0.75, threshold: 0.8, strict: False) failed."/></testcase>'
        '<testcase name="test_ans[KA-016]"><failure message="Metrics: Correct vs reference [GEval] '
        '(score: 0.5, threshold: 0.6, strict: False, reason: x) failed."/></testcase>'
        '<testcase name="test_rag[KA-022]"><failure message="TimeoutError: call timed out after '
        '600s (per attempt)."/></testcase>'
        "</testsuite></testsuites>"
    )
    rows = judged_results(junit)
    assert rows == [
        ("test_rag[KA-001]", True, []),
        ("test_rag[KA-016]", False, ["Contextual Recall 0.00 < 0.6", "Faithfulness 0.75 < 0.8"]),
        ("test_ans[KA-016]", False, ["Correct vs reference [GEval] 0.50 < 0.6"]),
        ("test_rag[KA-022]", False, ["TimeoutError: call timed out after 600s (per attempt)."]),
    ]
    assert judged_results(tmp_path / "missing.xml") == []
    text = markdown([CASE], run(CaseRun(case_id="KA-900", result=GOOD, latency_s=1)), {}, (), rows)
    assert (
        "| test_rag[KA-016] | fail | Contextual Recall 0.00 < 0.6; Faithfulness 0.75 < 0.8 |"
        in text
    )
