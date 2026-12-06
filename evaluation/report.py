"""Score a saved run: per-case problems, pass rates per check, and prompt metrics per version."""

import json
import re
import statistics
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.agent.assistant import ChatResult
from app.agent.evidence import resolve_citations
from app.config import PROJECT_ROOT
from app.retrieval.evaluation import StrategyReport
from evaluation.cases import EvalCase
from evaluation.checks import AGENT_ERROR, BLOCKING, CaseScore, pass_rates, score
from evaluation.runner import EvalRun

PROMPT_METRICS = PROJECT_ROOT / "reports" / "prompt-metrics.json"


def resolved(result: ChatResult) -> ChatResult:
    """Citations re-resolved with the current parser: a saved run benefits from parser fixes
    without re-running the model (the answer and the evidence are what the model produced)."""
    citations, unsupported = resolve_citations(result.answer, result.contexts)
    return result.model_copy(update={"citations": citations, "unsupported_citations": unsupported})


def score_run(cases: Sequence[EvalCase], run: EvalRun) -> list[CaseScore]:
    by_id = run.by_id()
    scores = []
    for case in cases:
        record = by_id.get(case.id)
        if record is None:
            continue
        if record.result is None:  # the agent raised: every check fails
            # A crash says nothing about leaks or facts: it fails the case, not every check.
            scores.append(CaseScore(case.id, {AGENT_ERROR: [record.error or "error"]}))
        else:
            scores.append(score(case, resolved(record.result)))
    return scores


def prompt_metrics(cases: Sequence[EvalCase], run: EvalRun) -> dict[str, Any]:
    """The numbers that decide whether a prompt version is better: quality, cost, latency."""
    ran = [c for c in cases if c.id in run.by_id()]
    scores = score_run(ran, run)
    results: list[ChatResult] = [resolved(r.result) for r in run.runs if r.result]
    supported = sum(len(r.citations) for r in results)
    unsupported = sum(len(r.unsupported_citations) for r in results)
    latencies = sorted(r.latency_s for r in run.runs)
    return {
        "prompt_version": run.prompt_version,
        "chat_model": run.chat_model,
        "run_started": run.started.isoformat(),
        "cases": len(scores),
        "errors": sum(r.error is not None for r in run.runs),
        **{k: round(v, 3) for k, v in pass_rates(ran, scores).items()},
        "citation_precision": round(supported / (supported + unsupported), 3)
        if supported + unsupported
        else 1.0,
        "blocking_failures": sum(bool(s.problems.get(b)) for s in scores for b in BLOCKING),
        "latency_median_s": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_max_s": round(latencies[-1], 1) if latencies else 0.0,
        "input_tokens_avg": round(statistics.mean(r.usage.input_tokens for r in results))
        if results
        else 0,
        "output_tokens_avg": round(statistics.mean(r.usage.output_tokens for r in results))
        if results
        else 0,
        # Share of prompt tokens served from the provider's prefix cache (0 on Ollama, which
        # reuses its KV cache without reporting it): the payoff of the static-first layout.
        "cached_input_ratio": round(
            sum(r.usage.cached_input_tokens for r in results)
            / sum(r.usage.input_tokens for r in results),
            3,
        )
        if sum(r.usage.input_tokens for r in results)
        else 0.0,
    }


def record_metrics(metrics: dict[str, Any], path: Path = PROMPT_METRICS) -> None:
    """One entry per prompt version (the latest run wins), so versions sit side by side."""
    data = json.loads(path.read_text()) if path.exists() else {}
    data[metrics["prompt_version"]] = metrics
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def problem_lines(scores: Sequence[CaseScore]) -> list[str]:
    return [
        f"{s.case_id} {name}: {'; '.join(problems)}"
        for s in scores
        for name, problems in s.problems.items()
        if problems
    ]


REPORT = PROJECT_ROOT / "reports" / "eval-report.md"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(str(c) for c in row) + " |" for row in rows),
    ]


def _delta(before: object, after: object) -> str:
    """Signed change for numbers; blank for text (model names, timestamps) and booleans."""
    numbers = (int, float)
    if isinstance(before, bool) or isinstance(after, bool):
        return ""
    if not (isinstance(before, numbers) and isinstance(after, numbers)):
        return ""
    change = after - before
    return f"{change:+.3f}".rstrip("0").rstrip(".") if isinstance(change, float) else f"{change:+d}"


_METRIC = re.compile(r"([A-Z][\w ]+?(?: \[\w+\])?) \(score: ([\d.]+), threshold: ([\d.]+)")


def judged_results(junit: Path) -> list[tuple[str, bool, list[str]]]:
    """(test id, passed, failed metrics "Name score < threshold") from a judged pytest run."""
    if not junit.exists():
        return []
    rows = []
    for case in ET.parse(junit).getroot().iter("testcase"):  # noqa: S314 - our own file
        failure = case.find("failure")
        message = failure.get("message", "") if failure is not None else ""
        failed = [f"{n} {float(v):.2f} < {t}" for n, v, t in _METRIC.findall(message)]
        if failure is not None and not failed:  # a judge timeout or crash, not a low score
            failed = [message.split("\n")[0][:80]]
        rows.append((case.get("name", "?"), failure is None, failed))
    return rows


def markdown(
    cases: Sequence[EvalCase],
    run: EvalRun,
    versions: dict[str, dict[str, Any]],
    strategies: Sequence[StrategyReport] = (),
    judged: Sequence[tuple[str, bool, list[str]]] = (),
) -> str:
    """The evaluation report: one run in detail, plus prompt versions and retrieval side by side."""
    ran = [c for c in cases if c.id in run.by_id()]
    scores = score_run(ran, run)
    metrics = prompt_metrics(cases, run)
    lines = [
        "# Evaluation report — AI Knowledge Assistant",
        "",
        f"Run {run.started:%Y-%m-%d %H:%M} UTC · `{run.prompt_version}` · `{run.chat_model}` · "
        f"{len(scores)} golden cases",
        "",
        *(
            [
                f"Re-run after an agent error (infrastructure, not answer quality): "
                f"{', '.join(run.rerun)}",
                "",
            ]
            if run.rerun
            else []
        ),
        "## Summary",
        "",
        *_table(
            ["metric", "value"],
            [(k, v) for k, v in metrics.items() if k not in ("prompt_version", "run_started")],
        ),
        "",
        "## Pass rate per category",
        "",
    ]
    by_category: dict[str, list[bool]] = {}
    for case, s in zip(ran, scores, strict=True):
        by_category.setdefault(case.category, []).append(s.passed)
    lines += _table(
        ["category", "passed", "cases"],
        [(c, sum(v), len(v)) for c, v in sorted(by_category.items())],
    )
    lines += ["", "## Failures", ""]
    lines += [f"- {p}" for p in problem_lines(scores)] or ["None."]
    if versions:
        keys = sorted({k for m in versions.values() for k in m} - {"prompt_version"})
        names = [v.split("#")[0] for v in versions]
        rows = [[k, *(m.get(k, "") for m in versions.values())] for k in keys]
        header = ["metric", *names]
        if len(versions) > 1:  # what the latest version changed, metric by metric
            header.append(f"Δ {names[-1].split('@')[-1]} vs {names[-2].split('@')[-1]}")
            for row in rows:
                row.append(_delta(row[-2], row[-1]))
        lines += ["", "## Prompt versions", "", *_table(header, rows)]
    if judged:
        lines += [
            "",
            "## LLM-judged (DeepEval, local judge)",
            "",
            *_table(
                ["test", "result", "failed metrics"],
                [
                    (name, "pass" if ok else "fail", "; ".join(failed))
                    for name, ok, failed in judged
                ],
            ),
        ]
    if strategies:
        lines += [
            "",
            "## Retrieval strategies (retrieval golden set)",
            "",
            *_table(
                ["strategy", "hit@k", "recall", "MRR", "leaks", "seconds"],
                [
                    (
                        s.strategy,
                        f"{s.hit_rate:.2f}",
                        f"{s.recall:.2f}",
                        f"{s.mrr:.2f}",
                        s.leaks,
                        f"{s.seconds:.1f}",
                    )
                    for s in strategies
                ],
            ),
        ]
    return "\n".join(lines) + "\n"
