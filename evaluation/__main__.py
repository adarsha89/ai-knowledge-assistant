"""`uv run python -m evaluation run [--ids KA-001 ...] [--prompt-version v1]` (real model),
`... score [RUN.json]` (re-score a saved run), `... compare` (prompt metrics per version) and
`... report [RUN.json]` (reports/eval-report.md, with the retrieval strategy comparison).
"""

import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.retrieval.__main__ import GOLDEN as RETRIEVAL_GOLDEN
from app.retrieval.evaluation import evaluate, load_golden
from app.retrieval.hybrid import Strategy
from app.retrieval.service import build_retriever
from evaluation.cases import load_cases
from evaluation.report import (
    PROMPT_METRICS,
    REPORT,
    judged_results,
    markdown,
    problem_lines,
    prompt_metrics,
    record_metrics,
    score_run,
)
from evaluation.runner import (
    RUNS_DIR,
    CaseRun,
    EvalRun,
    latest_run,
    load_run,
    run_cases,
    save_run,
    with_reruns,
)


def show(run: EvalRun) -> None:
    cases = load_cases()
    metrics = prompt_metrics(cases, run)
    if len(run.runs) == len(cases):  # only a full run speaks for a prompt version
        record_metrics(metrics)
    else:
        print(f"partial run ({len(run.runs)}/{len(cases)} cases): prompt metrics not recorded")
    for line in problem_lines(score_run(cases, run)):
        print("FAIL", line)
    print()
    for key, value in metrics.items():
        print(f"{key:22} {value}")


def write_report(run: EvalRun, *, retrieval: bool) -> None:
    strategies = []
    if retrieval:  # needs the index and the reranker model: local or the evals runner
        k = get_settings().retrieval_k
        retriever = build_retriever(get_settings())
        golden = load_golden(RETRIEVAL_GOLDEN)
        strategies = [evaluate(retriever, golden, s, k) for s in Strategy]
    versions = json.loads(PROMPT_METRICS.read_text()) if PROMPT_METRICS.exists() else {}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    judged = judged_results(REPORT.parent / "eval-junit.xml")  # pytest evaluation --junitxml
    REPORT.write_text(markdown(load_cases(), run, versions, strategies, judged))
    print(f"wrote {REPORT}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--ids", nargs="+")
    run.add_argument("--category", action="append")
    run.add_argument("--prompt-version")
    run.add_argument(
        "--rerun-errors",
        type=Path,
        metavar="RUN.json",
        help="re-run only the cases that raised in RUN.json; save a new full run",
    )
    scored = sub.add_parser("score")
    scored.add_argument("path", nargs="?", type=Path)
    sub.add_parser("compare")
    report = sub.add_parser("report")
    report.add_argument("path", nargs="?", type=Path)
    report.add_argument("--no-retrieval", action="store_true", help="skip strategy comparison")
    args = parser.parse_args()

    if args.command == "run":
        settings = get_settings()
        if args.prompt_version:
            settings = settings.model_copy(update={"prompt_version": args.prompt_version})
        original = load_run(args.rerun_errors) if args.rerun_errors else None
        if original:
            errored = {r.case_id for r in original.runs if r.error}
            args.ids = sorted(errored) or ["-none-"]
            version = original.prompt_version.split("@")[1].split("#")[0]
            settings = settings.model_copy(update={"prompt_version": version})
        cases = [
            c
            for c in load_cases()
            if (not args.ids or c.id in args.ids)
            and (not args.category or c.category in args.category)
        ]

        def progress(r: CaseRun) -> None:
            state = "ERROR " + (r.error or "") if r.error else "ok"
            print(f"{r.case_id} {r.latency_s:6.1f}s {state}", flush=True)

        result = asyncio.run(run_cases(cases, settings, progress))
        if original:
            result = with_reruns(original, result)
        partial = len(result.runs) < len(load_cases())  # kept apart: latest_run() stays full
        print(f"saved {save_run(result, RUNS_DIR / 'partial' if partial else RUNS_DIR)}\n")
        show(result)
    elif args.command in ("score", "report"):
        path = args.path or latest_run()
        if path is None:
            raise SystemExit("no saved run: `python -m evaluation run` first")
        if args.command == "score":
            show(load_run(path))
        else:
            write_report(load_run(path), retrieval=not args.no_retrieval)
    else:
        if not PROMPT_METRICS.exists():
            raise SystemExit("no prompt metrics yet")
        data = json.loads(PROMPT_METRICS.read_text())
        keys = sorted({k for m in data.values() for k in m} - {"prompt_version"})
        print(f"{'metric':22} " + " ".join(f"{v.split('#')[0]:>22}" for v in data))
        for k in keys:
            print(f"{k:22} " + " ".join(f"{str(m.get(k, '')):>22}" for m in data.values()))


if __name__ == "__main__":
    main()
