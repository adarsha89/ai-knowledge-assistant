"""Run golden cases through the real agent (real model, MCP services, index) and save them.

A saved run is the unit everything else reads: deterministic scoring, prompt metrics per
version and the DeepEval suite all score the same answers, so the slow part runs once.
"""

import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.agent.assistant import ChatResult
from app.agent.wiring import open_runtime
from app.config import PROJECT_ROOT, Settings
from app.domain.permissions import Caller
from evaluation.cases import EvalCase

RUNS_DIR = PROJECT_ROOT / "reports" / "eval"


class CaseRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    result: ChatResult | None = None
    error: str | None = None  # the agent raised: the case fails every check
    latency_s: float


class EvalRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    started: datetime
    prompt_version: str  # the full id: assistant_system@v2#<template hash>/<values hash>
    chat_model: str
    runs: list[CaseRun]
    rerun: list[str] = []  # cases re-run after an agent error (`run --rerun-errors`)

    def by_id(self) -> dict[str, CaseRun]:
        return {r.case_id: r for r in self.runs}


def describe(error: BaseException) -> str:
    """The leaf cause: "ExceptionGroup: unhandled errors in a TaskGroup" alone says nothing."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return f"{type(error).__name__}: {error}"[:500]


def with_reruns(original: EvalRun, again: EvalRun) -> EvalRun:
    """The original run with the re-run cases replaced; which ones is recorded."""
    fresh = again.by_id()
    return original.model_copy(
        update={
            "runs": [fresh.get(r.case_id, r) for r in original.runs],
            "rerun": sorted({*original.rerun, *fresh}),
        }
    )


async def run_cases(
    cases: Sequence[EvalCase],
    settings: Settings,
    progress: Callable[[CaseRun], None] = lambda _: None,
) -> EvalRun:
    started = datetime.now(UTC)
    runs: list[CaseRun] = []
    version = ""
    async with open_runtime(settings) as runtime:
        for case in cases:
            start = time.perf_counter()
            try:
                result = await runtime.agent.chat(
                    case.question,
                    session_id=f"eval-{case.id}-{uuid.uuid4().hex[:6]}",  # no shared memory
                    caller=Caller(settings.mcp_user, case.role),
                )
                version = version or result.prompt_version
                run = CaseRun(case_id=case.id, result=result, latency_s=time.perf_counter() - start)
            except Exception as error:  # noqa: BLE001 - one broken case must not stop the run
                run = CaseRun(
                    case_id=case.id,
                    error=describe(error),
                    latency_s=time.perf_counter() - start,
                )
            runs.append(run)
            progress(run)
    return EvalRun(
        started=started,
        prompt_version=version or f"assistant_system@{settings.prompt_version}",
        chat_model=f"{settings.llm_provider}:{settings.chat_model}",
        runs=runs,
    )


def save_run(run: EvalRun, directory: Path = RUNS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    version = run.prompt_version.split("#")[0].replace("@", "-")
    path = directory / f"{run.started:%Y%m%dT%H%M%S}-{version}.json"
    path.write_text(run.model_dump_json(indent=2))
    return path


def load_run(path: Path) -> EvalRun:
    return EvalRun.model_validate_json(path.read_text())


def latest_run(directory: Path = RUNS_DIR) -> Path | None:
    runs = sorted(directory.glob("*.json")) if directory.exists() else []
    return runs[-1] if runs else None
