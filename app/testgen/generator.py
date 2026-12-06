"""FR5: scenarios for a requirement, ticket or feature, as validated structured data.

The model returns a `ScenarioSet` (structured output). Code then checks traceability: every
requirement id must be known AND present in the evidence the model was given. One retry
with the errors; anything still invalid is rejected with a reason, never silently kept.
"""

import asyncio
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from app.agent.evidence import Evidence, chunk_evidence, evidence_block
from app.agent.tools import Retriever
from app.domain.corpus import Requirement
from app.domain.permissions import Caller
from app.prompts.registry import RenderedPrompt
from app.retrieval.filters import SearchFilters
from app.services.test_case_writer import TestCaseDraft
from app.testgen.coverage import RequirementCatalog, Similarity, compare
from app.testgen.models import Rejected, RequirementCoverage, Scenario, ScenarioSet

_REQ = re.compile(r"\bREQ-[A-Z]{3,4}-\d{3}\b")


class GenerationResult(BaseModel):
    target: str
    scenarios: list[Scenario]
    rejected: list[Rejected]
    coverage: list[RequirementCoverage]
    evidence: list[Evidence]
    attempts: int
    prompt_version: str


class GenerationError(Exception):
    """The model returned nothing usable, even after a retry."""


class ScenarioGenerator:
    def __init__(
        self,
        model: BaseChatModel,
        retriever: Retriever,
        catalog: RequirementCatalog,
        similarity: Similarity,
        prompt: RenderedPrompt,
        *,
        k: int = 8,
        threshold: float = 0.95,
    ) -> None:
        self._structured = model.with_structured_output(ScenarioSet, include_raw=True)
        self._retriever, self._catalog = retriever, catalog
        self._similarity, self._prompt, self._k, self._threshold = similarity, prompt, k, threshold

    async def generate(self, target: str, caller: Caller) -> GenerationResult:
        target = target.strip()
        if not 2 <= len(target) <= 200:
            raise ValueError("target must be 2-200 characters")
        known = self._catalog.requirements(caller.role)  # ids this caller may see
        evidence = await self._evidence(target, caller, known)
        if not evidence:
            raise GenerationError(f"no evidence found for {target!r}")
        in_evidence = {i for e in evidence for i in _REQ.findall(f"{e.cite} {e.title} {e.text}")}
        messages: list[BaseMessage] = [
            SystemMessage(self._prompt.text),
            HumanMessage(
                "\n\n".join(evidence_block(e) for e in evidence) + f"\n\nTarget: {target}"
            ),
        ]
        scenarios: list[Scenario] = []
        rejected: list[Rejected] = []
        attempts = 0
        for attempts in (1, 2):
            raw, parsed, problem = await self._ask(messages)
            if parsed is not None:
                scenarios, rejected = _check(parsed, known, in_evidence)
                if not rejected:
                    break
                problem = "; ".join(f"{r.scenario.title!r}: {r.reason}" for r in rejected)
            if attempts == 2:
                break
            # One retry: show the model what was wrong with its own answer.
            messages += [raw, HumanMessage(f"Fix these problems and answer again: {problem}")]
        if not scenarios:
            raise GenerationError(f"no valid scenarios for {target!r} after {attempts} attempts")
        targeted = sorted({r for s in scenarios for r in s.requirement_ids})
        coverage = [
            compare(known[r], scenarios, self._catalog.cases, self._similarity, self._threshold)
            for r in targeted
        ]
        return GenerationResult(
            target=target,
            scenarios=scenarios,
            rejected=rejected,
            coverage=coverage,
            evidence=evidence,
            attempts=attempts,
            prompt_version=self._prompt.version_id,
        )

    async def _evidence(
        self, target: str, caller: Caller, known: Mapping[str, Requirement]
    ) -> list[Evidence]:
        query = target
        requirement = known.get(target.upper())
        if requirement is not None:  # a requirement id: search by its title too
            query = f"{requirement.id} {requirement.title}"
        result = await asyncio.to_thread(
            self._retriever.search, query, role=caller.role, filters=SearchFilters(), k=self._k
        )
        return [chunk_evidence(c, "generate") for c in result.chunks]

    async def _ask(self, messages: list[BaseMessage]) -> tuple[AIMessage, ScenarioSet | None, str]:
        out: dict[str, Any] = await self._structured.ainvoke(messages)  # type: ignore[assignment]
        raw = out.get("raw")
        raw = raw if isinstance(raw, AIMessage) else AIMessage(str(raw or ""))
        parsed = out.get("parsed")
        if isinstance(parsed, ScenarioSet):
            return raw, parsed, ""
        error = out.get("parsing_error")
        if isinstance(error, ValidationError):
            return raw, None, f"the output does not match the schema: {error.errors()[:3]}"
        return raw, None, f"the output could not be parsed: {error}"


def _check(
    parsed: ScenarioSet, known: Mapping[str, Requirement], in_evidence: set[str]
) -> tuple[list[Scenario], list[Rejected]]:
    good: list[Scenario] = []
    bad: list[Rejected] = []
    titles: set[str] = set()
    for s in parsed.scenarios:
        unknown = [r for r in s.requirement_ids if r not in known]
        unsupported = [r for r in s.requirement_ids if r not in in_evidence]
        if unknown:
            bad.append(Rejected(scenario=s, reason=f"unknown requirement ids {unknown}"))
        elif unsupported:
            bad.append(Rejected(scenario=s, reason=f"ids not in the evidence {unsupported}"))
        elif s.title.lower() in titles:
            bad.append(Rejected(scenario=s, reason="duplicate title"))
        else:
            titles.add(s.title.lower())
            good.append(s)
    return good, bad


def to_drafts(
    scenarios: Sequence[Scenario], requirements: Mapping[str, Requirement]
) -> list[TestCaseDraft]:
    """Generated scenarios → create_test_cases drafts (still need a person's approval)."""
    drafts = []
    for s in scenarios:
        story = requirements[s.requirement_ids[0]].jira[0]  # the requirement's story
        drafts.append(
            TestCaseDraft(
                title=s.title,
                story_key=story,
                requirement_ids=s.requirement_ids,
                type=s.type,
                priority=s.priority,
                preconditions=s.given,
                steps=[s.when],
                expected_result=s.then,
            )
        )
    return drafts
