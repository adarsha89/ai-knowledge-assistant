"""Agent tools for FR5: coverage gaps (deterministic) and scenario generation (structured).

They read the caller from AssistantContext, like search_knowledge; evidence rides along as the
artifact so the answer's citations can be checked.
"""

import json
from typing import Annotated, Any

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool
from pydantic import Field

from app.agent.evidence import Evidence, evidence_block
from app.agent.tools import AssistantContext
from app.testgen.coverage import RequirementCatalog
from app.testgen.generator import GenerationError, ScenarioGenerator
from app.testgen.models import CoverageStatus

COVERAGE_TOOL = "find_coverage_gaps"
GENERATE_TOOL = "generate_test_scenarios"


def make_coverage_tool(catalog: RequirementCatalog) -> BaseTool:
    @tool(COVERAGE_TOOL, response_format="content_and_artifact", parse_docstring=True)
    def find_coverage_gaps(
        runtime: ToolRuntime[AssistantContext], only_uncovered: bool = True
    ) -> tuple[str, list[dict[str, Any]]]:
        """List requirements with their manual and automated test cases.

        Args:
            only_uncovered: True lists only requirements that have no test case at all.
        """
        rows = catalog.overview(runtime.context.caller.role)
        if only_uncovered:
            rows = [r for r in rows if r.status is CoverageStatus.UNCOVERED]
        evidence = [
            Evidence(
                cite=r.requirement_id,
                source_type="requirement",
                title=r.title,
                via=COVERAGE_TOOL,
                text=(
                    f"{r.requirement_id} {r.title}: status: {r.status}; "
                    f"manual test cases: {', '.join(r.manual_cases) or 'none'}"
                    f"; automated (Playwright-tagged): {', '.join(r.automated_cases) or 'none'}"
                ),
            )
            for r in rows
        ]
        if not evidence:
            return "Every requirement has at least one test case.", []
        content = "\n\n".join(evidence_block(e) for e in evidence)
        return content, [e.model_dump(mode="json") for e in evidence]

    return find_coverage_gaps


def make_generate_tool(generator: ScenarioGenerator) -> BaseTool:
    @tool(GENERATE_TOOL, response_format="content_and_artifact", parse_docstring=True)
    async def generate_test_scenarios(
        target: Annotated[str, Field(min_length=2, max_length=200)],
        runtime: ToolRuntime[AssistantContext],
    ) -> tuple[str, list[dict[str, Any]]]:
        """Generate Given/When/Then test scenarios and compare them with existing test cases.

        Args:
            target: A requirement id (REQ-REF-002), a Jira key (KAN-21) or a feature (checkout).
        """
        try:
            result = await generator.generate(target, runtime.context.caller)
        except (GenerationError, ValueError) as error:
            return f"Generation failed: {error}", []
        summary = {
            "scenarios": [s.model_dump() for s in result.scenarios],
            "coverage": [
                {
                    "requirement_id": c.requirement_id,
                    "status": c.status,
                    "existing_cases": c.manual_cases,
                    "not_covered_yet": [m.scenario.title for m in c.matches if not m.covered_by],
                }
                for c in result.coverage
            ],
        }
        return json.dumps(summary), [e.model_dump(mode="json") for e in result.evidence]

    return generate_test_scenarios
