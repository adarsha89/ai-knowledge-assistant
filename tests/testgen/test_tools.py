from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from app.agent.assistant import KnowledgeAgent
from app.mcp.server import Services
from app.prompts.registry import get_prompt
from app.testgen.models import ScenarioSet
from app.testgen.tools import make_coverage_tool, make_generate_tool
from tests.support import QA, StructuredScript, StubRetriever, call, script, structured
from tests.testgen.test_generator import CATALOG, EVIDENCE, generator, scenario


def agent(model: BaseChatModel, services: Services, extra: list[BaseTool]) -> KnowledgeAgent:
    return KnowledgeAgent(
        model, StubRetriever(), services, get_prompt().render(), extra_tools=extra
    )


async def test_coverage_gaps_are_evidence_the_answer_can_cite(services: Services) -> None:
    model = script(
        call("find_coverage_gaps"), AIMessage("REQ-REF-002 has no test case [REQ-REF-002].")
    )
    result = await agent(model, services, [make_coverage_tool(CATALOG)]).chat(
        "Which requirements have no test cases?", session_id="s", caller=QA
    )
    assert [c.cite for c in result.citations] == [
        "REQ-REF-002"
    ] and not result.unsupported_citations
    assert "manual test cases: none" in result.tool_calls[1].result


async def test_generation_tool_returns_scenarios_and_coverage(services: Services) -> None:
    gen_model = StructuredScript(
        messages=iter([]),
        outputs=[structured(ScenarioSet(scenarios=[scenario("Rejected refund shows its reason")]))],
    )
    model = script(
        call("generate_test_scenarios", target="REQ-REF-002"),
        AIMessage("One scenario [REQ-REF-002]."),
    )
    gen = generator(gen_model, StubRetriever(EVIDENCE))
    result = await agent(model, services, [make_generate_tool(gen)]).chat(
        "Generate test scenarios for REQ-REF-002", session_id="s", caller=QA
    )
    tool = result.tool_calls[1]
    assert '"not_covered_yet": ["Rejected refund shows its reason"]' in tool.result
    assert [c.cite for c in result.citations] == ["REQ-REF-002"]


async def test_generation_failure_is_reported_to_the_model(services: Services) -> None:
    model = script(
        call("generate_test_scenarios", target="teleportation"),
        AIMessage("Not found in the knowledge base."),
    )
    gen = generator(StructuredScript(messages=iter([])), StubRetriever())
    result = await agent(model, services, [make_generate_tool(gen)]).chat(
        "x scenarios", session_id="s", caller=QA
    )
    assert result.tool_calls[1].result.startswith("Generation failed: no evidence")
