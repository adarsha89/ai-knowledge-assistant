"""Composition root for the agent and the API: real model, retriever, services, prompt."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass

from app.agent.assistant import KnowledgeAgent
from app.config import Settings
from app.ingestion.__main__ import run as run_ingestion
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases
from app.ingestion.metadata import SourceType
from app.ingestion.pipeline import Summary
from app.llm import get_chat_model, get_embeddings
from app.mcp.server import Services
from app.mcp.wiring import open_services
from app.observability import build_tracer
from app.prompts.registry import get_prompt
from app.retrieval.service import build_retriever
from app.testgen.coverage import RequirementCatalog, cosine_similarity
from app.testgen.generator import ScenarioGenerator
from app.testgen.tools import make_coverage_tool, make_generate_tool


@dataclass
class AssistantRuntime:
    """What the API serves: the agent, the services behind it, and re-ingestion."""

    agent: KnowledgeAgent
    services: Services
    settings: Settings
    catalog: RequirementCatalog
    generator: ScenarioGenerator

    async def reingest(self, sources: Sequence[SourceType]) -> list[Summary]:
        # Ingestion embeds synchronously: run it on its own loop in a worker thread so the
        # API keeps answering. Then swap in a retriever with a fresh BM25 snapshot.
        summaries = await asyncio.to_thread(
            asyncio.run, run_ingestion(list(sources), self.settings)
        )
        self.agent.use_retriever(await asyncio.to_thread(build_retriever, self.settings))
        return summaries


@asynccontextmanager
async def open_runtime(settings: Settings) -> AsyncIterator[AssistantRuntime]:
    """Fails fast at startup: bad prompt vars, a missing/mismatched index, a missing repo."""
    prompt = get_prompt("assistant_system", settings.prompt_version).render(settings.prompt_vars)
    scenario_prompt = get_prompt("scenario_generation", settings.scenario_prompt_version).render()
    retriever = await asyncio.to_thread(build_retriever, settings)
    model = get_chat_model(settings)
    catalog = RequirementCatalog(
        read_requirements(settings.requirements_dir), read_test_cases(settings.test_cases_csv)
    )
    generator = ScenarioGenerator(
        model,
        retriever,
        catalog,
        cosine_similarity(get_embeddings(settings).embed_documents),
        scenario_prompt,
        k=settings.scenario_k,
        threshold=settings.coverage_threshold,
    )
    tracer = build_tracer(settings)  # NoopTracer unless APP_TRACING_ENABLED=true
    async with open_services(settings) as services:
        agent = KnowledgeAgent(
            model,
            retriever,
            services,
            prompt,
            k=settings.retrieval_k,
            recursion_limit=settings.agent_recursion_limit,
            extra_tools=[make_coverage_tool(catalog), make_generate_tool(generator)],
            tracer=tracer,
        )
        try:
            yield AssistantRuntime(agent, services, settings, catalog, generator)
        finally:
            tracer.flush()  # queued spans and scores are exported before exit
