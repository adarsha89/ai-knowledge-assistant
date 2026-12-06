"""Scripted run of the requirements' example questions: `uv run python -m app.agent`.

Runs against the real model, index and (recorded or live) sources as APP_MCP_USER /
APP_MCP_ROLE. Prints each answer with its citations, tools and timing.
"""

import argparse
import asyncio
import sys
import time
import uuid

from app.agent.assistant import ChatResult
from app.agent.wiring import open_runtime
from app.config import get_settings
from app.domain.permissions import Caller, Role
from app.prompts.cli import collect_values
from app.prompts.registry import get_prompt

EXAMPLE_QUESTIONS = (
    "What is the payment processing workflow?",
    "Which APIs are involved in checkout?",
    "What are the validation rules for refunds?",
    "Which modules may be affected if the payment status API changes?",
    "Which requirements have no test cases?",
    "Which automated Playwright tests cover the cart?",
    "What is the company's parental leave policy?",  # out of scope: expect "Not found"
)


def show(question: str, result: ChatResult, seconds: float) -> None:
    print(f"> {question}\n{result.answer}\n")
    for c in result.citations:
        where = f" {', '.join(c.locations[:2])}" if c.locations else ""
        print(f"  [{c.cite}] {c.source_type}: {c.title}{where}")
    if result.unsupported_citations:
        print(f"  UNSUPPORTED: {result.unsupported_citations}")
    for t in result.tool_calls:
        print(f"  tool: {t.name}({t.args}){' ERROR' if t.is_error else ''}")
    u = result.usage
    print(f"  {seconds:.1f}s  tokens in={u.input_tokens} out={u.output_tokens}\n")


async def demo(questions: tuple[str, ...], role: Role | None, values: dict[str, str]) -> None:
    settings = get_settings().model_copy(update={"prompt_vars": values})
    caller = Caller(settings.mcp_user, role or settings.mcp_role)
    async with open_runtime(settings) as runtime:
        print(f"prompt {runtime.agent.prompt.version_id} as {caller}\n")
        for question in questions:
            started = time.perf_counter()
            session = f"demo-{uuid.uuid4().hex[:8]}"  # one thread per question: no carry-over
            result = await runtime.agent.chat(question, session_id=session, caller=caller)
            show(question, result, time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.agent", description=__doc__)
    parser.add_argument("question", nargs="*", help="default: the example questions")
    parser.add_argument("--role", choices=[r.value for r in Role])
    parser.add_argument("--prompt-var", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    settings = get_settings()
    spec = get_prompt("assistant_system", settings.prompt_version)
    ask = input if sys.stdin.isatty() else None
    values = collect_values(spec, args.prompt_var, base=settings.prompt_vars, ask=ask)
    questions = tuple(args.question) or EXAMPLE_QUESTIONS
    asyncio.run(demo(questions, Role(args.role) if args.role else None, values))


if __name__ == "__main__":
    main()
