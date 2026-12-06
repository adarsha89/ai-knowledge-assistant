"""`uv run python -m app.testgen gaps | generate TARGET [--role qa|admin] [--json]`.

gaps: requirements without test cases (no model). generate: scenarios for a requirement id,
Jira key or feature, validated and compared with the existing test cases (real model).
"""

import argparse
import asyncio
import json

from app.agent.wiring import open_runtime
from app.config import get_settings
from app.domain.permissions import Caller, Role
from app.ingestion.loaders.requirements import read_requirements
from app.ingestion.loaders.test_cases import read_test_cases
from app.testgen.coverage import RequirementCatalog
from app.testgen.generator import GenerationResult, to_drafts


def show_gaps(role: Role) -> None:
    s = get_settings()
    catalog = RequirementCatalog(
        read_requirements(s.requirements_dir), read_test_cases(s.test_cases_csv)
    )
    for row in catalog.overview(role):
        auto = f" automated: {', '.join(row.automated_cases)}" if row.automated_cases else ""
        cases = ", ".join(row.manual_cases) or "-"
        print(f"{row.requirement_id:13} {row.status:15} manual: {cases}{auto}")


def show_result(result: GenerationResult) -> None:
    print(
        f"{result.target}: {len(result.scenarios)} scenarios ({result.attempts} attempt(s), "
        f"{result.prompt_version})\n"
    )
    for n, s in enumerate(result.scenarios, 1):
        print(f"{n}. [{s.type}/{s.priority}] {s.title}  {s.requirement_ids}")
        print(f"   Given {s.given}\n   When {s.when}\n   Then {s.then}")
    for r in result.rejected:
        print(f"REJECTED {r.scenario.title!r}: {r.reason}")
    print()
    for c in result.coverage:
        print(f"{c.requirement_id} {c.status}: existing {c.manual_cases or '-'}")
        for m in c.matches:
            mark = f"≈ {m.covered_by} ({m.similarity})" if m.covered_by else f"GAP ({m.similarity})"
            print(f"   {mark}: {m.scenario.title}")


async def generate(target: str, role: Role, as_json: bool) -> None:
    settings = get_settings()
    async with open_runtime(settings) as runtime:
        result = await runtime.generator.generate(target, Caller(settings.mcp_user, role))
        if as_json:
            drafts = to_drafts(result.scenarios, runtime.catalog.requirements(role))
            print(
                json.dumps(
                    {
                        **result.model_dump(mode="json", exclude={"evidence"}),
                        "drafts": [d.model_dump(mode="json") for d in drafts],
                    },
                    indent=2,
                )
            )
        else:
            show_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.testgen", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gaps = sub.add_parser("gaps")
    gen = sub.add_parser("generate")
    gen.add_argument("target")
    gen.add_argument("--json", action="store_true")
    for p in (gaps, gen):
        p.add_argument("--role", choices=[r.value for r in Role])
    args = parser.parse_args()
    role = Role(args.role) if args.role else get_settings().mcp_role
    if args.command == "gaps":
        show_gaps(role)
    else:
        asyncio.run(generate(args.target, role, args.json))


if __name__ == "__main__":
    main()
