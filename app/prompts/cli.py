"""`uv run python -m app.prompts render|vars [--var KEY=VALUE ...]`: inspect the system prompt."""

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence

from app.config import get_settings
from app.prompts.registry import PromptSpec, PromptVariableError, get_prompt


def parse_vars(pairs: Sequence[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise PromptVariableError(f"expected KEY=VALUE, got {pair!r}")
        values[key.strip()] = value.strip()
    return values


def collect_values(
    spec: PromptSpec,
    pairs: Sequence[str],
    *,
    base: Mapping[str, str] | None = None,
    ask: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """Settings values, then --var flags; ask for required ones only in a terminal."""
    values = {**(base or {}), **parse_vars(pairs)}
    if ask is not None:
        for var in spec.variables:
            if var.name not in values and var.default is None:
                values[var.name] = ask(f"{var.name} ({var.description}): ").strip()
    spec.resolve(values)  # fail here, with the variable's name, not later in the agent
    return values


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.prompts")
    parser.add_argument("command", choices=["render", "vars"])
    parser.add_argument("--name", default="assistant_system")
    parser.add_argument("--version", default=None)
    parser.add_argument("--var", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    settings = get_settings()
    spec = get_prompt(args.name, args.version or settings.prompt_version)
    if args.command == "vars":
        for var in spec.variables:
            default = "required" if var.default is None else f"default {var.default!r}"
            choices = f", one of {list(var.choices)}" if var.choices else ""
            print(f"{var.name}: {var.description} ({default}{choices})")
        return
    ask = input if sys.stdin.isatty() else None
    try:
        values = collect_values(spec, args.var, base=settings.prompt_vars, ask=ask)
        rendered = spec.render(values)
    except PromptVariableError as error:
        raise SystemExit(f"prompt error: {error}") from None
    print(f"# {rendered.version_id} {dict(rendered.values)}\n")
    print(rendered.text)
