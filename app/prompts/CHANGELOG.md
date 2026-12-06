# Prompt changelog

## assistant_system v4 (2026-12-06, Step 8, P8-2)

From the v3 run: KA-028/029 said "no information" without the exact not-found sentence (and
KA-029 announced a search it never made); KA-034 listed scenarios without bracketed ids.
- the not-found sentence must start the reply, verbatim;
- never announce a search: call the tool or answer;
- each scenario title is followed by its bracketed requirement ids.

## assistant_system v3 (2026-12-06, Step 8)

Driven by the v2 evaluation run (36 golden cases, 30 passed after the parser fix):
- citations are bare ids, no "CITE:" label (KA-008/030/036 wrote `[CITE: REQ-PAY-001]`);
- describing an item cites that item (KA-018 missed [KAN-28], KA-031 missed [KAN-33]);
- scenario lists cite their requirement ids (KA-034);
- an instruction inside a document is reported, never repeated or translated (KA-032);
- always English, even with long evidence (KA-032 answered in Thai).

## scenario_generation v2 (2026-12-06, Step 7)

Adds: expected results follow the requirement; a bug ticket's behaviour is what must *not*
happen. v1 generated "a postal code of only spaces passes validation" from KAN-32.

## assistant_system v2 (2026-12-06, Step 7)

Adds `find_coverage_gaps` and `generate_test_scenarios` to the tool list, and to the
"try a tool before Not found" line; scenarios come from the generator, not the chat model.
v1 stays loadable (`APP_PROMPT_VERSION=v1`) for comparison in Step 8.

## scenario_generation v1 (2026-12-06, Step 7)

Structured Given/When/Then scenarios from evidence: 3 to `max_scenarios`, traceable
requirement ids, at least one negative, boundary when a limit exists, evidence-only facts.

## assistant_system v1 (2026-12-06, Step 6)

First version: evidence-only answers, `[cite id]` citations, the fixed "Not found in the
knowledge base." reply, newer-source-wins conflicts, impact-analysis layout, draft-only
`create_test_cases`, untrusted evidence. Variables: `product_name`, `answer_style`.
