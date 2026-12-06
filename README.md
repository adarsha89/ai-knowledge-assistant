# AI Knowledge Assistant: RAG + MCP for the ShopFlow store

A QA engineer asks questions about one application, and the assistant answers from the
application's own knowledge: requirements, Jira, Confluence, OpenAPI specs, the Playwright
test repository and the manual test cases. Every answer comes with checked citations.
It can also:

- analyse the impact of a change;
- find requirements without tests;
- generate Given/When/Then scenarios;
- draft Jira test cases, which a human approves before anything is written.

Everything runs locally and for free by default: Ollama for the chat and embedding models,
Chroma on disk, and recorded Jira/Confluence data.

## Architecture

```
Streamlit UI ──HTTP──> FastAPI (/chat, /approvals, /ingest; bearer token → caller + role)
                          │
                    KnowledgeAgent (LangChain create_agent)
                    ├─ retrieve-first: hybrid search (BM25 + vector, RRF, cross-encoder rerank)
                    ├─ search_knowledge · find_coverage_gaps · generate_test_scenarios
                    └─ MCP tools over an in-memory MCP session bound to the caller:
                       search_jira · get_jira_issue · get_git_diff · search_code
                       search_api_spec · get_test_cases · create_test_cases (preview only)
                          │
               services (plain typed Python) ── Chroma index ── ingestion pipeline
                                                                ├─ Jira / Confluence (live or recorded)
                                                                ├─ OpenAPI, requirements, test cases
                                                                └─ git repo (tree-sitter TS chunks)
```

| Layer | Owns | Never does |
|---|---|---|
| `app/ingestion` | loaders, metadata, structure-aware chunking, secret redaction, incremental upsert | answer questions |
| `app/retrieval` | permission + metadata filters, hybrid fusion, rerank | call a chat model |
| `app/services`, `app/domain` | business rules, roles, approvals, audit log | know about LLMs or MCP |
| `app/mcp` | thin MCP adapters, caller from the transport | trust identity from tool arguments |
| `app/agent`, `app/testgen` | prompts, tools, citations checked against evidence, structured generation | enforce security (the services do) |
| `app/main.py`, `ui/` | HTTP and UI | contain business logic |

The rules that matter:

1. The model is never the security boundary. Roles filter retrieval and tools in code. A
   `qa` user never sees `restricted` sources (KAN-34, the payment provider runbook).
   Writing to Jira needs a stored preview plus a human approval (`POST /approvals/{id}`
   or the CLI).
2. Every answer is traceable. `ChatResult` carries the answer, the resolved citations, any
   *unsupported* citations (ids with no evidence), the contexts and every tool call.

## Quick start

```bash
uv sync --all-groups                      # Python 3.13; ai-qe-core comes from a public GitLab index
ollama pull qwen2.5:14b-instruct && ollama pull nomic-embed-text
cp .env.example .env                      # defaults are local; add demo tokens (APP_DEMO_USERS)
uv run python -m app.ingestion            # build the Chroma index (recorded Jira/Confluence)

uv run python -m app.agent                # the example questions, in the terminal
uv run fastapi dev app/main.py            # API on :8000, /docs
uv run streamlit run ui/streamlit_app.py  # UI on :8501, paste a demo token in the sidebar
uv run python -m app.mcp serve [--http]   # the MCP server for other clients (Inspector, IDEs)
```

Other commands:

| Command | What it does |
|---|---|
| `python -m app.retrieval search "query" [--role admin]` | one retrieval, with ranks |
| `python -m app.retrieval compare` | vector vs. keyword vs. hybrid vs. hybrid + rerank on the retrieval golden set |
| `python -m app.testgen gaps` | requirements and their test cases (no model) |
| `python -m app.testgen generate REQ-REF-002 [--json]` | validated scenarios + coverage comparison |
| `python -m app.prompts render [--var answer_style=detailed]` | the system prompt and its version id |
| `python -m app.mcp approvals list` / `approve <id> --user <name>` / `audit` | human approval and audit log |
| `python -m evaluation run \| score \| compare \| report` | the evaluation suite (below) |

Set `APP_SOURCE_MODE=live` and the `ATLASSIAN_*` variables to ingest live Jira and Confluence.

## Testing in three layers

1. **Deterministic tests** (`tests/`, about 480 tests, about a minute). They use scripted
   fake chat models, fake embeddings, a throwaway Chroma per test, respx for HTTP, an
   in-memory MCP session, FastAPI dependency overrides and Streamlit `AppTest`. The network
   is off (`pytest-socket`).

   ```bash
   uv run pytest && uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run mypy --strict tests
   ```

   This layer also includes:
   - the KB-change regression test: an edited requirement replaces the old text, and a
     deleted source never comes back;
   - tests of the evaluation checks themselves.

2. **AI quality evaluation** (`evaluation/`). It runs the real agent on 36 golden cases:
   every source type, the 8 planted facts, not-found, permissions, prompt injection and
   secret redaction.

   ```bash
   uv run python -m evaluation run              # real model; saves reports/eval/<run>.json
   uv run python -m evaluation score            # deterministic checks on the saved run
   uv run python -m evaluation run --prompt-version v1 && uv run python -m evaluation compare
   uv run pytest evaluation/test_answers.py     # the same checks as pytest cases
   uv run pytest evaluation/test_judged.py      # DeepEval, local judge (mistral-small:22b)
   uv run python -m evaluation report           # reports/eval-report.md
   ```

   The deterministic checks are:
   - retrieval hit;
   - grounded citations (no hallucinated ids);
   - traceability;
   - required citations;
   - facts;
   - not-found correctness;
   - permission leaks and secrets (both blocking);
   - tool choice.

   DeepEval adds Faithfulness, AnswerRelevancy, Contextual Precision/Recall, GEval
   correctness against the reference, and PromptAlignment.

3. **Observability** (Langfuse, off by default). Set `APP_TRACING_ENABLED=true` and the
   `LANGFUSE_*` keys. Each chat turn is one trace containing:
   - the retrieve-first search as a `retriever` observation (ids, scores, filters);
   - spans for every model and tool call;
   - the prompt version, role and session.

   Two scores are attached: `unsupported_citations` and `not_found`. Secrets and email
   addresses are masked before export. `tests/test_observability.py` runs the real Langfuse
   SDK against an in-memory OpenTelemetry exporter, so the trace tree, the propagated
   attributes, the masking and the score call are all checked offline.

## Results

From `reports/eval-report.md` (`python -m evaluation report`), run on 2026-12-06 with
`ollama:qwen2.5:14b-instruct`, the local Ollama embeddings and 36 golden cases:

| metric | v2 | v3 | Δ |
|---|---|---|---|
| case pass rate | 0.833 | 0.861 | +0.028 |
| required citations | 0.50 | 1.00 | +0.50 |
| traceability (answer cites something) | 0.839 | 0.935 | +0.096 |
| facts | 1.00 | 0.97 | −0.03 |
| not-found correctness | 1.00 | 0.944 | −0.056 |
| retrieval hit, grounded citations, permissions, secrets, tool choice | 1.00 | 1.00 | 0 |
| blocking failures (permission leak, secret) | 0 | 0 | 0 |
| median / max latency (s) | 53.6 / 441.7 | 41.2 / 316.8 | −12.4 / −124.9 |
| input tokens per turn | 3,366 | 3,703 | +337 |

v3 is the current prompt. It fixed the missing required citations, at the cost of about
10% more input tokens. The open findings (KA-017, KA-028, KA-029, KA-032, KA-034) are listed
in the report: answers without a citation, two missed not-found replies, and one answer
that was not in English. Cost per run is $0 because everything runs locally. The cached-input
ratio shows 0 because Ollama does not report prefix-cache hits; a hosted provider would.

Since that run, two guards were added in code:
- an English retry (D12): KA-032 answered in Thai; the spot check after the guard is English;
- a citation parser that accepts `[CITE: id]` / `[cite id]`: re-scoring a saved run re-resolves
  citations, so the numbers above already include it.

DeepEval with a local judge (`mistral-small:22b`) on KA-001, KA-016 and KA-018 is in the
report. It caught what the deterministic checks could not: KA-001 states the KAN-33 *bug*
(calendar months) as a rule (Faithfulness 0.75). KA-016's low contextual precision is real:
retrieve-first ranks six unrelated test cases above the coverage evidence.

Retrieval strategies on the retrieval golden set (26 queries, k = 6):

| strategy | hit@k | recall | MRR | leaks |
|---|---|---|---|---|
| vector | 0.96 | 0.87 | 0.78 | 0 |
| keyword (BM25) | 0.96 | 0.90 | 0.77 | 0 |
| hybrid (RRF) | 0.96 | 0.89 | 0.88 | 0 |
| hybrid + rerank | **1.00** | **0.96** | **0.97** | 0 |

The cross-encoder rerank costs about 45 s for the whole set on CPU, roughly 1.7 s per query.
It is the default because the first-ranked source is what the model cites.

## CI

`.github/workflows/ci.yml` sits at the root of this project, because the project folder is
its own git repository (like Project 1). In a monorepo, move it to the repository root and
add `defaults.run.working-directory`.

- **`test`** runs on every push and pull request (ubuntu, about 3 min). It runs
  `uv sync --locked --group dev`, ruff, ruff format, pytest with the network off, and then
  mypy and `mypy --strict tests` with all groups installed. `ai-qe-core` comes from the
  public GitLab registry, so the job needs no secrets.
- **`evals`** runs only on manual dispatch, on a self-hosted runner with Ollama. It
  ingests, runs the golden set and the evaluation pytest cases, writes the report, and
  uploads the run, the report and `prompt-metrics.json`. A fork pull request never reaches
  the self-hosted runner.

## Prompts

Prompts are versioned templates in `app/prompts/templates/` (`assistant_system` v1–v3,
`scenario_generation` v1/v2), with a changelog. Every answer records the full version id
(`name@version#template-hash/values-hash`), and the evaluation stores its metrics per
version in `reports/prompt-metrics.json`.

## Known limits

- **Latency.** qwen2.5 14B on a laptop takes 25 to 160 s per answer, and scenario
  generation takes minutes. The < 10 s target needs a hosted model or a faster GPU
  (`APP_LLM_PROVIDER`).
- **The coverage threshold** (`APP_COVERAGE_THRESHOLD`, 0.95 cosine) is calibrated on one
  requirement. Scenarios that differ only in wording from an existing case can still show
  up as gaps.
- **Recorded data.** The recorded Jira/Confluence corpus is a snapshot. Re-record it or use
  live mode to track changes.
