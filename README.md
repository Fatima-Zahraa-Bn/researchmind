# ResearchMind

A multi-agent research system that investigates a scientific question with specialised LLM agents
and produces a report in which every cited statement traces back to a real, retrieved passage.
It is also a testbed for comparing coordination strategies (single-agent vs multi-agent).

**Status: Phases 1–3 (MVP).** Working: package and configs, LLM abstraction (OpenAI-compatible
APIs and Ollama), OpenAlex + arXiv retrieval with dedup/ranking, chunking, embeddings, FAISS,
SQLite shared memory, a LangGraph workflow (Planner, Supervisor, Literature, Analyst, Reviewer,
Synthesizer) with a bounded revision loop and budgets, a single-agent baseline, a CLI and a
FastAPI backend. Not built yet: Methodology / Gap / Hypothesis / Citation-validator agents,
sequential / debate / adaptive strategies, benchmark and statistics, Streamlit dashboard, PDF
full-text parsing (see `research_log.md` → Roadmap).

## Install

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# optional, for real semantic embeddings (downloads PyTorch, ~1-2 GB):
pip install -e ".[embeddings]"   # then set embeddings.backend: sentence_transformers in configs/retrieval.yaml
cp .env.example .env              # then edit it
```

### Pick an LLM

* **Local, free (Ollama):** install from https://ollama.com, run `ollama pull llama3.1:8b`, keep
  `RESEARCHMIND_PROVIDER=ollama` in `.env`. Small local models sometimes return invalid JSON;
  the system retries with the validation error, but 8B+ models work best.
* **OpenAI-compatible API:** set `RESEARCHMIND_PROVIDER=openai`, `OPENAI_API_KEY`, and optionally
  `OPENAI_BASE_URL` / `OPENAI_MODEL` (works with OpenAI, Groq, Together, OpenRouter, vLLM, LM Studio).

## Run

```bash
pytest -q                        # 32 offline tests, no API key or network needed
researchmind check               # verifies your LLM provider answers
researchmind search "vision language action models robot manipulation"   # retrieval only, no LLM
researchmind run                 # demo question, hierarchical multi-agent strategy
researchmind run "your question" --strategy single_agent                 # baseline
./scripts/run_demo.sh            # both strategies on the demo question
uvicorn researchmind.api.app:app --reload    # API on http://localhost:8000/docs
```

Each run writes `outputs/reports/<run_id>/`:

| file | content |
|---|---|
| `report.md` | report with numbered references and an evidence appendix quoting the passage behind each cited claim |
| `summary.json` | papers, claims by verification status, revision rounds, LLM calls, tokens, cost, time |
| `evidence.jsonl` | every claim → paper → chunk → passage, with review verdict |
| `papers.jsonl` | retrieved, deduplicated paper metadata |
| `messages.jsonl` | typed inter-agent messages (audit trail) |
| `errors.json` | dropped citations, source failures, agent failures |

`outputs/reports/traces.jsonl` holds the state-transition trace of all runs.

## How it works

See [`docs/architecture.md`](docs/architecture.md). In short: the Supervisor routes
Planner → Literature → Analyst → Reviewer → (revision → Analyst)* → Synthesizer, stopping on
completion, budget exhaustion, missing sources, or repeated agent failure.

Integrity rules enforced in code, not just in prompts:
* Papers come only from API responses; the Literature agent uses no LLM.
* The Analyst can only cite chunk ids it was shown; evidence text is copied from the store, so
  quotes cannot be invented. Claims citing unknown ids are dropped and logged.
* Claims the Reviewer marks unsupported or contradicted are excluded from the report.
* Citations in the report to unknown/rejected claims are removed and logged.
* Retrieved text is wrapped as untrusted data; the model is told not to follow instructions in it.

## Project layout

```
configs/            models, retrieval, agents (budgets), experiments
src/researchmind/
  agents/           planner, supervisor, literature, analyst, reviewer, synthesis, base
  orchestration/    state (LangGraph working memory), graph, coordination, builder
  memory/           shared_memory (SQLite)
  retrieval/        document_loader (dedup/rank), chunking, embeddings, vector_store (FAISS), retriever
  tools/            openalex, arxiv, literature facade, cached rate-limited http
  models/           schemas (Pydantic), provider (LLM + structured output), llm_factory
  experiments/      single_agent baseline
  api/              FastAPI app
  utils/            config, logging, exceptions
tests/              unit, retrieval, orchestration (scripted LLM, offline fixtures)
```

## Troubleshooting

* `ConfigError: OPENAI_API_KEY is not set` → fill `.env` or switch provider to `ollama`.
* `StructuredOutputError` → the model failed to return valid JSON 3 times; use a larger model or
  lower temperature in `configs/models.yaml`.
* `termination_reason: no_papers_retrieved` → OpenAlex/arXiv unreachable; see `errors.json`.
  Responses are cached in `data/cache/`, so re-runs don't re-query.
* `termination_reason: max_llm_calls` → raise `budget.max_llm_calls` in `configs/agents.yaml`.
