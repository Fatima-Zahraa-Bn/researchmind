# Research log

Decisions and experiments, newest first. Distinguish hypotheses, preliminary observations and
validated results.

## 2026-11-10 — v0.1 (Phases 1–3 MVP)

**Built:** foundation, retrieval, five-agent hierarchical workflow, single-agent baseline.

**Verification status:** 32 offline tests pass (scripted LLM, synthetic API fixtures). The full
pipeline has **not** yet been run against a real LLM or the live OpenAlex/arXiv APIs; the
development environment blocked those hosts. First real run is the next step.

**Decisions**
* Supervisor routing is rule-based (see docs/architecture.md §7).
* Reviewer coverage check counts only claims not rejected, so a subquestion whose claims were all
  rejected triggers a targeted revision.
* Agent failure: one retry by the graph, then the run stops (`MAX_FAILURES_PER_AGENT = 2`).

**Hypotheses (untested):** H1–H5 from the project spec.

## Roadmap
* Phase 4: Methodology, Gap, Hypothesis and Citation-validator agents (DOI check via Crossref).
* Phase 5: sequential, debate and adaptive strategies; agent-specific memory.
* Phase 6: ~20-question benchmark (human-reviewed), metrics, ablations, statistics.
* Phase 7: Streamlit dashboard, Markdown/PDF export.
* Phase 8: technical report.
