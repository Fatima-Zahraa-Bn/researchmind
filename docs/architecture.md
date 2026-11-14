# ResearchMind architecture (v0.1, Phases 1–3)

## 1. Workflow (hierarchical strategy)

```
            ┌──────────────────────── SUPERVISOR (deterministic router) ────────────────────────┐
 START ───▶ │ no plan → PLANNER │ no papers → LITERATURE │ not analysed → ANALYST │ no review →   │
            │ REVIEWER │ blocking issues & revisions left → ANALYST(targets) │ else → SYNTHESIS  │
            │ report done / budget exhausted / no sources / 2 failures of an agent → END        │
            └───────────────────────────────────────────────────────────────────────────────────┘
   every worker node returns to the supervisor; failures become TASK_FAILURE messages
```

The supervisor decision function (`agents/supervisor.py::decide`) is pure and unit-tested, so
routing is reproducible and costs no tokens. LLM-based adaptive routing is Phase 5 (strategy E)
and can be compared against this fixed policy.

## 2. Agents

| Agent | LLM? | Input | Output | Completion / errors |
|---|---|---|---|---|
| Planner | yes | question | `ResearchPlan` (domain, concepts, subquestions with search queries, criteria) | invalid JSON → retry with error, then TASK_FAILURE |
| Literature | **no** | plan queries | deduped, ranked `Paper`s; chunks indexed in FAISS + SQLite | per-source failures isolated and logged |
| Analyst | yes | per subquestion: top-k passages | `EvidenceRecord`s (claim → chunk → passage) | claims citing unseen chunk ids dropped |
| Reviewer | yes + rules | claims with their passages | per-claim verdicts + `ReviewIssue`s; `requires_revision` | coverage and provenance checks are deterministic |
| Synthesizer | yes | usable claims | `LLMReport` → rendered `ResearchReport` | invalid citations removed and logged |
| Single-agent baseline | yes | same corpus & retriever | claims + report in one call | same validation and rendering |

## 3. State and messages

`orchestration/state.py::ResearchState` (LangGraph working memory): run id, question, strategy,
budget, plan, tasks, papers, evidence, review, revision counter and targets, report, usage
(budget counters), next agent, termination reason, plus append-only `messages`, `errors`, `trace`.

`models/schemas.py::AgentMessage` follows the spec: message_id, sender, receiver, task_id,
message_type ∈ {TASK_ASSIGNMENT, TASK_RESULT, EVIDENCE_REQUEST, REVIEW_FEEDBACK,
REVISION_REQUEST, TASK_FAILURE, TASK_COMPLETED, TERMINATION_REQUEST}, content, evidence_ids,
timestamp.

## 4. Memory

1. **Working memory**: `ResearchState` inside LangGraph.
2. **Shared research memory**: SQLite (`papers`, `chunks`, `evidence`) + FAISS index of chunks.
3. **Agent-specific memory**: not yet implemented (planned with the debate/adaptive strategies).

## 5. RAG pipeline

OpenAlex / arXiv → normalise to `Paper` → dedup by DOI, arXiv id, normalised title (metadata
merged across sources) → lexical + citation-prior ranking → word-window chunks with
paper/section/position provenance → embeddings (`hashing` offline default, or Sentence
Transformers) → FAISS inner-product index with paper-id filtering.

Current limitation: only abstracts are indexed. Papers without an abstract are listed but cannot
be cited. PDF full-text parsing is planned.

## 6. Budgets and termination

`configs/agents.yaml` sets max LLM calls, tokens, wall time and revision rounds. When the budget
runs out after evidence exists, the supervisor goes straight to synthesis (graceful degradation);
otherwise it stops with the reason recorded.

## 7. Design trade-offs

* **Deterministic supervisor** instead of an LLM supervisor: cheaper, reproducible, testable;
  less flexible. Kept as the reference policy for the strategy comparison.
* **Chunk-id citation** instead of free-text quotes: removes fabricated quotes by construction,
  at the cost of one claim → one primary passage.
* **Hashing embeddings by default**: runs on any laptop and in CI; semantic quality is lower.
  Every run logs the embedder name so experiments stay comparable.
