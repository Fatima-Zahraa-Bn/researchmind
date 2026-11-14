"""Typed schemas shared by agents, memory, retrieval and evaluation.

Every structure that crosses an agent boundary is a Pydantic model so that LLM output is
validated before it can enter shared state.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- messages


class MessageType(StrEnum):
    TASK_ASSIGNMENT = "TASK_ASSIGNMENT"
    TASK_RESULT = "TASK_RESULT"
    EVIDENCE_REQUEST = "EVIDENCE_REQUEST"
    REVIEW_FEEDBACK = "REVIEW_FEEDBACK"
    REVISION_REQUEST = "REVISION_REQUEST"
    TASK_FAILURE = "TASK_FAILURE"
    TASK_COMPLETED = "TASK_COMPLETED"
    TERMINATION_REQUEST = "TERMINATION_REQUEST"


class AgentMessage(BaseModel):
    message_id: str = Field(default_factory=lambda: new_id("msg"))
    sender: str
    receiver: str
    task_id: str
    message_type: MessageType
    content: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- planning


class SubQuestion(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sq"))
    question: str
    search_queries: list[str] = Field(min_length=1)
    evidence_requirements: str = ""


class ResearchPlan(BaseModel):
    """Planner output. Validated before the supervisor accepts it."""

    domain: str
    key_concepts: list[str] = Field(default_factory=list)
    subquestions: list[SubQuestion] = Field(min_length=1)
    inclusion_criteria: list[str] = Field(default_factory=list)
    exclusion_criteria: list[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"] = "medium"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Task(BaseModel):
    task_id: str = Field(default_factory=lambda: new_id("task"))
    agent: str
    description: str
    subquestion_id: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0


# --------------------------------------------------------------------------- literature


class Paper(BaseModel):
    """Normalised publication metadata. Only real, retrieved metadata is stored here."""

    paper_id: str  # stable internal id derived from DOI / arXiv id / title
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    url: str | None = None
    abstract: str | None = None
    cited_by_count: int | None = None
    sources: list[str] = Field(default_factory=list)  # which APIs returned it
    relevance_score: float = 0.0

    @field_validator("doi")
    @classmethod
    def _normalise_doi(cls, v: str | None) -> str | None:
        if not v:
            return None
        v = v.strip().lower()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if v.startswith(prefix):
                v = v[len(prefix):]
        return v or None

    @staticmethod
    def make_id(doi: str | None, arxiv_id: str | None, title: str) -> str:
        key = (doi or "").lower() or (arxiv_id or "").lower() or normalise_title(title)
        return "p_" + hashlib.sha1(key.encode()).hexdigest()[:12]


def normalise_title(title: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in title).split())


class Chunk(BaseModel):
    chunk_id: str
    paper_id: str
    section: str = "abstract"
    page: int | None = None
    position: int = 0
    text: str


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


# --------------------------------------------------------------------------- evidence


class VerificationStatus(StrEnum):
    UNVERIFIED = "unverified"
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"          # no evidence found (absent)
    CONTRADICTED = "contradicted"        # evidence says the opposite
    INVALID_REFERENCE = "invalid_reference"  # cited chunk/paper does not exist


class EvidenceRecord(BaseModel):
    claim_id: str = Field(default_factory=lambda: new_id("claim"))
    claim_text: str
    paper_id: str
    chunk_id: str
    evidence_text: str
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    subquestion_id: str | None = None
    kind: Literal["reported_finding", "interpretation"] = "reported_finding"


# LLM-facing schemas: the model only references chunk ids it was shown; the system
# fills in paper ids and evidence text itself so quotes cannot be fabricated.


class LLMClaim(BaseModel):
    claim_text: str
    chunk_ids: list[str] = Field(min_length=1)
    kind: Literal["reported_finding", "interpretation"] = "reported_finding"


class AnalystOutput(BaseModel):
    claims: list[LLMClaim] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)


class ReviewIssue(BaseModel):
    claim_id: str | None = None
    issue_type: Literal[
        "unsupported", "contradiction", "omission", "overgeneralization", "citation_error", "other"
    ]
    severity: Literal["low", "medium", "high"]
    description: str
    suggested_action: str = ""
    subquestion_id: str | None = None


class ReviewResult(BaseModel):
    issues: list[ReviewIssue] = Field(default_factory=list)
    requires_revision: bool = False
    summary: str = ""


class ReportSection(BaseModel):
    heading: str
    body: str  # markdown, cites claims as [C:<claim_id>]


class LLMReport(BaseModel):
    title: str
    abstract: str
    sections: list[ReportSection] = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    question: str
    strategy: str
    title: str
    markdown: str
    cited_claim_ids: list[str] = Field(default_factory=list)
    references: list[Paper] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- budget / usage


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, other: Usage) -> Usage:
        return Usage(
            llm_calls=self.llm_calls + other.llm_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
        )


class Budget(BaseModel):
    max_llm_calls: int = 40
    max_tokens: int = 200_000
    max_seconds: float = 900
    max_revisions: int = 2


class ClaimVerdict(BaseModel):
    claim_id: str
    status: Literal["supported", "partially_supported", "unsupported", "contradicted"]
    rationale: str = ""


class LLMReviewResult(BaseModel):
    """What the reviewer LLM returns; merged with deterministic checks into ReviewResult."""

    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: str = ""


class SingleAgentOutput(BaseModel):
    """Baseline: one call produces claims (citing chunk ids) and a report citing [C:n]."""

    claims: list[LLMClaim] = Field(default_factory=list)
    report: LLMReport
