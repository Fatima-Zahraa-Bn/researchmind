"""Shared research memory (SQLite): papers, chunks, claims/evidence, review issues.

Vectors live in the FAISS store; SQLite holds the authoritative text and provenance so any
claim in a report can be traced back to the exact passage it cites.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from researchmind.models.schemas import Chunk, EvidenceRecord, Paper

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (paper_id TEXT PRIMARY KEY, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL,
    section TEXT, position INTEGER, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evidence (claim_id TEXT PRIMARY KEY, run_id TEXT, json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
"""


class SharedMemory:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(_SCHEMA)

    def upsert_paper(self, paper: Paper) -> None:
        self.conn.execute("INSERT OR REPLACE INTO papers VALUES (?, ?)",
                          (paper.paper_id, paper.model_dump_json()))
        self.conn.commit()

    def get_paper(self, paper_id: str) -> Paper | None:
        row = self.conn.execute("SELECT json FROM papers WHERE paper_id=?", (paper_id,)).fetchone()
        return Paper.model_validate_json(row[0]) if row else None

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO chunks VALUES (?, ?, ?, ?, ?)",
            [(c.chunk_id, c.paper_id, c.section, c.position, c.text) for c in chunks])
        self.conn.commit()

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self.conn.execute(
            "SELECT chunk_id, paper_id, section, position, text FROM chunks WHERE chunk_id=?",
            (chunk_id,)).fetchone()
        if not row:
            return None
        return Chunk(chunk_id=row[0], paper_id=row[1], section=row[2], position=row[3],
                     text=row[4])

    def add_evidence(self, run_id: str, records: list[EvidenceRecord]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO evidence VALUES (?, ?, ?)",
                              [(r.claim_id, run_id, r.model_dump_json()) for r in records])
        self.conn.commit()

    def evidence_for_run(self, run_id: str) -> list[EvidenceRecord]:
        rows = self.conn.execute("SELECT json FROM evidence WHERE run_id=?", (run_id,)).fetchall()
        return [EvidenceRecord.model_validate(json.loads(r[0])) for r in rows]

    def counts(self) -> dict[str, int]:
        return {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("papers", "chunks", "evidence")}
