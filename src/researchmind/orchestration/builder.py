"""Assemble a RunContext from configuration files."""

from __future__ import annotations

import os
from pathlib import Path

from researchmind.agents.base import RunContext
from researchmind.memory.shared_memory import SharedMemory
from researchmind.models.llm_factory import build_provider
from researchmind.retrieval.embeddings import build_embedder
from researchmind.retrieval.retriever import Retriever
from researchmind.tools.literature import build_literature_search
from researchmind.utils.config import load_all
from researchmind.utils.logging import TraceWriter


def build_context(provider: str | None = None, trace_path: Path | None = None) -> RunContext:
    cfg = load_all()
    rcfg = cfg["retrieval"]
    data_dir = Path(os.environ.get("RESEARCHMIND_DATA_DIR", "data"))
    memory = SharedMemory(data_dir / "researchmind.sqlite")
    chunking = rcfg.get("chunking", {})
    retriever = Retriever(build_embedder(rcfg.get("embeddings", {})), memory,
                          int(chunking.get("chunk_size_words", 180)),
                          int(chunking.get("overlap_words", 40)))
    return RunContext(llm=build_provider(cfg["models"], provider), retriever=retriever,
                      literature=build_literature_search(rcfg), memory=memory,
                      agents_cfg=cfg["agents"], retrieval_cfg=rcfg,
                      tracer=TraceWriter(trace_path))
