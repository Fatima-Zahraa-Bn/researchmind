import json
from pathlib import Path

import numpy as np
import pytest

from researchmind.memory.shared_memory import SharedMemory
from researchmind.retrieval.chunking import chunk_text, clean_text
from researchmind.retrieval.document_loader import deduplicate, rank
from researchmind.retrieval.embeddings import HashingEmbedder
from researchmind.retrieval.retriever import Retriever
from researchmind.retrieval.vector_store import FaissVectorStore
from researchmind.tools.arxiv import parse_feed
from researchmind.tools.openalex import parse_work
from tests.fakes import make_paper

FIX = Path(__file__).parent.parent / "fixtures"


def test_dedup_merges_across_sources():
    oa = parse_work(json.loads((FIX / "openalex_sample.json").read_text())["results"][0])
    ax = parse_feed((FIX / "arxiv_sample.xml").read_text())
    merged = deduplicate([oa, *ax])
    assert len(merged) == 2
    first = merged[0]
    assert set(first.sources) == {"openalex", "arxiv"}
    assert first.cited_by_count == 42
    assert "modular pipelines" in first.abstract  # longer abstract kept


def test_rank_prefers_relevant_with_text():
    a = make_paper(1, "Robot manipulation with vision language action", "robot action vision")
    b = make_paper(2, "Unrelated cooking study", "recipes")
    assert rank([b, a], "vision language action robot")[0].title == a.title


def test_chunking_overlap_and_validation():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(words, size=10, overlap=3)
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]
    assert chunks[-1].split()[-1] == "w24"
    assert chunk_text("", 10, 3) == []
    with pytest.raises(ValueError):
        chunk_text("x", 5, 5)
    assert clean_text("a <jats:p>b</jats:p>\x00c") == "a b c"


def test_hashing_embedder_normalised_and_deterministic():
    e = HashingEmbedder(64)
    v = e.embed(["robot arm", "robot arm"])
    assert np.allclose(v[0], v[1]) and np.isclose(np.linalg.norm(v[0]), 1.0)


def test_vector_store_search_filter_and_persistence(tmp_path):
    p1 = make_paper(1, "Vision language action", "vision language action models for robots")
    p2 = make_paper(2, "Cooking", "recipes for pasta and sauces")
    r = Retriever(HashingEmbedder(128), SharedMemory(":memory:"), chunk_size=20, overlap=5)
    r.index_papers([p1, p2])
    assert r.index_papers([p1]) == 0  # idempotent
    top = r.retrieve("vision language action robots", k=1)
    assert top[0].chunk.paper_id == p1.paper_id
    only = r.retrieve("vision language action", k=5, paper_ids={p2.paper_id})
    assert {c.chunk.paper_id for c in only} == {p2.paper_id}
    r.store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    assert len(loaded) == len(r.store)
    assert r.memory.get_chunk(top[0].chunk.chunk_id).text == top[0].chunk.text


def test_metadata_only_paper_produces_no_chunks():
    r = Retriever(HashingEmbedder(32))
    assert r.index_papers([make_paper(3, "No abstract", None)]) == 0
