from pathlib import Path

from researchmind.tools.arxiv import parse_feed
from researchmind.tools.openalex import parse_work, reconstruct_abstract

FIX = Path(__file__).parent.parent / "fixtures"


def test_reconstruct_abstract():
    assert reconstruct_abstract({"world": [1], "hello": [0]}) == "hello world"
    assert reconstruct_abstract(None) is None


def test_parse_openalex():
    import json
    works = json.loads((FIX / "openalex_sample.json").read_text())["results"]
    p = parse_work(works[0])
    assert p.doi == "10.0000/fixture.001" and p.arxiv_id == "2400.00001"
    assert p.abstract == "This fixture abstract describes policies."
    assert p.authors == ["A. Author", "B. Author"] and p.venue == "Fixture Venue"
    assert parse_work(works[1]) is None  # no title -> dropped, never invented


def test_parse_arxiv():
    papers = parse_feed((FIX / "arxiv_sample.xml").read_text())
    assert [p.arxiv_id for p in papers] == ["2400.00001", "2400.00002"]
    assert papers[0].title == "Fixture paper on vision language action policies"
    assert papers[0].doi == "10.0000/fixture.001" and papers[0].year == 2024
