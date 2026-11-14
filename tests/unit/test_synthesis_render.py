from researchmind.agents.synthesis import render_report
from researchmind.models.schemas import EvidenceRecord, LLMReport, VerificationStatus
from tests.fakes import make_paper


def test_render_numbers_refs_and_drops_rejected():
    p1, p2 = make_paper(1, "P1", "a", doi="10.1/a"), make_paper(2, "P2", "b")
    good = EvidenceRecord(claim_id="c1", claim_text="x", paper_id=p1.paper_id, chunk_id="k1",
                          evidence_text="ev", verification_status=VerificationStatus.SUPPORTED)
    bad = EvidenceRecord(claim_id="c2", claim_text="y", paper_id=p2.paper_id, chunk_id="k2",
                         evidence_text="ev2",
                         verification_status=VerificationStatus.CONTRADICTED)
    rep = LLMReport(title="T", abstract="A [C:c1][C:c2] [C:zzz]",
                    sections=[{"heading": "H", "body": "B [C:c1]"}])
    out, invalid = render_report("q", "hierarchical", rep, [good, bad],
                                 {p1.paper_id: p1, p2.paper_id: p2})
    assert out.cited_claim_ids == ["c1"]
    assert set(invalid) == {"c2", "zzz"}
    assert "[1]" in out.markdown and "https://doi.org/10.1/a" in out.markdown
    assert "P2" not in out.markdown
