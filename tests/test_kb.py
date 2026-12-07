"""Knowledge-base integrity and retrieval tests (no internet, no API key needed)."""
import os

os.environ["RETRIEVER"] = "tfidf"

from src.knowledge_base import KnowledgeBase, load_kb  # noqa: E402
from src.rag_pipeline import build_context  # noqa: E402
from src.vcf_parser import parse_vcf  # noqa: E402

DEMO = os.path.join(os.path.dirname(__file__), "..", "sample_vcf", "demo_patient.vcf")
ZYG = {"homozygous_reference", "heterozygous", "homozygous_alternate"}


def test_every_kb_entry_is_complete_and_consistent():
    """Guards future edits: every entry has the required fields, and every
    label produced by zygosity_labels has a matching text in genotype_effects."""
    for e in load_kb():
        for field in ("gene", "rsid", "summary", "genotype_effects", "zygosity_labels"):
            assert e.get(field), f"{e.get('gene')} is missing {field}"
        assert set(e["zygosity_labels"]) == ZYG, e["gene"]
        for label in e["zygosity_labels"].values():
            assert label in e["genotype_effects"], f"{e['gene']}: label {label} has no effect text"


def test_kb_has_20_genes():
    assert len({e["gene"] for e in load_kb()}) == 20


def test_every_gene_in_demo_vcf_is_in_kb():
    genes = {e["gene"] for e in load_kb()}
    for v in parse_vcf(DEMO).values():
        assert v.gene in genes, v.gene


def test_new_genes_are_retrieved_and_use_user_genotype():
    kb = KnowledgeBase()
    variants = parse_vcf(DEMO)
    cases = {
        "Is it safe for me to take irinotecan chemotherapy?": ("UGT1A1", "*1/*28"),
        "Can I take abacavir for HIV?": ("HLA-B*57:01", "Negative"),
        "Why do I get red in the face after alcohol?": ("ALDH2", "G/A"),
        "How does my body handle efavirenz?": ("CYP2B6", "Intermediate"),
        "Which acid reflux medicine omeprazole suits me?": ("CYP2C19", "*2/*2"),
    }
    for q, (gene, label) in cases.items():
        ctx = build_context(q, kb, variants)
        assert f"Gene: {gene}" in ctx, q
        assert f"genotype for {gene}: {label}" in ctx, q


def test_uncovered_drug_returns_no_entry():
    ctx = build_context("Will I respond to paracetamol?", KnowledgeBase(), parse_vcf(DEMO))
    assert "NO_RELEVANT_ENTRY" in ctx
