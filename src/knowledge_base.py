"""
knowledge_base.py
------------------
Loads the curated pharmacogenomics knowledge base (data/pgx_knowledge_base.json)
and provides:
  1. gene -> zygosity -> clinical genotype label mapping (so "heterozygous"
     becomes something meaningful like "*1/*2" or "Intermediate")
  2. semantic search over the knowledge base entries, so a free-text question
     like "will ibuprofen upset my stomach more than usual" can still find
     the CYP2C9 entry even without an exact keyword match.

Embeddings use a small CPU-friendly sentence-transformers model
(all-MiniLM-L6-v2, ~80MB) - no GPU required, runs fine on a laptop.
"""

import json
import os
import re
from typing import List, Dict, Optional

import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "pgx_knowledge_base.json")

# Maps each gene's possible zygosity outcomes to the genotype label keys
# used in pgx_knowledge_base.json. This is a simplification for demo
# purposes - a production system would call star-allele from raw reads
# instead of inferring from zygosity alone.
ZYGOSITY_TO_LABEL = {
    "CYP2C19": {"homozygous_reference": "*1/*1", "heterozygous": "*1/*2", "homozygous_alternate": "*2/*2"},
    "CYP2D6": {"homozygous_reference": "Normal", "heterozygous": "Normal", "homozygous_alternate": "Poor"},
    "VKORC1": {"homozygous_reference": "G/G", "heterozygous": "A/G", "homozygous_alternate": "A/A"},
    "CYP2C9": {"homozygous_reference": "*1/*1", "heterozygous": "*1/*3", "homozygous_alternate": "*3/*3"},
    "SLCO1B1": {"homozygous_reference": "T/T", "heterozygous": "T/C", "homozygous_alternate": "C/C"},
    "TPMT": {"homozygous_reference": "Normal", "heterozygous": "Intermediate", "homozygous_alternate": "Poor"},
    "DPYD": {"homozygous_reference": "Normal", "heterozygous": "Reduced", "homozygous_alternate": "Deficient"},
    "HLA-B": {"homozygous_reference": "Negative", "heterozygous": "Positive", "homozygous_alternate": "Positive"},
    "CYP3A5": {"homozygous_reference": "Non-expresser", "heterozygous": "Expresser", "homozygous_alternate": "Expresser"},
    "ABCB1": {"homozygous_reference": "C/C", "heterozygous": "C/T", "homozygous_alternate": "T/T"},
    "MTHFR": {"homozygous_reference": "C/C", "heterozygous": "C/T", "homozygous_alternate": "T/T"},
    "LCT": {"homozygous_reference": "C/C", "heterozygous": "C/T", "homozygous_alternate": "T/T"},
}


def load_kb() -> List[Dict]:
    with open(DATA_PATH, "r") as f:
        return json.load(f)


def label_for(gene: str, zygosity: str, entry: Optional[Dict] = None) -> Optional[str]:
    """
    Convert a zygosity (homozygous_reference / heterozygous / homozygous_alternate)
    into the clinical label used in the KB, e.g. "*2/*2" or "Poor".
    The mapping lives in the KB entry itself ("zygosity_labels"), so a new gene only
    needs a JSON entry. The built-in table below is a fallback for older entries.
    """
    if entry and entry.get("zygosity_labels"):
        return entry["zygosity_labels"].get(zygosity)
    return ZYGOSITY_TO_LABEL.get(gene.upper(), {}).get(zygosity)


class KnowledgeBase:
    """
    Hybrid retrieval over the KB.

    Two retrievers, chosen with the RETRIEVER env var:
      - "embeddings" (default): sentence-transformers all-MiniLM-L6-v2 (CPU)
      - "tfidf": lightweight TF-IDF, no model download (used on free cloud tiers
        with small RAM). Also used automatically if the embedding model fails to load.

    On top of either one we add a keyword boost: if the question mentions a gene
    symbol or a drug name from an entry, that entry is pushed up. This is the
    "hybrid search" (semantic + keyword) and fixes cases where pure semantic
    search misses an exact drug name.
    """

    def __init__(self, retriever: Optional[str] = None):
        self.entries = load_kb()
        self.retriever = (retriever or os.environ.get("RETRIEVER", "embeddings")).lower()
        self._model = None
        self._embeddings = None
        self._tfidf = None
        self._tfidf_matrix = None
        self.active_retriever = None

    def _doc_texts(self):
        return [f"{e['gene']} {e.get('drug') or ''} {e['summary']}" for e in self.entries]

    def _ensure_tfidf(self):
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf_matrix = self._tfidf.fit_transform(self._doc_texts())
        self.active_retriever = "tfidf"

    def _tfidf_scores(self, query: str) -> np.ndarray:
        """TF-IDF similarity used as a cheap lexical-evidence check in any mode."""
        if self._tfidf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf_matrix = self._tfidf.fit_transform(self._doc_texts())
        return (self._tfidf_matrix @ self._tfidf.transform([query]).T).toarray().ravel()

    def _ensure_embeddings(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            self._embeddings = self._model.encode(self._doc_texts(), normalize_embeddings=True)
        self.active_retriever = "embeddings"

    def _base_scores(self, query: str) -> np.ndarray:
        if self.retriever == "embeddings":
            try:
                self._ensure_embeddings()
                q_emb = self._model.encode([query], normalize_embeddings=True)[0]
                return self._embeddings @ q_emb
            except Exception:
                self.retriever = "tfidf"  # fall back permanently for this process
        self._ensure_tfidf()
        q = self._tfidf.transform([query])
        return (self._tfidf_matrix @ q.T).toarray().ravel()

    def _keyword_boost(self, query: str) -> np.ndarray:
        words = set(re.findall(r"[a-z0-9\-\*]+", query.lower()))
        boost = np.zeros(len(self.entries))
        for i, e in enumerate(self.entries):
            if e["gene"].lower() in words:
                boost[i] += 1.0
            drug_words = {w for w in re.findall(r"[a-z]+", (e.get("drug") or "").lower()) if len(w) >= 5}
            for dw in drug_words:
                # prefix match handles plurals / stems, e.g. "statin" vs "statins"
                if any(qw.startswith(dw[:6]) or dw.startswith(qw[:6]) for qw in words if len(qw) >= 5):
                    boost[i] += 0.8
                    break
        if "lactose" in words or "lactase" in words:
            for i, e in enumerate(self.entries):
                if e["gene"] == "LCT":
                    boost[i] += 1.0
        return boost

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Return up to top_k relevant KB entries (similarity + keyword boost).

        Relevance guard: an entry is returned only if there is real evidence for it.
        - TF-IDF mode : the combined score must be above a small minimum.
        - Embeddings  : the entry needs a strong semantic match (>= SEMANTIC_MIN, default 0.45)
                        OR a gene/drug keyword match OR some word overlap (TF-IDF).
        So a question about something the KB does not cover (e.g. paracetamol) returns [],
        and the assistant says the information is not available instead of using unrelated entries.
        """
        base = self._base_scores(query)
        boost = self._keyword_boost(query)
        scores = base + boost
        if self.active_retriever == "tfidf":
            keep = scores > 0.05
        else:
            semantic_min = float(os.environ.get("SEMANTIC_MIN", "0.45"))
            keep = (base >= semantic_min) | (boost > 0) | (self._tfidf_scores(query) > 0.05)
        order = [i for i in np.argsort(scores)[::-1] if keep[i]][:top_k]
        return [self.entries[i] for i in order]

    def get_gene(self, gene: str) -> Optional[Dict]:
        for e in self.entries:
            if e["gene"].upper() == gene.upper():
                return e
        return None


if __name__ == "__main__":
    kb = KnowledgeBase()
    for r in kb.search("will ibuprofen upset my stomach or cause bleeding"):
        print(r["gene"], "-", r["summary"][:80])
