"""
rag_pipeline.py
----------------
The core "brain" of WeNome. Given a user's parsed VCF and a free-text
question, this module:

  1. Retrieves the most relevant knowledge-base entries for the question
     (semantic search over pharmacogenomics summaries).
  2. Looks up the user's own genotype for each relevant gene.
  3. Builds a grounded prompt (question + retrieved facts + user's genotype)
     so the LLM answers ONLY from retrieved data, not from its own
     un-verified memory -- this is the key accuracy safeguard for a
     medical-adjacent RAG system.
  4. Calls a free-tier LLM API (Groq by default) to produce a plain-language
     answer, and falls back to a template answer if no API key is set so
     the app still works for a demo/offline run.
"""

import os
from typing import Dict, List

from src.knowledge_base import KnowledgeBase, label_for
from src.vcf_parser import Variant


SYSTEM_PROMPT = """You are WeNome, a pharmacogenomics explainer assistant.

Rules you must always follow:
1. Only use the CONTEXT provided below to answer. Do not invent gene-drug
   relationships that are not in the context.
2. Always write in simple, plain language a non-scientist can understand.
3. Always end your answer with: "This is educational information, not
   medical advice -- please confirm any medication decisions with a doctor
   or pharmacist."
4. If the context does not contain information relevant to the question,
   say so honestly instead of guessing.
5. Only discuss a drug or trait if it is named in the CONTEXT. If the user asks
   about a drug that does not appear in the CONTEXT, say that WeNome has no
   pharmacogenomic information about it and do not talk about other drugs.
"""


def build_context(question: str, kb: KnowledgeBase, user_variants: Dict[str, Variant], top_k: int = 3) -> str:
    """Retrieve relevant KB entries and attach the user's own genotype to each."""
    hits: List[Dict] = kb.search(question, top_k=top_k)
    if not hits:
        return "NO_RELEVANT_ENTRY: the knowledge base has no entry related to this question."
    context_blocks = []

    for entry in hits:
        gene = entry["gene"]
        genotype_line = "No genetic data found for this gene in the uploaded file."

        user_variant = None
        for v in user_variants.values():
            if v.gene and v.gene.upper() == gene.upper():
                user_variant = v
                break

        if user_variant:
            label = label_for(gene, user_variant.zygosity(), entry) or user_variant.zygosity()
            effect = entry["genotype_effects"].get(label, "No specific guidance available for this exact genotype label.")
            genotype_line = f"User's genotype for {gene}: {label}. Clinical note: {effect}"

        block = (
            f"[Gene: {gene} | Drug(s): {entry.get('drug') or 'N/A (trait marker)'}]\n"
            f"General summary: {entry['summary']}\n"
            f"{genotype_line}"
        )
        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def _fallback_answer(context: str) -> str:
    """Used when no LLM API key is configured -- still demonstrates the RAG retrieval."""
    return (
        "[Demo mode - no LLM API key set, showing raw retrieved context instead of a "
        "generated answer]\n\n"
        f"{context}\n\n"
        "This is educational information, not medical advice -- please confirm any "
        "medication decisions with a doctor or pharmacist."
    )


def _call_llm(question: str, context: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return _fallback_answer(context)

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise ValueError("empty answer from LLM")
        return text
    except Exception as exc:  # rate limit (429), wrong model, network, empty reply...
        return (
            f"[LLM unavailable right now ({type(exc).__name__}) - showing the retrieved "
            "facts instead]\n\n" + _fallback_answer(context)
        )


def answer_question(question: str, kb: KnowledgeBase, user_variants: Dict[str, Variant]) -> Dict:
    """Full RAG call: returns both the answer and the retrieved context (for transparency in the UI)."""
    context = build_context(question, kb, user_variants)
    answer = _call_llm(question, context)
    return {"answer": answer, "context": context}
