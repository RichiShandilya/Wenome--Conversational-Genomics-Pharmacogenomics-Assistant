"""
app.py
------
WeNome - Streamlit front-end.

Run with:
    streamlit run app.py

Flow:
  1. User uploads a VCF file (or uses the bundled demo file).
  2. We parse it in-memory (never written to disk -> privacy-first).
  3. User asks a plain-language question about a drug or trait.
  4. We run the RAG pipeline and show a grounded answer.
"""

import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))

from src.vcf_parser import parse_vcf
from src.knowledge_base import KnowledgeBase
from src.rag_pipeline import answer_question

load_dotenv()

st.set_page_config(page_title="WeNome - Genomics Assistant", page_icon="🧬", layout="centered")

st.title("🧬 WeNome")
st.caption("Conversational Genomics & Pharmacogenomics Assistant — ask plain-language questions about your genetic data.")

if not os.environ.get("GROQ_API_KEY"):
    st.info(
        "No GROQ_API_KEY found in your environment — the app will run in **demo mode** "
        "and show the raw retrieved facts instead of an LLM-written answer. "
        "Set GROQ_API_KEY (free tier at console.groq.com) in a `.env` file to enable full answers.",
        icon="ℹ️",
    )

# ---------- Session state ----------
if "variants" not in st.session_state:
    st.session_state.variants = None
if "kb" not in st.session_state:
    st.session_state.kb = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------- Sidebar: upload ----------
with st.sidebar:
    st.header("1. Upload your genetic data")
    uploaded = st.file_uploader("VCF file", type=["vcf", "txt"])
    use_demo = st.button("Use bundled demo patient instead")

    st.markdown("---")
    st.markdown(
        "**Privacy note:** your file is parsed in memory for this session only "
        "and is never written to permanent storage or sent anywhere except the "
        "specific gene names relevant to your question (sent to the LLM API as text)."
    )

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".vcf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        st.session_state.variants = parse_vcf(tmp_path)
        os.unlink(tmp_path)
        st.success(f"Parsed {len(st.session_state.variants)} variants.")

    if use_demo:
        demo_path = os.path.join(os.path.dirname(__file__), "sample_vcf", "demo_patient.vcf")
        st.session_state.variants = parse_vcf(demo_path)
        st.success(f"Loaded demo patient with {len(st.session_state.variants)} variants.")

# ---------- Main: chat ----------
st.header("2. Ask a question")

if st.session_state.variants is None:
    st.warning("Upload a VCF file or click 'Use bundled demo patient' in the sidebar to get started.")
else:
    with st.expander("View parsed genotypes"):
        for v in st.session_state.variants.values():
            st.write(f"**{v.gene or 'Unknown gene'}** ({v.rsid}) — GT: `{v.genotype_raw}` -> {v.zygosity()}")

    if st.session_state.kb is None:
        with st.spinner("Loading pharmacogenomics knowledge base..."):
            st.session_state.kb = KnowledgeBase()

    example_qs = [
        "Will I respond well to clopidogrel?",
        "Is it safe for me to take ibuprofen regularly?",
        "Do I need a different statin dose?",
        "Am I lactose intolerant?",
    ]
    q_choice = st.selectbox("Try an example question, or type your own below:", ["-- type your own --"] + example_qs)

    question = st.text_input("Your question", value="" if q_choice == "-- type your own --" else q_choice)

    if st.button("Ask WeNome") and question.strip():
        with st.spinner("Retrieving relevant genomic guidance..."):
            result = answer_question(question, st.session_state.kb, st.session_state.variants)
        st.session_state.chat_history.append((question, result["answer"], result["context"]))

    for q, a, ctx in reversed(st.session_state.chat_history):
        st.markdown(f"**You:** {q}")
        st.markdown(f"**WeNome:** {a}")
        with st.expander("Show retrieved sources (why WeNome said this)"):
            st.text(ctx)
        st.markdown("---")
