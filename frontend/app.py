"""
frontend/app.py - WeNome Streamlit client (talks to the FastAPI backend over HTTP).

Run:  streamlit run frontend/app.py
Backend URL: set API_URL in .streamlit/secrets.toml (cloud) or as an env var; default localhost:8000.
"""
import os

import requests
import streamlit as st

st.set_page_config(page_title="WeNome", page_icon="🧬", layout="centered")


def api_url() -> str:
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"].rstrip("/")
    except Exception:
        pass
    return os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


API = api_url()


def call(method, path, **kw):
    """Call the backend; returns (ok, data_or_error_message)."""
    headers = kw.pop("headers", {})
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        r = requests.request(method, f"{API}{path}", headers=headers, timeout=90, **kw)
    except requests.exceptions.RequestException:
        return False, ("Cannot reach the backend. If it is hosted on a free tier it may be waking up - "
                       "wait ~1 minute and try again.")
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.ok:
        return True, data
    detail = data.get("detail", f"Error {r.status_code}")
    if isinstance(detail, list):  # pydantic validation errors
        detail = "; ".join(d.get("msg", "invalid input") for d in detail)
    if r.status_code == 401 and st.session_state.get("token"):
        st.session_state.token = None
        detail = "Session expired. Please log in again."
    return False, detail


st.title("🧬 WeNome")
st.caption("Conversational Genomics & Pharmacogenomics Assistant  |  Full-stack: Streamlit → FastAPI → SQLite + RAG")

# ---------------- auth ----------------
if not st.session_state.get("token"):
    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
    with tab_login:
        u = st.text_input("Username", key="li_u")
        p = st.text_input("Password", type="password", key="li_p")
        if st.button("Log in"):
            ok, data = call("POST", "/login", json={"username": u, "password": p})
            if ok:
                st.session_state.token, st.session_state.username = data["token"], data["username"]
                st.rerun()
            else:
                st.error(data)
    with tab_signup:
        u2 = st.text_input("Choose a username (letters, numbers, _)", key="su_u")
        p2 = st.text_input("Choose a password (min 6 characters)", type="password", key="su_p")
        if st.button("Create account"):
            ok, data = call("POST", "/signup", json={"username": u2, "password": p2})
            if ok:
                st.success(data["message"])
            else:
                st.error(data)
    st.info("Demo tip: create an account, log in, then click **Use demo patient**.")
    st.stop()

# ---------------- logged in ----------------
with st.sidebar:
    st.write(f"👤 **{st.session_state.get('username', '')}**")
    if st.button("Log out"):
        call("POST", "/logout")
        for k in ("token", "username", "answers"):
            st.session_state.pop(k, None)
        st.rerun()
    st.markdown("---")
    st.header("1. Genetic data")
    up = st.file_uploader("Upload VCF (max 2 MB)", type=["vcf", "txt"])
    if up is not None and st.button("Upload file"):
        ok, data = call("POST", "/upload", files={"file": (up.name, up.getvalue(), "text/plain")})
        if ok:
            st.success(f"Parsed {data['variant_count']} variants.")
        else:
            st.error(data)
    if st.button("Use demo patient"):
        ok, data = call("POST", "/upload-demo")
        if ok:
            st.success(f"Loaded demo patient ({data['variant_count']} variants).")
        else:
            st.error(data)
    st.markdown("---")
    ok, h = call("GET", "/health")
    st.caption(("🟢 Backend online" if ok else "🔴 Backend offline") +
               ("" if not ok else (" · LLM on" if h.get("llm_configured") else " · demo mode (no LLM key)")))
    st.caption("Educational tool - not medical advice. Use synthetic/demo data only.")

ok, genome = call("GET", "/variants")
if not ok:
    st.warning("Upload a VCF file or click **Use demo patient** in the sidebar to begin.")
    st.stop()

with st.expander(f"Parsed genotypes ({genome['filename']})"):
    for v in genome["variants"]:
        st.write(f"**{v['gene'] or 'Unknown'}** ({v['rsid']}) · GT `{v['genotype_raw']}` → {v['zygosity']}")

st.header("2. Ask a question")
examples = ["Will I respond well to clopidogrel?", "Is it safe for me to take ibuprofen regularly?",
            "Do I need a different statin dose?", "Am I lactose intolerant?"]
choice = st.selectbox("Try an example or type your own:", ["-- type your own --"] + examples)
question = st.text_input("Your question", value="" if choice.startswith("--") else choice)

if st.button("Ask WeNome") and question.strip():
    with st.spinner("Retrieving guidance and generating answer..."):
        ok, data = call("POST", "/ask", json={"question": question})
    if ok:
        st.session_state.latest = (question, data)
    else:
        st.error(data)

if st.session_state.get("latest"):
    q, d = st.session_state.latest
    st.markdown(f"**You:** {q}")
    st.markdown(f"**WeNome:** {d['answer']}")
    with st.expander("Show retrieved sources (why WeNome said this)"):
        st.text(d["context"])

st.header("3. Your history")
ok, hist = call("GET", "/history")
if ok and hist["items"]:
    for item in hist["items"][:10]:
        with st.expander(item["question"]):
            st.markdown(item["answer"])
else:
    st.caption("No questions yet.")
