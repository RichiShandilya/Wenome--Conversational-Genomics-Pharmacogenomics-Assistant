"""
main.py - WeNome FastAPI backend.

Run locally:   uvicorn backend.main:app --reload --port 8000
API docs:      http://localhost:8000/docs   (auto-generated Swagger UI)

Endpoints
  GET  /health
  POST /signup         {username, password}
  POST /login          {username, password} -> {token}
  POST /logout
  POST /upload         multipart VCF file
  POST /upload-demo    load the bundled synthetic demo patient
  GET  /variants
  POST /ask            {question} -> {answer, context}
  GET  /history
"""
import os
import re
from contextlib import asynccontextmanager
import sqlite3
import sys
import tempfile
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:  # read GROQ_API_KEY etc. from the .env file in the project root
    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

from backend import auth, db  # noqa: E402
from src.knowledge_base import KnowledgeBase  # noqa: E402
from src.rag_pipeline import answer_question  # noqa: E402
from src.vcf_parser import Variant, parse_vcf  # noqa: E402

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
DEMO_VCF = os.path.join(ROOT, "sample_vcf", "demo_patient.vcf")

def seed_demo_user():
    """
    Free hosting (e.g. Render free tier) wipes the SQLite file on every restart/redeploy.
    If DEMO_USERNAME and DEMO_PASSWORD are set as environment variables, this recreates that
    account (with the demo patient already loaded) at startup, so nobody has to sign up again.
    The credentials live only in environment variables, never in the repository.
    """
    username, password = os.environ.get("DEMO_USERNAME"), os.environ.get("DEMO_PASSWORD")
    if not username or not password or db.get_user_by_name(username.lower()):
        return
    pw_hash, salt = auth.hash_password(password)
    user_id = db.create_user(username.lower(), pw_hash, salt)
    _store_variants(user_id, "demo_patient.vcf", DEMO_VCF)


@asynccontextmanager
async def lifespan(_app):
    db.init_db()
    seed_demo_user()
    yield


app = FastAPI(title="WeNome API", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_kb: Optional[KnowledgeBase] = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


# ---------- schemas ----------
class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=6, max_length=100)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


# ---------- auth dependency ----------
def current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing token. Please log in.")
    user = db.get_user_by_token(authorization.split(" ", 1)[1].strip())
    if not user:
        raise HTTPException(401, "Invalid or expired token. Please log in again.")
    return user


# ---------- routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(os.environ.get("GROQ_API_KEY"))}


@app.post("/signup", status_code=201)
def signup(creds: Credentials):
    if not re.fullmatch(r"[A-Za-z0-9_]+", creds.username):
        raise HTTPException(400, "Username may only contain letters, numbers and underscore.")
    pw_hash, salt = auth.hash_password(creds.password)
    try:
        db.create_user(creds.username.lower(), pw_hash, salt)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Username already taken.")
    return {"message": "Account created. You can log in now."}


@app.post("/login")
def login(creds: Credentials):
    user = db.get_user_by_name(creds.username.lower())
    if not user or not auth.verify_password(creds.password, user["password_hash"], user["salt"]):
        raise HTTPException(401, "Wrong username or password.")
    token = auth.new_token()
    db.create_session(token, user["id"])
    return {"token": token, "username": user["username"]}


@app.post("/logout")
def logout(authorization: Optional[str] = Header(default=None), user=Depends(current_user)):
    db.delete_session(authorization.split(" ", 1)[1].strip())
    return {"message": "Logged out."}


def _store_variants(user_id: int, filename: str, path: str):
    parsed = parse_vcf(path)
    if not parsed:
        raise HTTPException(400, "No valid variants found. Is this a VCF file with tab-separated rows?")
    variants = [
        {"chrom": v.chrom, "pos": v.pos, "rsid": v.rsid, "ref": v.ref, "alt": v.alt,
         "gene": v.gene, "genotype_raw": v.genotype_raw, "zygosity": v.zygosity()}
        for v in parsed.values()
    ]
    db.save_genome(user_id, filename, variants)
    return variants


@app.post("/upload")
async def upload(file: UploadFile = File(...), user=Depends(current_user)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (limit 2 MB). WeNome is built for small demo VCFs.")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "File is not a text VCF.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".vcf") as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        variants = _store_variants(user["id"], file.filename or "upload.vcf", path)
    finally:
        os.unlink(path)  # raw file is never kept
    return {"filename": file.filename, "variant_count": len(variants)}


@app.post("/upload-demo")
def upload_demo(user=Depends(current_user)):
    variants = _store_variants(user["id"], "demo_patient.vcf", DEMO_VCF)
    return {"filename": "demo_patient.vcf", "variant_count": len(variants)}


@app.get("/variants")
def variants(user=Depends(current_user)):
    g = db.get_genome(user["id"])
    if not g:
        raise HTTPException(404, "No genome uploaded yet.")
    return g


@app.post("/ask")
def ask(q: Question, user=Depends(current_user)):
    g = db.get_genome(user["id"])
    if not g:
        raise HTTPException(400, "Upload a VCF file (or use the demo patient) first.")
    user_variants = {
        v["rsid"]: Variant(v["chrom"], v["pos"], v["rsid"], v["ref"], v["alt"], v["gene"], v["genotype_raw"])
        for v in g["variants"]
    }
    result = answer_question(q.question, get_kb(), user_variants)
    db.add_history(user["id"], q.question, result["answer"], result["context"])
    return result


@app.get("/history")
def history(user=Depends(current_user)):
    return {"items": db.get_history(user["id"])}
