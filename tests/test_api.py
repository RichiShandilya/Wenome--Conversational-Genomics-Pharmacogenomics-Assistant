"""End-to-end API tests. Run with:  pytest -q   (no internet / API key needed)."""
import os
import tempfile

os.environ["RETRIEVER"] = "tfidf"          # no model download in tests
os.environ.pop("GROQ_API_KEY", None)       # force demo mode
os.environ["DEMO_USERNAME"] = "demoseed"        # auto-created demo account
os.environ["DEMO_PASSWORD"] = "demopass123"
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

DEMO = os.path.join(os.path.dirname(__file__), "..", "sample_vcf", "demo_patient.vcf")


def make_client():
    c = TestClient(app)
    c.__enter__()  # runs startup (creates tables)
    return c


def auth_header(client, name="priya", pw="secret123"):
    client.post("/signup", json={"username": name, "password": pw})
    token = client.post("/login", json={"username": name, "password": pw}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_health():
    c = make_client()
    assert c.get("/health").json()["status"] == "ok"


def test_signup_login_and_bad_password():
    c = make_client()
    assert c.post("/signup", json={"username": "sameer", "password": "secret123"}).status_code == 201
    assert c.post("/signup", json={"username": "sameer", "password": "secret123"}).status_code == 409
    assert c.post("/login", json={"username": "sameer", "password": "wrongpass"}).status_code == 401
    assert "token" in c.post("/login", json={"username": "sameer", "password": "secret123"}).json()


def test_protected_routes_need_token():
    c = make_client()
    assert c.post("/ask", json={"question": "clopidogrel?"}).status_code == 401
    assert c.get("/history").status_code == 401


def test_ask_requires_upload():
    c = make_client()
    h = auth_header(c, "nogenome")
    assert c.post("/ask", json={"question": "Will clopidogrel work?"}, headers=h).status_code == 400


def test_full_flow_demo_patient():
    c = make_client()
    h = auth_header(c, "flow")
    r = c.post("/upload-demo", headers=h)
    assert r.status_code == 200 and r.json()["variant_count"] == 20
    r = c.post("/ask", json={"question": "Will I respond well to clopidogrel?"}, headers=h)
    assert r.status_code == 200
    body = r.json()
    assert "CYP2C19" in body["context"] and "*2/*2" in body["context"]
    assert "not medical advice" in body["answer"]
    hist = c.get("/history", headers=h).json()["items"]
    assert len(hist) == 1 and hist[0]["question"].startswith("Will I respond")


def test_upload_real_file_and_isolated_per_user():
    c = make_client()
    h1 = auth_header(c, "userone")
    h2 = auth_header(c, "usertwo")
    with open(DEMO, "rb") as f:
        r = c.post("/upload", files={"file": ("demo.vcf", f, "text/plain")}, headers=h1)
    assert r.status_code == 200 and r.json()["variant_count"] == 20
    assert c.get("/variants", headers=h1).status_code == 200
    assert c.get("/variants", headers=h2).status_code == 404   # user two has nothing


def test_bad_upload_rejected():
    c = make_client()
    h = auth_header(c, "baduploader")
    r = c.post("/upload", files={"file": ("x.vcf", b"hello world, not a vcf", "text/plain")}, headers=h)
    assert r.status_code == 400


def test_out_of_scope_question():
    c = make_client()
    h = auth_header(c, "scope")
    c.post("/upload-demo", headers=h)
    r = c.post("/ask", json={"question": "What is the capital of France?"}, headers=h).json()
    assert "NO_RELEVANT_ENTRY" in r["context"]


def test_seeded_demo_account_is_ready_after_restart():
    """Simulates a fresh free-tier restart: demo account + demo patient already exist."""
    c = make_client()
    r = c.post("/login", json={"username": "demoseed", "password": "demopass123"})
    assert r.status_code == 200
    h = {"Authorization": f"Bearer {r.json()['token']}"}
    assert len(c.get("/variants", headers=h).json()["variants"]) == 20
