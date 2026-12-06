# WeNome v2 - Run & Deploy

## A. Run locally (2 terminals, both inside the `wenome` folder, venv active)
```
pip install -r requirements.txt

# Terminal 1 - backend  (API docs: http://localhost:8000/docs)
uvicorn backend.main:app --reload --port 8000

# Terminal 2 - frontend
streamlit run frontend/app.py
```
Old single-file version still works: `streamlit run app.py`
Tests: `pytest -q`  (no internet or API key needed)

## B. Deploy backend on Render (free)
1. Push repo to GitHub (check `.env` is NOT committed).
2. render.com -> New -> Blueprint (or Web Service) -> select repo. `render.yaml` is read automatically.
3. In Environment add `GROQ_API_KEY` = your key. Deploy.
4. Open `https://<your-service>.onrender.com/health` -> should show {"status":"ok"}.
Notes: free service sleeps after ~15 min idle (first request ~1 min). Its SQLite file is wiped on
redeploy/restart, so accounts must be re-created. Open /health 5 minutes before the demo.

## C. Deploy frontend on Streamlit Community Cloud (free)
1. share.streamlit.io -> New app -> your repo, branch `main`, main file `frontend/app.py`.
2. Advanced settings -> Secrets:
   `API_URL = "https://<your-service>.onrender.com"`
3. Deploy. Share the app URL with your mentor.

## Architecture
Streamlit (frontend/app.py) -> HTTP/JSON -> FastAPI (backend/main.py) -> SQLite (users, sessions, genomes, history)
                                                  \-> src/: VCF parser, hybrid retrieval (embeddings|TF-IDF + keyword), RAG, Groq LLM


## D. CI/CD with GitHub Actions (.github/workflows/ci.yml)
**CI (every push / pull request):** install deps -> flake8 (syntax/undefined names) -> `pytest` (8 API tests,
TF-IDF mode, no API key, no model download) -> Docker image build check.
**CD (push to `main`, only if CI is green):** calls the Render *Deploy Hook*, so broken code never reaches the cloud.
The Streamlit frontend redeploys by itself on every push to `main` (Streamlit Community Cloud).

One-time setup
1. Push the repo to GitHub. Open the **Actions** tab - the first run starts automatically.
2. Render dashboard -> your service -> Settings -> **Deploy Hook** -> copy the URL.
3. GitHub repo -> Settings -> Secrets and variables -> Actions -> **New repository secret**
   Name: `RENDER_DEPLOY_HOOK_URL`  Value: the URL. (Do NOT put GROQ_API_KEY in GitHub; it lives only in Render.)
4. `render.yaml` has `autoDeploy: false`, so Render deploys only when the pipeline triggers it.
   (If you created the service manually: Settings -> Auto-Deploy -> Off.)

Add this badge to the top of README.md (replace USER/REPO):
`![CI](https://github.com/USER/REPO/actions/workflows/ci.yml/badge.svg)`
