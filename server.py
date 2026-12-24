"""M6: the web backend. A FastAPI server that exposes CodeGrill as a REST API and serves the web page.

Run locally:  uvicorn server:app --reload     then open http://localhost:8000
"""
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import chromadb
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from index_repo import build_index
from interview_agent import InterviewSession

@asynccontextmanager
async def lifespan(app):
    """On a fresh server (e.g. after a restart in the cloud), index a demo repo automatically."""
    demo = os.environ.get("DEMO_REPO")
    if demo and not chromadb.PersistentClient(path="vector_db").list_collections():
        threading.Thread(target=build_index, args=(demo,), daemon=True).start()
    yield


app = FastAPI(title="CodeGrill API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

jobs = {}        # indexing jobs running in the background: job_id -> {"log": [...], "done": bool, ...}
sessions = {}    # live interviews: session_id -> InterviewSession
GITHUB_URL = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+/?$")
MAX_SESSIONS = 50                                  # old interviews are dropped so memory can't grow forever

# ---------- rate limiting: a public demo must protect its (free) API key from abuse ----------
LIMITS = {"index": int(os.environ.get("INDEX_PER_HOUR", 3)), "interview": int(os.environ.get("INTERVIEWS_PER_HOUR", 6))}
hits = defaultdict(deque)                          # (ip, action) -> times of recent requests


def rate_limit(request: Request, action: str):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    q, now = hits[(ip, action)], time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= LIMITS[action]:
        raise HTTPException(429, f"Demo limit reached ({LIMITS[action]} per hour). Please try again later.")
    q.append(now)




# ---------- request bodies (pydantic checks the incoming JSON for us) ----------
class IndexRequest(BaseModel):
    url: str


class StartRequest(BaseModel):
    repo: str


class AnswerRequest(BaseModel):
    text: str


# ---------- endpoints ----------
@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/repos")
def list_repos():
    """Repos that are already indexed, so you can skip straight to the interview."""
    return [c.name for c in chromadb.PersistentClient(path="vector_db").list_collections()]


@app.post("/api/index")
def start_indexing(req: IndexRequest, request: Request):
    """Indexing takes a while, so we run it in a background thread and let the page poll for progress."""
    url = req.url.strip()
    if not GITHUB_URL.match(url):            # never pass unchecked user input to a command like git
        raise HTTPException(400, "Please paste a link like https://github.com/user/repo")
    rate_limit(request, "index")
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"log": [], "done": False, "repo": None, "error": None}

    def work():
        try:
            repo, n = build_index(url, log=jobs[job_id]["log"].append)
            jobs[job_id].update(repo=repo, done=True)
            jobs[job_id]["log"].append(f"Done! Indexed {n} chunks.")
        except BaseException as e:            # SystemExit too, so the page never waits forever
            jobs[job_id].update(error=str(e) or "Indexing failed", done=True)

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/index/{job_id}")
def indexing_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[job_id]


@app.post("/api/interview")
def start_interview(req: StartRequest, request: Request):
    if req.repo not in list_repos():
        raise HTTPException(404, "That repo isn't indexed yet")
    rate_limit(request, "interview")
    if len(sessions) >= MAX_SESSIONS:
        sessions.pop(next(iter(sessions)))   # forget the oldest interview
    session_id = uuid.uuid4().hex
    sessions[session_id] = InterviewSession(req.repo)
    return {"session_id": session_id, "events": sessions[session_id].start()}


@app.post("/api/interview/{session_id}/answer")
def answer(session_id: str, req: AnswerRequest):
    session = sessions.get(session_id)
    if session is None or session.pending is None:
        raise HTTPException(400, "This interview isn't waiting for an answer")
    if not req.text.strip():
        raise HTTPException(400, "Type an answer first")
    return {"events": session.answer(req.text[:2000])}     # cap length: a guardrail against huge inputs
