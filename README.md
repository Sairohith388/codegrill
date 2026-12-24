---
title: CodeGrill
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# CodeGrill: an AI interviewer that grills you on your own code

Paste a GitHub repo. CodeGrill reads the code, then an AI **agent** interviews you about it by voice or text, follows up when your answer is vague, and **grades every answer against what the code actually does**.

**Live demo:** [huggingface.co/spaces/slize38/codegrill](https://huggingface.co/spaces/slize38/codegrill) · **Demo video:** _add link here_

![Interview screen](preview/interview.png)

## Why
With AI writing more and more code, "it's on my GitHub" no longer proves you understand it. CodeGrill checks that understanding, the way a real technical interviewer would.

## Features
- **Whole-repo understanding (RAG):** code is split into functions with Python's `ast` parser, embedded with `gemini-embedding-2`, and stored in **ChromaDB**.
- **Autonomous interviewer agent:** a tool-calling loop (`search_code`, `ask_candidate`, `end_interview`) where the LLM decides what to read and what to ask next.
- **LLM-as-a-judge with structured output:** a separate grader at temperature 0 returns a validated Pydantic `Grade` (score, verdict, reason, what's missing).
- **Eval suite:** 8 golden cases (perfect, vague, wrong, bluffing, prompt injection...) measure the judge's accuracy and consistency.
- **Voice mode:** speech-to-text for answers and natural text-to-speech for questions (Web Speech API).
- **Web app:** FastAPI REST backend plus a custom HTML/CSS/JS frontend.

## Architecture
```mermaid
flowchart LR
    U[Browser UI<br/>HTML/CSS/JS + voice] -- REST/JSON --> API[FastAPI server]
    API --> IDX[Indexer<br/>clone → chunk → embed]
    IDX --> VDB[(ChromaDB<br/>vector store)]
    API --> AG[Interviewer agent<br/>think → act → observe]
    AG -- search_code --> VDB
    AG -- ask_candidate --> J[Judge LLM<br/>temp 0, JSON schema]
    AG & J --> G[Gemini API]
```

## Evals
| Version | Accuracy | Notes |
|---|---|---|
| v1 judge | 75% (6/8) | Gave 10/10 to correct-but-shallow answers |
| v2 judge | **100% (8/8)** | Rubric rule: no explanation of *why* means max 7. Resists prompt injection |

Run them with `python evals.py`.

## Design decisions
- **Grading is enforced in code, not left to the agent.** `ask_candidate` always calls the judge, so the agent can't skip grading or grade itself.
- **Separate interviewer and judge.** Different jobs, different prompts, different temperatures.
- **Guardrails:** max agent steps, input length caps, GitHub-URL validation before `git clone`, HTML-escaping of all LLM output, and per-IP rate limits on the public demo.
- **Model fallbacks** keep the app up when a free-tier model is overloaded. Trade-off: the grader can change between runs, which shows up in the consistency eval.

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
set GEMINI_API_KEY=your-key     # free key from https://aistudio.google.com/apikey
uvicorn server:app --reload     # open http://localhost:8000
```

## Project journey
The `milestones/` folder keeps every step of the build, numbered in order:
`01_hello.py` (first LLM call) → `02_interview.py` (chat loop) → `03_grill.py` (scoring) → `04_embed_demo.py` (embeddings) → `05_grill_repo.py` (RAG) → `06_agent.py` (tool calling) → `evals.py` → `server.py` + `static/` (web app and voice).

## Project structure
```
codegrill/
├── server.py            # FastAPI web server (start here)
├── interview_agent.py   # the interviewer agent (tool-calling loop)
├── index_repo.py        # clone → chunk → embed → store
├── common.py            # shared LLM, embedding and judge helpers
├── evals.py             # eval suite for the judge
├── static/              # frontend: index.html, style.css, app.js
├── milestones/          # the step-by-step learning scripts
├── preview/             # screenshots for this README
├── Dockerfile           # how the cloud builds the app
└── requirements.txt
```

## Tech
Python · Gemini API (`google-genai`) · ChromaDB · FastAPI · Pydantic · Web Speech API · Docker
