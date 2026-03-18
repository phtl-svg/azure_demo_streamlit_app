# Real-Time AI Support Assistant (POC)

A production-thinking Proof-of-Concept for a SaaS support chatbot built with:

- **LangGraph** — stateful, multi-step AI workflow engine
- **FastAPI** — clean backend API layer
- **Streamlit** — responsive frontend UI

Architecture:

```
Streamlit UI → FastAPI → LangGraph (Intent → Retrieve → Response → Safety) → LLM
```

## Project Structure

```
realtime_ai_poc/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── graph.py             # LangGraph workflow definition
│   ├── config.py            # Environment & settings (pydantic-settings)
│   └── logging_config.py    # Centralized logging setup
├── frontend/
│   ├── app.py               # Streamlit UI
│   └── api_client.py        # Backend communication layer
├── .env.example
├── .gitignore
└── requirements.txt
```

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
.venv\Scripts\activate      # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

## Running

### Start the backend (from project root)

```bash
uvicorn backend.main:app --reload
```

Backend runs at: http://localhost:8000
Interactive API docs: http://localhost:8000/docs

### Start the frontend (new terminal, from project root)

```bash
streamlit run frontend/app.py
```

Frontend runs at: http://localhost:8501

## LangGraph Pipeline

| Node       | Role                                          |
|------------|-----------------------------------------------|
| `intent`   | Classifies user message into billing / technical / account / general |
| `retrieve` | Fetches relevant docs from Chroma vector store (RAG) |
| `response` | Generates a grounded answer from retrieved context |
| `safety`   | Filters restricted topics (medical/legal advice) |

## Notes

- The Chroma vector store starts empty. Add your own documents to `chroma_db/` to ground answers in real product documentation.
- Keyword safety filtering is demo-level only. Use a moderation API for production.
- This POC returns full responses (no token-by-token streaming).
