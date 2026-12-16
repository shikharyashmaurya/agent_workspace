# Unified Agentic Workspace & Analytics Engine

An asynchronous LangGraph-based agentic workspace featuring a decoupled **FastAPI backend** and **Streamlit web UI**, **FastMCP** tool server, automated **Playwright + OCR visual web QA validation**, a stateful **CSV profiling & analytics engine**, local **SQLite vector RAG memory vault**, and **multi-provider API key rotation**.

## Features

- **Asynchronous LangGraph Workflows**: Orchestrates tool-calling loops, dynamic semantic tool routing (`warmup_tool_embedding_cache` + vectorized cosine similarity + `System Tool Index`), and human-in-the-loop (HITL) approvals via `AsyncSqliteSaver`.
- **Multi-Provider API Key Rotation**: Rotates across Groq, Gemini, OpenAI, Anthropic, and HuggingFace keys with automatic rate-limit cooldown and failover.
- **Decoupled Backend & Frontend**: FastAPI server exposing REST + SSE streaming endpoints paired with a Streamlit dashboard, plus an interactive terminal CLI (`src/main.py`).
- **Playwright + OCR Visual Web Validator (`src/validator/`)**: Extracts DOM elements and OCR text blocks, builds deterministic Playwright QA test plans, and executes them headlessly.
- **Stateful CSV Analytics Engine (`src/csv_analyst/`)**: Automated profiling, outlier detection (IQR), PCA, KMeans/Isolation Forest anomaly detection, and plots.
- **Local Vector RAG Memory Vault**: Semantic memory storage and document ingestion (`PDF`/`TXT`/`MD`) backed by `sqlite-vec` and `all-MiniLM-L6-v2`.
- **Scheduled Webhooks & Tools**: Web search, webpage fetching, Python sandbox execution, math evaluation, weather, YouTube transcript summarization, plotting, and Instagram publishing.

## Prerequisites

- **Python**: 3.10+
- **Tesseract OCR** (optional, required for visual OCR in `validate_web_page`):
  - Linux: `sudo apt-get install tesseract-ocr` / `sudo dnf install tesseract`
  - macOS: `brew install tesseract`

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```

3. **Configure environment variables:**
   Copy `src/.env.example` to `src/.env` and add your API keys:
   ```bash
   cp src/.env.example src/.env
   ```

## Running the Application

### Option A: Unified Launcher (Backend + UI)
Start both the FastAPI backend (`http://127.0.0.1:8000`) and Streamlit UI (`http://127.0.0.1:8501`):
```bash
python run.py
```

### Option B: Docker
```bash
docker compose up --build
```

### Option C: Terminal CLI
```bash
python src/main.py
```

## Testing & Evaluations

Run unit tests:
```bash
PYTHONPATH=src python -m unittest test_app -v
```

Run semantic tool routing benchmark:
```bash
pytest tests/test_semantic_tool_benchmark.py -v
```

Run the DeepEval suite:
```bash
python run.py --eval
```
