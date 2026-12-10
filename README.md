# Unified Agentic Workspace

An asynchronous LangGraph-based agentic workspace featuring a FastAPI backend, MCP tool server, Streamlit UI, multi-provider LLM key rotation, RAG memory vault, CSV analytics pipeline, and automated evaluations.

## Project Structure

- `src/agents.py` — LangGraph agent orchestration and tool routing
- `src/key_manager.py` — Multi-provider API key rotation (Gemini, Groq, OpenAI, Anthropic, HuggingFace)
- `src/mcp_server.py` — FastMCP server exposing workspace tools
- `src/tools/` — Modular agent tools (web search, math, files, weather, memory vault, YouTube, plotting, RAG, Python execution, CSV analysis, Instagram)
- `src/csv_analyst/` — Automated CSV profiling, statistics, PCA, and anomaly detection pipeline
- `src/backend/` — FastAPI server
- `src/ui/` — Streamlit web interface
- `src/services/` — Background scheduler and deduplication services
- `tests/evals/` — DeepEval evaluation suite
- `run.py` — Unified launcher for backend + Streamlit UI (and `--eval` runner)

## Setup

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `src/.env.example` to `src/.env` and add your API keys:
   ```bash
   cp src/.env.example src/.env
   ```

## Running the Application

Start both the FastAPI backend (`http://127.0.0.1:8000`) and Streamlit UI (`http://127.0.0.1:8501`):

```bash
python run.py
```

### Running with Docker

```bash
docker compose up --build
```

## Testing & Evaluations

Run unit tests:
```bash
PYTHONPATH=src python -m unittest src/test_app.py
```

Run the DeepEval suite:
```bash
python run.py --eval
```
