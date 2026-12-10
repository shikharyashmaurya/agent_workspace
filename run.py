import subprocess
import sys
import os
import time

# Force Python processes to execute with UTF-8 stdio encoding
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

base_dir = os.path.dirname(os.path.abspath(__file__))

# Auto-detect project virtual environment python executable if available
venv_candidates = [
    os.path.join(base_dir, "..", ".venv", "bin", "python"),
    os.path.join(base_dir, ".venv", "bin", "python"),
]
python_exe = sys.executable
for cand in venv_candidates:
    cand_abs = os.path.abspath(cand)
    if os.path.isfile(cand_abs) and os.access(cand_abs, os.X_OK):
        python_exe = cand_abs
        break


print("=" * 70)
print("     🚀 Unified Agentic Workspace Server Runner 🚀")
print("=" * 70)

# Path definitions
if "--eval" in sys.argv:
    print("=" * 70)
    print("     🧪 Running DeepEval LLM Evaluation Suite 🧪")
    print("=" * 70)
    eval_dir = os.path.join(base_dir, "tests", "evals")
    cmd = [python_exe, "-m", "pytest", eval_dir, "-v"]
    res = subprocess.run(cmd, cwd=base_dir)
    sys.exit(res.returncode)

backend_module = "src.backend.main:app"
streamlit_app_path = os.path.join(base_dir, "src", "ui", "app.py")

processes = []

try:
    print("1. Launching FastAPI Backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen([
        python_exe, "-m", "uvicorn", backend_module,
        "--host", "127.0.0.1", "--port", "8000", "--reload"
    ], cwd=base_dir)
    processes.append(backend_proc)
    
    # Wait for the backend to initialize (including MCP tool loading)
    time.sleep(3)
    
    print("2. Launching Streamlit UI on http://127.0.0.1:8501 ...")
    st_env = os.environ.copy()
    st_env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    st_env["STREAMLIT_SERVER_HEADLESS"] = "true"
    streamlit_proc = subprocess.Popen([
        python_exe, "-m", "streamlit", "run", streamlit_app_path,
        "--server.port", "8501", "--server.address", "127.0.0.1",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false"
    ], cwd=base_dir, env=st_env)
    processes.append(streamlit_proc)
    
    print("-" * 70)
    print("Both services are running in background processes.")
    print("Press Ctrl+C to terminate both servers.")
    print("-" * 70)
    
    # Keep main script alive
    while True:
        # Check if any process terminated unexpectedly
        for p in processes:
            if p.poll() is not None:
                print(f"Error: One of the background processes terminated with code {p.returncode}")
                raise KeyboardInterrupt
        time.sleep(1)
        
except KeyboardInterrupt:
    print("\nShutting down both background servers cleanly...")
    for p in processes:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            p.kill()
    print("Clean shutdown complete.")
sys.exit(0)
