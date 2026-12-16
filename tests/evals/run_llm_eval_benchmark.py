#!/usr/bin/env python3
import os
import sys
import subprocess

def main():
    """Standalone CLI runner for executing the LLM Tool Calling & Model Suitability Benchmark."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    agent_dir = os.path.abspath(os.path.join(current_dir, "../.."))
    test_file = os.path.join(current_dir, "test_llm_tool_calling_eval.py")
    
    # Locate virtual environment pytest executable
    venv_pytest = os.path.join(agent_dir, "../.venv/bin/pytest")
    if not os.path.exists(venv_pytest):
        venv_pytest = "pytest"

    cmd = [
        venv_pytest,
        test_file,
        "-v",
        "-s",
        "--run-llm-eval"
    ]

    print(f"Executing LLM Tool Calling Benchmark: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, cwd=agent_dir)
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
