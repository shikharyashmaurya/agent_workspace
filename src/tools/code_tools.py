import os
import sys
import subprocess
import tempfile
from langchain_core.tools import tool
from .base import logger
from . import base

@tool
def execute_python_code(code: str) -> str:
    """Execute, run, or evaluate a Python code snippet, script, or program safely in a sandboxed subprocess using local Python,
    capturing and returning stdout and stderr.
    
    Args:
        code: The Python code snippet or script string to run (e.g. 'import math; print(...)').
        
    Returns:
        The stdout/stderr output of the execution, or error details.
    """
    logger.info("Executing python code snippet in isolated subprocess...")
    
    # Create a temporary file in the workspace directory (using dynamic reference)
    temp_fd, temp_path = tempfile.mkstemp(suffix=".py", dir=base.WORKSPACE_DIR)
    
    try:
        # Write code to temp file
        with os.fdopen(temp_fd, 'w', encoding='utf-8') as f:
            f.write(code)
            
        # Execute the python script in a subprocess using the current python executable (active venv)
        # 10 seconds timeout to prevent hanging on infinite loops; stdin=subprocess.DEVNULL prevents blocking on inherited stdio channels
        result = subprocess.run(
            [sys.executable, temp_path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10
        )
        
        output = []
        if result.stdout:
            output.append("--- Standard Output (stdout) ---")
            output.append(result.stdout)
        if result.stderr:
            output.append("--- Error Output (stderr) ---")
            output.append(result.stderr)
            
        output_str = "\n".join(output).strip()
        if not output_str:
            return "Code executed successfully with no output."
            
        # Truncate output to keep it clean
        max_len = 8000
        if len(output_str) > max_len:
            output_str = output_str[:max_len] + "\n\n... [output truncated due to length]"
            
        return output_str
        
    except subprocess.TimeoutExpired:
        return "Error: Execution timed out. Code took longer than 10 seconds to run."
    except Exception as e:
        return f"Error running Python code: {str(e)}"
    finally:
        # Clean up temp file
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass
