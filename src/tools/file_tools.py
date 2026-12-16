import os
from langchain_core.tools import tool
from .base import secure_path, logger
from . import base

@tool
def write_file(filename: str, content: str) -> str:
    """Write, create, save, output, or export text, JSON, Markdown, or data content to a file in workspace_files.
    
    Args:
        filename: The name of the file (e.g., 'report.txt', 'settings.json', 'summary.md').
        content: The text content to write.
        
    Returns:
        A success message with the file path or an error message.
    """
    logger.info(f"Writing content to file: '{filename}'")
    try:
        path = secure_path(filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to file '{filename}' at path: {path}"
    except Exception as e:
        logger.error(f"Write file error: {e}")
        return f"Error writing to file '{filename}': {e}"

@tool
def read_file(filename: str) -> str:
    """Read, open, inspect, view, or display the text content of a file in workspace_files (e.g., txt, json, md, yaml).
    
    Args:
        filename: The name of the file (e.g., 'report.txt', 'schema.json').
        
    Returns:
        The contents of the file as a string or an error message.
    """
    logger.info(f"Reading content from file: '{filename}'")
    try:
        path = secure_path(filename)
        if not os.path.exists(path):
            return f"Error: File '{filename}' does not exist in the workspace."
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Read file error: {e}")
        return f"Error reading file '{filename}': {e}"

@tool
def list_workspace_files() -> str:
    """List all files currently saved in the local workspace directory.
    
    Returns:
        A list of filenames or a message stating the workspace is empty.
    """
    logger.info("Listing workspace files")
    try:
        files = os.listdir(base.WORKSPACE_DIR)
        if not files:
            return "The workspace directory is currently empty."
        return "Files in workspace:\n" + "\n".join(f"- {f}" for f in files)
    except Exception as e:
        logger.error(f"List workspace files error: {e}")
        return f"Error listing workspace files: {e}"
