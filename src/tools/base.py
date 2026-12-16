import os
import sys
from config import logger

# Setup safe base directory (points to src/ which is parent of tools/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace_files")
os.makedirs(WORKSPACE_DIR, exist_ok=True)

# Memory Vault Database Path
DB_PATH = os.path.join(BASE_DIR, "chat_history.db")

# Add validator subdirectory to sys.path to allow importing validator modules
sys.path.append(os.path.join(BASE_DIR, "validator"))

def secure_path(filename: str) -> str:
    """Ensure the file path is within the workspace directory to prevent directory traversal attacks."""
    # Remove directory separators if any to prevent traversal
    normalized = filename.replace("\\", "/")
    safe_name = os.path.basename(normalized)
    return os.path.join(WORKSPACE_DIR, safe_name)

from langchain_core.tools import tool

@tool
def request_all_available_tools(confirm: bool = True) -> str:
    """Request the full list of all available system tools with their names and descriptions.
    
    Call this tool when the currently suggested tools are not sufficient for your task.
    
    Args:
        confirm: Set to True to confirm the request.
    """
    logger.info("request_all_available_tools tool invoked.")
    tools_module = sys.modules.get("tools")
    count_str = ""
    if tools_module and hasattr(tools_module, "ALL_TOOLS"):
        count = len(getattr(tools_module, "ALL_TOOLS"))
        count_str = f" ({count} system tools)"

    return (
        f"Here is the list of all available tools you can request{count_str}. If you call this tool, "
        "the system will bind all these tools to your model in the next turn so you can use them:\n\n"
        "- web_search: Search DuckDuckGo for web pages, news, and queries.\n"
        "- calculator: Safely calculate mathematical expressions using simple arithmetic and functions.\n"
        "- write_file: Write text content to a file in workspace_files.\n"
        "- read_file: Read the text content of a file in workspace_files.\n"
        "- list_workspace_files: List all files currently in workspace_files.\n"
        "- validate_web_page: Automated Visual/Functional validation tool. Navigates to a URL, captures elements, generates and runs QA test plan.\n"
        "- get_weather: Get real-time weather information (temperature, wind, etc.) for a city.\n"
        "- save_to_memory_vault: Save a concept, chat summary, or Q&A pair to the persistent database vault.\n"
        "- query_memory_vault: Query the SQLite memory/concept vault for semantically relevant entries.\n"
        "- summarize_youtube_video: Extract and compile bulleted summary of subtitles of a YouTube video.\n"
        "- generate_data_plot: Generate matplotlib data charts (line, bar, scatter, pie) in the workspace.\n"
        "- fetch_webpage_content: Fetch a webpage's raw contents and clean them into Markdown format.\n"
        "- ingest_document_to_vault: Chunk-read local Markdown, PDF or Text files and embed them in the memory vault.\n"
        "- execute_python_code: Safely execute Python code snippets in a sandboxed subprocess.\n"
        "- analyze_csv_dataset: Perform statistical profiling, descriptive statistics, correlations, PCA, and anomaly detection on CSV files.\n"
        "- post_to_instagram: Generate visual graphic cards and post content to Instagram.\n"
    )
