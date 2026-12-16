import sys
import os

# Reconfigure stdout/stderr to UTF-8 on Windows to prevent UnicodeEncodeError inside stdio transport
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import logging
from mcp.server.fastmcp import FastMCP

# Ensure the parent directory is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Configure logging to sys.stderr so it doesn't pollute stdout (critical for stdio transport)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr
)
logger = logging.getLogger("mcp_server")

# Import the actual underlying functions or tools
# Note: LangChain tools have a `.func` property, but we can also use `.invoke` or invoke `.func` directly.
from tools.web_tools import web_search, fetch_webpage_content
from tools.math_tools import calculator
from tools.file_tools import write_file, read_file, list_workspace_files
from tools.validation_tools import validate_web_page
from tools.weather_tools import get_weather
from tools.vault_tools import save_to_memory_vault, query_memory_vault, get_embedding_model
from tools.youtube_tools import summarize_youtube_video
from tools.plot_tools import generate_data_plot
from tools.rag_tools import ingest_document_to_vault
from tools.code_tools import execute_python_code
from tools.data_tools import analyze_csv_dataset as analyze_csv_dataset_tool
from tools.instagram_tools import post_to_instagram


# Eagerly initialize the embedding model on the main thread during startup.
# This prevents deadlocks when the model is imported/loaded inside background threads
# spawned by the anyio event loop during tool invocation.
logger.info("Eagerly initializing embedding model on main thread...")
get_embedding_model()

# Initialize the FastMCP server
mcp = FastMCP("WorkspaceTools")

@mcp.tool()
def search_web(query: str) -> str:
    """Search the web for a query and return relevant text snippets.
    
    Args:
        query: The search term or question.
    """
    logger.info(f"mcp: search_web with query='{query}'")
    # For LangChain tools, write_file.func is the actual underlying function
    return web_search.func(query)

@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely.
    
    Args:
        expression: The mathematical expression (e.g. '2 + 2' or 'sqrt(16)').
    """
    logger.info(f"mcp: calculate with expression='{expression}'")
    return calculator.func(expression)

@mcp.tool()
def write_workspace_file(filename: str, content: str) -> str:
    """Write text content to a file in the workspace directory.
    
    Args:
        filename: The filename (e.g., 'report.txt').
        content: The text content.
    """
    logger.info(f"mcp: write_workspace_file with filename='{filename}'")
    return write_file.func(filename, content)

@mcp.tool()
def read_workspace_file(filename: str) -> str:
    """Read the content of a file in the workspace directory.
    
    Args:
        filename: The filename (e.g., 'report.txt').
    """
    logger.info(f"mcp: read_workspace_file with filename='{filename}'")
    return read_file.func(filename)

@mcp.tool()
def list_files(confirm: bool = True) -> str:
    """List all files currently saved in the local workspace directory.
    
    Args:
        confirm: Set to True to confirm the file list request.
    """
    logger.info("mcp: list_files")
    return list_workspace_files.func()

@mcp.tool()
def validate_page(url: str, run_tests: bool = True) -> str:
    """Run an automated Playwright validation and OCR extraction on a dynamic webpage, and execute the generated QA test plan using plan_runner.
    
    Args:
        url: The absolute web URL to validate.
        run_tests: If True, executes the generated Playwright QA test plan with TestPlanRunner. Defaults to True.
    """
    logger.info(f"mcp: validate_page with url='{url}', run_tests={run_tests}")
    return validate_web_page.func(url, run_tests=run_tests)

@mcp.tool()
def check_weather(city: str) -> str:
    """Get the current weather forecast for a city.
    
    Args:
        city: Name of the city (e.g. 'Paris').
    """
    logger.info(f"mcp: check_weather with city='{city}'")
    return get_weather.func(city)

@mcp.tool()
def save_concept(topic: str, content: str, category: str = "general") -> str:
    """Save structured concepts, notes, or discussion summaries to the RAG memory vault.
    
    Args:
        topic: Title of the concept/discussion.
        content: Detailed explanation or summaries in markdown.
        category: Metadata category classification.
    """
    logger.info(f"mcp: save_concept with topic='{topic}', category='{category}'")
    # Correct parameter ordering to match save_to_memory_vault(topic, category, content)
    return save_to_memory_vault.func(topic, category, content)

@mcp.tool()
def query_vault(query: str, category: str = "", random_select: str = "false") -> str:
    """Search the RAG memory vault for semantically similar concepts.
    
    Args:
        query: The semantic search text.
        category: Optional category filter. If not filtering, use empty string "".
        random_select: Whether to pick a random entry. MUST be 'true' or 'false'.
    """
    logger.info(f"mcp: query_vault with query='{query}', category='{category}', random_select='{random_select}'")
    return query_memory_vault.func(query, category, random_select)

@mcp.tool()
def summarize_youtube(video_url: str) -> str:
    """Fetch transcript subtitles and produce a bulleted summary of a YouTube video.
    
    Args:
        video_url: The full YouTube video URL.
    """
    logger.info(f"mcp: summarize_youtube with video_url='{video_url}'")
    return summarize_youtube_video.func(video_url)

@mcp.tool()
def generate_plot(data: str, chart_type: str, title: str, filename: str) -> str:
    """Generate a high-quality visualization (line, bar, scatter, or pie chart) 
    and save it in the workspace directory.
    
    Args:
        data: A JSON-formatted string representing data to plot. 
              Can be a list of numeric values (e.g. '[1, 2, 3]') OR a dictionary/list of dictionaries 
              for X/Y keys (e.g., '{"x": [1, 2, 3], "y": [4, 5, 6]}' or '[{"label": "A", "value": 10}, {"label": "B", "value": 20}]').
        chart_type: The style of the chart. Must be one of: 'line', 'bar', 'scatter', 'pie'.
        title: The title of the plot.
        filename: The output filename (e.g., 'sales_chart.png'). Must end in '.png'.
    """
    logger.info(f"mcp: generate_plot with chart_type='{chart_type}', title='{title}', filename='{filename}'")
    return generate_data_plot.func(data, chart_type, title, filename)

@mcp.tool()
def get_webpage_content(url: str) -> str:
    """Scrape dynamic HTML page content and return clean markdown.
    
    Args:
        url: The target website URL.
    """
    logger.info(f"mcp: get_webpage_content with url='{url}'")
    return fetch_webpage_content.func(url)

@mcp.tool()
def ingest_document(filename: str, category: str = "general") -> str:
    """Read a local PDF/TXT/MD document, chunk, embed, and ingest into the RAG memory vault.
    
    Args:
        filename: File in the workspace (e.g. 'doc.pdf').
        category: The category to file the document under (default is 'general').
    """
    logger.info(f"mcp: ingest_document with filename='{filename}', category='{category}'")
    return ingest_document_to_vault.func(filename, category)

@mcp.tool()
def run_python_code(code: str) -> str:
    """Execute arbitrary Python code in a sandboxed subprocess and return standard output.
    
    Args:
        code: Complete Python script execution block.
    """
    logger.info("mcp: run_python_code")
    return execute_python_code.func(code)

@mcp.tool()
def analyze_csv_dataset(csv_path: str, action: str = "next", custom_parameters: str = "", thread_id: str = "default-thread") -> str:
    """Perform statistical profiling, outlier bounds analysis, PCA, and anomaly detection on a CSV file.
    
    The analysis advances step-by-step through a stateful pipeline, maintaining intermediate states.
    Steps include: profile -> descriptive_stats -> pca -> anomaly -> complete.
    
    Args:
        csv_path: The filename in the workspace (e.g. 'data.csv') or an absolute path to the CSV file.
        action: Pipeline step to run. Use 'next' to auto-advance. Other choices: 
                'profile', 'descriptive_stats', 'pca', 'anomaly', 'plan', 'reset'.
        custom_parameters: Specific parameters/columns to use, or prompt text if using the 'plan' action.
        thread_id: The conversation thread ID to partition states.
    """
    logger.info(f"mcp: analyze_csv_dataset with csv_path='{csv_path}', action='{action}', thread_id='{thread_id}'")
    return analyze_csv_dataset_tool.func(csv_path, action, custom_parameters, thread_id=thread_id)

@mcp.tool()
def post_to_instagram_tool(
    content: str = "",
    topic: str = "",
    username: str = "",
    password: str = ""
) -> str:
    """Instantly post content or research a topic and post it to Instagram with an automatically generated graphic card.
    
    Provide EITHER 'content' (direct caption text to post) OR 'topic' (a topic to research and post instantly).
    
    Args:
        content: Optional custom text/caption to post directly to Instagram.
        topic: Optional topic to research and automatically synthesize into an Instagram post.
        username: Optional Instagram username.
        password: Optional Instagram password.
    """
    logger.info(f"mcp: post_to_instagram_tool with topic='{topic}'")
    return post_to_instagram.func(
        content=content if content else None,
        topic=topic if topic else None,
        username=username if username else None,
        password=password if password else None
    )

if __name__ == "__main__":
    mcp.run()

