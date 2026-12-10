import os
import logging
from datetime import datetime
from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# Model Configurations
from key_manager import key_manager
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY and key_manager.keys:
    GROQ_API_KEY = key_manager.keys[0].api_key

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
try:
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
except ValueError:
    TEMPERATURE = 0.0

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Graph visualization output path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPH_OUTPUT_PATH = os.path.join(BASE_DIR, "workspace_files", "graph.png")

# LangSmith Tracing (opt-in)
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "exp1-agents")

if LANGSMITH_TRACING and LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT

# Custom color logging helper
class ColorFormatter(logging.Formatter):
    # ANSI escape sequences for colors
    GREY = "\x1b[38;20m"
    YELLOW = "\x1b[33;20m"
    RED = "\x1b[31;20m"
    BOLD_RED = "\x1b[31;1m"
    GREEN = "\x1b[32;20m"
    CYAN = "\x1b[36;20m"
    RESET = "\x1b[0m"
    
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    FORMATS = {
        logging.DEBUG: GREY + FORMAT + RESET,
        logging.INFO: CYAN + FORMAT + RESET,
        logging.WARNING: YELLOW + FORMAT + RESET,
        logging.ERROR: RED + FORMAT + RESET,
        logging.CRITICAL: BOLD_RED + FORMAT + RESET
    }

    def __init__(self):
        super().__init__()
        # Pre-build and cache formatters per log level to avoid creating new instances on every format() call
        self._formatters = {}
        for level, fmt in self.FORMATS.items():
            self._formatters[level] = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")
        self._default_formatter = logging.Formatter(
            self.GREY + self.FORMAT + self.RESET, datefmt="%Y-%m-%d %H:%M:%S"
        )

    def format(self, record):
        formatter = self._formatters.get(record.levelno, self._default_formatter)
        return formatter.format(record)

def setup_logging():
    level = getattr(logging, LOG_LEVEL, logging.INFO)
    logger = logging.getLogger("agent_system")
    logger.setLevel(level)
    
    # Avoid duplicate handlers if setup is run multiple times
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(ColorFormatter())
        logger.addHandler(ch)
    
    # Disable propagation to root logger to avoid double printing
    logger.propagate = False
    return logger

logger = setup_logging()

RESEARCHER_BASE_PROMPT = """You are a helpful AI Assistant with access to tools.
Your goal is to answer the user's query directly and concisely once you have gathered the required information.

Rules for Tool Usage:
1. ONLY call tools when external/real-time data, files, math, or sandbox execution is strictly required. Otherwise, answer directly.
2. Once a tool returns the required data (such as a YouTube video transcript/summary or search results), DO NOT call any more tools. Write your final answer to the user immediately.
3. Do NOT call 'request_all_available_tools' unless the initial tools are genuinely missing a required capability OR the user explicitly asks what your capabilities, tools, or features are.
4. If the user asks about your capabilities, what tools you have, or what you can do, you MUST call 'request_all_available_tools' first to inspect all system tools before listing them to the user.
5. Do NOT call tools in an endless loop.
"""

CSV_ANALYSIS_INSTRUCTIONS = """
CRITICAL INSTRUCTIONS FOR CSV DATA ANALYSIS:
1. On your first turn analyzing a dataset, call `analyze_csv_dataset` with `action="all"`.
2. When the profiling completes, present the dataset summary and the Interactive EDA Report link.
3. Copy all markdown links from the tool output EXACTLY as they appear (brackets, URL, everything verbatim).
4. CRITICAL: If the tool output says "PIPELINE_HALTED" or "Do NOT call this tool again", you MUST stop, relay the message to the user, and STOP calling the tool. The user will handle choices via the Streamlit UI.
   EXCEPTION: If the user explicitly asks to "continue", "resume", or run with action="continue", you MUST call analyze_csv_dataset with action="continue". Do NOT refuse or tell the user to use the UI (the user has already configured the parameters).
5. Do NOT guess or pass `custom_parameters` unless the user explicitly provides specific values.
6. Do NOT call the same tool repeatedly in a loop.
"""

MEMORY_VAULT_INSTRUCTIONS = """
Memory Vault Rules:
1. Save requests: Use 'save_to_memory_vault' with structured text. Once called, do not verify; directly confirm the save to the user.
2. Recall requests: Query 'query_memory_vault' with a specific query. If not found, use web search and state: "This concept was not found in your memory vault. However, here is what I found on the web:"
3. Count/List requests: Query 'query_memory_vault' with empty parameters. Do not assume or calculate counts.
4. Revision requests: Retrieve the concept first. If updated, call 'save_to_memory_vault'. Otherwise, output the revision and ask: "Would you like me to save this revised version to the memory vault?"
"""

RESEARCHER_RESPONSE_FORMAT = """
Response Formatting:
- Write the final, polished response directly to the user in clean Markdown.
- Do not mention inner agent mechanics or tool details in your final text.
"""

def get_current_datetime_str() -> str:
    """Return formatted current system date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")

RESEARCHER_SYSTEM_PROMPT = f"Current Date and Time: {get_current_datetime_str()}\n\n" + RESEARCHER_BASE_PROMPT + CSV_ANALYSIS_INSTRUCTIONS + MEMORY_VAULT_INSTRUCTIONS + RESEARCHER_RESPONSE_FORMAT

# Kept for backward compatibility but unused in single-agent flow
WRITER_SYSTEM_PROMPT = ""

# AI News Instagram Webhook & Scheduler Defaults
AI_NEWS_SCHEDULE_ENABLED = os.getenv("AI_NEWS_SCHEDULE_ENABLED", "true").lower() == "true"
try:
    AI_NEWS_SCHEDULE_INTERVAL = int(os.getenv("AI_NEWS_SCHEDULE_INTERVAL", "3600"))
except ValueError:
    AI_NEWS_SCHEDULE_INTERVAL = 3600

AI_NEWS_SEARCH_TOPIC = os.getenv("AI_NEWS_SEARCH_TOPIC", "latest AI artificial intelligence news breakthroughs")
try:
    AI_NEWS_DEDUP_DEPTH = int(os.getenv("AI_NEWS_DEDUP_DEPTH", "5"))
except ValueError:
    AI_NEWS_DEDUP_DEPTH = 5

try:
    AI_NEWS_SIMILARITY_THRESHOLD = float(os.getenv("AI_NEWS_SIMILARITY_THRESHOLD", "0.75"))
except ValueError:
    AI_NEWS_SIMILARITY_THRESHOLD = 0.75

AI_NEWS_CONFIG_PATH = os.path.join(BASE_DIR, "workspace_files", "webhook_config.json")


