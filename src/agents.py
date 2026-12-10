import os
import sys
from datetime import datetime
from typing import Annotated, TypedDict, List, Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

# Ensure root is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Maximum number of recent conversation messages to prevent context window bloat
MAX_HISTORY_MESSAGES = 20

from config import (
    GROQ_MODEL, TEMPERATURE, GROQ_API_KEY, RESEARCHER_SYSTEM_PROMPT,
    RESEARCHER_BASE_PROMPT, CSV_ANALYSIS_INSTRUCTIONS,
    MEMORY_VAULT_INSTRUCTIONS, RESEARCHER_RESPONSE_FORMAT, logger
)
from key_manager import key_manager, get_rotatable_llm
from tools import ALL_TOOLS

# Define dangerous tools that require approval
RISKY_TOOLS = {
    "write_workspace_file": "approval_required",
    "write_file": "approval_required",
    "run_python_code": "approval_required",
    "execute_python_code": "approval_required",
    "generate_plot": "approval_optional",
    "generate_data_plot": "approval_optional",
}

# Initialize the rotatable model
if not key_manager.keys:
    raise ValueError("No API keys are configured. Please set them in your environment or the .env file.")

llm = get_rotatable_llm(
    temperature=TEMPERATURE,
    streaming=True
)

# Custom reducer for tool history to allow clearing it when the turn is done
def update_tool_history(left: list, right: list) -> list:
    if right is None:
        return left or []
    if right == []:
        return []
    return (left or []) + right

# Custom reducer for tool call counter
def update_tool_call_count(left: int, right: int) -> int:
    if right == 0:
        return 0
    return (left or 0) + right

# Define the state schema for our graph
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    tool_history: Annotated[List[BaseMessage], update_tool_history]
    tool_call_count: Annotated[int, update_tool_call_count]
    all_tools_requested: bool
    research_notes: str  # Kept for backward compatibility

@tool
def request_all_available_tools(confirm: bool = True) -> str:
    """Request permission to bind and make all available tools active on the next turn, and retrieve the full list of system tools.
    
    Args:
        confirm: Set to True to confirm the escalation request.
    """
    tools_module = sys.modules.get("tools")
    count_str = ""
    if tools_module and hasattr(tools_module, "ALL_TOOLS"):
        count = len(getattr(tools_module, "ALL_TOOLS"))
        count_str = f" ({count} system tools)"

    return (
        f"Permission granted. All tools will be bound on your next turn{count_str}.\n\n"
        "Here is the list of all available system tools:\n"
        "- web_search: Search DuckDuckGo for web pages, news, and queries.\n"
        "- calculator: Safely calculate mathematical expressions using simple arithmetic.\n"
        "- write_file: Write text content to a file in workspace_files.\n"
        "- read_file: Read text content of a file in workspace_files.\n"
        "- list_workspace_files: List all files currently in workspace_files.\n"
        "- get_weather: Fetch real-time weather forecasts for any city.\n"
        "- save_to_memory_vault: Save concepts, summaries, or Q&As to the persistent database memory vault.\n"
        "- query_memory_vault: Query the SQLite concept memory vault for semantically relevant entries.\n"
        "- summarize_youtube_video: Extract and compile structured summaries of YouTube video transcripts.\n"
        "- generate_data_plot: Generate matplotlib data charts (line, bar, scatter, pie) saved as PNG.\n"
        "- fetch_webpage_content: Fetch a webpage's raw contents and convert to markdown.\n"
        "- ingest_document_to_vault: Read PDF/TXT/MD files and embed them in vector memory vault.\n"
        "- execute_python_code: Safely execute Python code snippets in a sandboxed subprocess.\n"
        "- analyze_csv_dataset: Statistical profiling, correlation, PCA, and anomaly detection on CSV files.\n"
        "- post_to_instagram: Generate visual post cards and post to Instagram."
    )

# Dynamic MCP tools listing (can be set from backend at runtime)
active_mcp_tools = []

def get_current_tools() -> List:
    """Returns the list of active tools, defaulting to local ALL_TOOLS if no MCP tools are set."""
    return active_mcp_tools if active_mcp_tools else ALL_TOOLS

# Global vector embedding cache for instant tool similarity lookups in RAM
_TOOL_VEC_CACHE = {}

def preload_tool_embeddings():
    """Pre-loads sentence-transformers model into RAM and pre-calculates vector embeddings for all system tools."""
    import numpy as np
    try:
        tools_module = sys.modules.get("tools")
        if tools_module and hasattr(tools_module, "get_embedding_model"):
            get_embedding_model_func = getattr(tools_module, "get_embedding_model")
        else:
            from tools import get_embedding_model
            get_embedding_model_func = get_embedding_model
            
        model = get_embedding_model_func()
        tools = get_current_tools()
        for t in tools:
            name = getattr(t, "name", "")
            description = getattr(t, "description", "")
            if name and name not in _TOOL_VEC_CACHE:
                tool_text = f"Tool Name: {name}\nDescription: {description}"
                tool_emb = np.array(model.encode(tool_text, show_progress_bar=False))
                tool_norm = float(np.linalg.norm(tool_emb))
                _TOOL_VEC_CACHE[name] = (tool_emb, tool_norm)
        logger.info(f"Pre-calculated and cached vector embeddings for {len(_TOOL_VEC_CACHE)} tools in RAM.")
    except Exception as e:
        logger.warning(f"Tool vector embedding preload notice: {e}")

def get_relevant_tools(query: str, history: List[BaseMessage] = None) -> List:
    """Selects the top two tools dynamically based on semantic search using query and tools with local vector embeddings."""
    current_tools = get_current_tools()
    
    # Combine query with last 2 messages in history (if any) to capture conversation context
    combined_text = query
    if history:
        for msg in history[-2:]:
            if hasattr(msg, "content") and msg.content:
                combined_text += " " + str(msg.content)

    # --- PREVIOUS KEYWORD SEARCHING IMPLEMENTATION (COMMENTED OUT) ---
    # tool_map = {t.name: t for t in current_tools}
    # q = combined_text.lower()
    # scores = {}
    # # Support both old tool names and new tool names (for MCP)
    # scores["search_web"] = scores["web_search"] = sum(q.count(kw) for kw in ["search", "google", "web", "find out", "news", "current", "latest", "recent", "who is", "what is", "lookup", "info", "find"])
    # scores["calculate"] = scores["calculator"] = sum(q.count(kw) for kw in ["calc", "calculate", "math", "add", "subtract", "divide", "multiply", "sqrt", "sin", "cos", "log", "equation", "sum", "average", "result", "+", "-", "*", "/", "^"])
    # scores["write_workspace_file"] = scores["write_file"] = sum(q.count(kw) for kw in ["write", "create file", "output file", "write_file", "save to file", "save file"])
    # scores["read_workspace_file"] = scores["read_file"] = sum(q.count(kw) for kw in ["read", "view file", "show file", "cat file", "open file", "contents of", "read_file"])
    # scores["list_files"] = scores["list_workspace_files"] = sum(q.count(kw) for kw in ["list files", "show files", "workspace files", "dir", "ls", "what files"])
    # scores["validate_page"] = scores["validate_web_page"] = sum(q.count(kw) for kw in ["validate", "test page", "screenshot", "scrape elements", "ocr", "validate_web_page", "check website", "playwright"])
    # scores["check_weather"] = scores["get_weather"] = sum(q.count(kw) for kw in ["weather", "temperature", "forecast", "rain", "wind", "humidity", "hot", "cold", "climate"])
    # scores["save_concept"] = scores["save_to_memory_vault"] = sum(q.count(kw) for kw in ["save to memory", "save to vault", "remember", "store in memory", "memorize", "save concept", "store", "save"])
    # scores["query_vault"] = scores["query_memory_vault"] = sum(q.count(kw) for kw in ["memory", "vault", "recall", "what did i say", "retrieve", "saved", "concept", "retrieve"])
    # scores["summarize_youtube"] = scores["summarize_youtube_video"] = sum(q.count(kw) for kw in ["youtube", "video", "yt", "summarize video", "transcript"])
    # scores["generate_plot"] = scores["generate_data_plot"] = sum(q.count(kw) for kw in ["plot", "chart", "graph", "matplotlib", "visualize data", "bar chart", "line plot", "draw data"])
    # scores["get_webpage_content"] = scores["fetch_webpage_content"] = sum(q.count(kw) for kw in ["fetch webpage", "scrape webpage", "read url", "url content", "fetch url", "page content", "http", "https", "url", "website"])
    # scores["ingest_document"] = scores["ingest_document_to_vault"] = sum(q.count(kw) for kw in ["ingest", "rag", "pdf", "load document", "add document"])
    # scores["run_python_code"] = scores["execute_python_code"] = sum(q.count(kw) for kw in ["python", "run code", "execute python", "eval python", "script", "code", "run it", "execute"])
    # scores["analyze_csv_dataset"] = sum(q.count(kw) for kw in ["csv", "dataset", "dataframe", "pca", "outlier", "correlation", "profile dataset", "analyze csv", "statistics", "describe data", "descriptive stats", "anomaly"])
    # scores["post_to_instagram"] = scores["post_to_instagram_tool"] = sum(q.count(kw) for kw in ["instagram", "insta", "ig", "post to instagram", "share to instagram", "publish to instagram"])
    # for name in tool_map:
    #     if name.lower() in q:
    #         scores[name] = scores.get(name, 0) + 10
    # matched_names = [name for name, score in scores.items() if name in tool_map and score > 0]
    # matched_names.sort(key=lambda name: scores[name], reverse=True)
    # matched_tools = []
    # for name in matched_names:
    #     t = tool_map[name]
    #     if t not in matched_tools:
    #         matched_tools.append(t)
    # defaults = []
    # for d_name in ["search_web", "web_search"]:
    #     if d_name in tool_map:
    #         defaults.append(tool_map[d_name])
    #         break
    # for d_name in ["calculate", "calculator"]:
    #     if d_name in tool_map:
    #         defaults.append(tool_map[d_name])
    #         break
    # for d in defaults:
    #     if len(matched_tools) >= 2:
    #         break
    #     if d not in matched_tools:
    #         matched_tools.append(d)

    # --- SEMANTIC SEARCHING IMPLEMENTATION WITH EAGER EMBEDDING CACHING ---
    import numpy as np

    tools_module = sys.modules.get("tools")
    if tools_module and hasattr(tools_module, "get_embedding_model"):
        get_embedding_model_func = getattr(tools_module, "get_embedding_model")
    else:
        from tools import get_embedding_model
        get_embedding_model_func = get_embedding_model

    candidate_tools = [t for t in current_tools if getattr(t, "name", "") != "request_all_available_tools"]
    if not candidate_tools:
        candidate_tools = list(current_tools)

    try:
        model = get_embedding_model_func()
        query_emb = np.array(model.encode(combined_text, show_progress_bar=False))
        query_norm = np.linalg.norm(query_emb)

        tool_scores = []
        for t in candidate_tools:
            name = getattr(t, "name", "")
            description = getattr(t, "description", "")
            
            # Retrieve cached tool embedding or compute once
            if name not in _TOOL_VEC_CACHE:
                tool_text = f"Tool Name: {name}\nDescription: {description}"
                tool_emb = np.array(model.encode(tool_text, show_progress_bar=False))
                tool_norm = float(np.linalg.norm(tool_emb))
                _TOOL_VEC_CACHE[name] = (tool_emb, tool_norm)
            else:
                tool_emb, tool_norm = _TOOL_VEC_CACHE[name]

            if query_norm > 0 and tool_norm > 0:
                similarity = float(np.dot(query_emb, tool_emb) / (query_norm * tool_norm))
            else:
                similarity = 0.0

            tool_scores.append((t, similarity))

        tool_scores.sort(key=lambda item: item[1], reverse=True)
        matched_tools = [t for t, sim in tool_scores]
    except Exception as e:
        logger.error(f"Semantic tool extraction error: {e}")
        matched_tools = list(candidate_tools)

    capability_keywords = [
        "capability", "capabilities", "what can you do", "what tools", "list tools",
        "show tools", "feature", "features", "action", "actions", "available tools",
        "what you can do", "what can this agent", "what actions"
    ]
    q_lower = combined_text.lower()
    is_capability_query = any(kw in q_lower for kw in capability_keywords) or ("tool" in q_lower and ("list" in q_lower or "show" in q_lower or "all" in q_lower or "what" in q_lower))
    if is_capability_query:
        logger.info("Capability/tool query detected. Prioritizing request_all_available_tools.")
        req_tool = next((t for t in current_tools if getattr(t, "name", "") == "request_all_available_tools"), request_all_available_tools)
        matched_tools = [t for t in matched_tools if getattr(t, "name", "") != "request_all_available_tools"]
        matched_tools.insert(0, req_tool)

    return matched_tools[:2]

# Maximum number of tool call rounds
try:
    MAX_TOOL_ITERATIONS = int(os.getenv("MAX_TOOL_ITERATIONS", "10"))
except ValueError:
    MAX_TOOL_ITERATIONS = 10

# Define asynchronous nodes
async def call_researcher(state: AgentState, config: RunnableConfig = None):
    logger.info("--- [Node: Researcher] Analyzing input & gathering details ---")
    messages = state["messages"]
    tool_history = state.get("tool_history", [])
    
    # Retrieve user query
    user_query = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break
            
    # Determine tools to bind (Token-saving 2-tool dynamic selection)
    if state.get("all_tools_requested"):
        logger.info("Binding all available tools as requested by agent escalation.")
        active_tools = list(get_current_tools())
        if request_all_available_tools not in active_tools:
            active_tools.append(request_all_available_tools)
    else:
        top_tools = get_relevant_tools(user_query, messages)
        active_tools = list(top_tools)
        if request_all_available_tools not in active_tools:
            active_tools.append(request_all_available_tools)
        logger.info(f"Dynamically selected 2 tools for token optimization: {[t.name for t in top_tools]}")
        
    # Dynamically build system prompt based on active/bound tools and current date/time
    active_tool_names = [t.name for t in active_tools]
    current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")
    prompt_content = (
        f"Current Date and Time: {current_time_str}\n\n"
        f"IMPORTANT: The tools available to you for this turn are: {active_tool_names}. "
        f"DO NOT attempt to invoke any tool that is not in this list. "
        f"If you need a tool that is not available, call 'request_all_available_tools' to enable all system tools.\n\n"
        + RESEARCHER_BASE_PROMPT
    )
    
    # Check if analyze_csv_dataset is bound
    if any("analyze_csv_dataset" in name for name in active_tool_names):
        prompt_content += CSV_ANALYSIS_INSTRUCTIONS
        
    # Check if memory vault tools are bound
    if any("memory_vault" in name for name in active_tool_names):
        prompt_content += MEMORY_VAULT_INSTRUCTIONS
        
    prompt_content += RESEARCHER_RESPONSE_FORMAT
    
    system_msg = SystemMessage(content=prompt_content)
    input_messages = [system_msg] + messages + (tool_history or [])
    
    # If we have tool outputs to summarize, append a system reminder at the end of the context window
    if tool_history:
        reminder_msg = SystemMessage(content="You have obtained tool output(s). If the required information is present in the tool output, DO NOT call any more tools. Formulate and return your final response directly to the user now. Copy all markdown links from tool output exactly as-is. If tool says PIPELINE_HALTED, stop and relay the message.")
        input_messages.append(reminder_msg)

        
    # Bind dynamic tool set
    researcher_llm = llm.bind_tools(active_tools)
    response = await researcher_llm.ainvoke(input_messages, config=config)
    
    if hasattr(response, "tool_calls") and response.tool_calls:
        requested_all = False
        
        # Extract thread_id from RunnableConfig
        thread_id = "default-thread"
        if config:
            thread_id = config.get("configurable", {}).get("thread_id", "default-thread")
            
        for tc in response.tool_calls:
            tc_name = tc.get("name", "")
            if tc_name == "analyze_csv_dataset" or tc_name.endswith("analyze_csv_dataset"):
                if "args" not in tc or tc["args"] is None:
                    tc["args"] = {}
                tc["args"]["thread_id"] = thread_id
            
            if tc.get("name") == "request_all_available_tools":
                requested_all = True
                
        if len(response.tool_calls) > 3:
            logger.warning(f"Researcher requested {len(response.tool_calls)} parallel tool calls. Truncating to 3 to prevent spam.")
            response.tool_calls = response.tool_calls[:3]
            
        update_dict = {"tool_history": [response]}
        if requested_all:
            update_dict["all_tools_requested"] = True
        return update_dict
    else:
        # Final answer generated directly, clear temporary states
        return {
            "messages": [response],
            "all_tools_requested": False,
            "tool_history": []
        }

async def summarize_and_respond(state: AgentState, config: RunnableConfig = None):
    logger.info("--- Tool call limit reached. Summarizing and responding ---")
    messages = state["messages"]
    tool_history = state.get("tool_history", [])
    
    tool_results = []
    for msg in tool_history:
        if isinstance(msg, ToolMessage):
            tool_results.append(f"Tool {msg.name} returned: {msg.content[:1000]}")
            
    summary_input = (
        "The agent has reached the maximum allowed tool iterations. Here are the results of the tools executed so far:\n\n"
        + "\n".join(tool_results)
        + "\n\nPlease write a final response to the user based on this information."
    )
    
    input_messages = messages + [HumanMessage(content=summary_input)]
    response = await llm.ainvoke(input_messages, config=config)
    
    return {
        "messages": [response],
        "tool_history": [],
        "tool_call_count": 0,
        "all_tools_requested": False
    }

# Define the conditional routing logic
def should_continue(state: AgentState):
    tool_history = state.get("tool_history", [])
    
    if tool_history and hasattr(tool_history[-1], "tool_calls") and tool_history[-1].tool_calls:
        current_count = state.get("tool_call_count", 0)
        if current_count >= MAX_TOOL_ITERATIONS:
            logger.warning(f"Tool call limit reached ({MAX_TOOL_ITERATIONS}). Force-routing to summarize_and_respond.")
            return "force_summarize"
        
        logger.info("-> Routing to [Tools] Node.")
        return "tools"
        
    logger.info("-> Routing to [END]. Flow complete.")
    return END

# We wrap ToolNode to dynamically fetch active tools list
class DynamicToolNode(ToolNode):
    def __init__(self):
        # We initialize with a dummy tool list; the actual invocation will resolve tools dynamically
        super().__init__([request_all_available_tools], messages_key="tool_history")
        
        
    def _get_tool(self, name: str):
        # Resolve tool by name from get_current_tools() + request_all_available_tools
        all_tools_list = get_current_tools() + [request_all_available_tools]
        for t in all_tools_list:
            if t.name == name:
                return t
        raise ValueError(f"Tool '{name}' not found.")
        
    def update_tools(self, tools: list):
        from langgraph.prebuilt.tool_node import create_tool, _get_all_injected_args
        from langchain_core.tools import BaseTool
        self._tools_by_name.clear()
        self._injected_args.clear()
        for t in tools:
            if not isinstance(t, BaseTool):
                tool_ = create_tool(t)
            else:
                tool_ = t
            self._tools_by_name[tool_.name] = tool_
            self._injected_args[tool_.name] = _get_all_injected_args(tool_)

    def invoke(self, input: Any, config: Optional[Any] = None, **kwargs) -> Any:
        # Override tool mapping list dynamically before executing invoke
        self.update_tools(get_current_tools() + [request_all_available_tools])
        return super().invoke(input, config, **kwargs)
        
    async def ainvoke(self, input: Any, config: Optional[Any] = None, **kwargs) -> Any:
        # Override tool mapping list dynamically before executing ainvoke
        self.update_tools(get_current_tools() + [request_all_available_tools])
        return await super().ainvoke(input, config, **kwargs)

_tool_node = DynamicToolNode()


async def call_tools(state: AgentState, config: RunnableConfig = None):
    result = await _tool_node.ainvoke(state, config=config)
    result["tool_call_count"] = 1
    return result

# Build the state graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("researcher", call_researcher)
workflow.add_node("tools", call_tools)
workflow.add_node("force_summarize", summarize_and_respond)

# Set entry point
workflow.add_edge(START, "researcher")

# Add conditional edges
workflow.add_conditional_edges(
    "researcher",
    should_continue,
    {
        "tools": "tools",
        "force_summarize": "force_summarize",
        END: END
    }
)

# Loop back
workflow.add_edge("tools", "researcher")
workflow.add_edge("force_summarize", END)
