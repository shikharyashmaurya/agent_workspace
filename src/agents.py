import os
import sys
import hashlib
from datetime import datetime
from typing import Annotated, TypedDict, List, Any, Optional, Dict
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
    "validate_page": "approval_optional",
    "validate_web_page": "approval_optional",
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
        "- validate_web_page: Automated visual & functional web page QA validator using Playwright & OCR.\n"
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

# Global cache for pre-computed unit-normalized tool embeddings: tool_hash -> np.ndarray (shape: (384,))
_TOOL_EMBEDDING_CACHE: Dict[str, Any] = {}

def _build_tool_representation(tool: Any) -> str:
    """Constructs a rich text payload for vector embedding representing a tool."""
    name = getattr(tool, "name", "")
    description = getattr(tool, "description", "").strip()
    args_str = ""
    if hasattr(tool, "args") and isinstance(tool.args, dict):
        arg_names = list(tool.args.keys())
        if arg_names:
            args_str = f"\nParameters: {', '.join(arg_names)}"
    return f"Tool Name: {name}\nDescription: {description}{args_str}".strip()

def _get_tool_hash(tool: Any) -> str:
    """Computes an MD5 signature hash for a tool based on its rich representation signature."""
    sig = _build_tool_representation(tool)
    return hashlib.md5(sig.encode("utf-8")).hexdigest()

def warmup_tool_embedding_cache(tools: Optional[List] = None) -> int:
    """Pre-computes and caches unit-normalized vector embeddings for all active or provided tools."""
    global _TOOL_EMBEDDING_CACHE
    import numpy as np

    tools_to_warm = tools if tools is not None else get_current_tools()

    tools_module = sys.modules.get("tools")
    if tools_module and hasattr(tools_module, "get_embedding_model"):
        get_embedding_model_func = getattr(tools_module, "get_embedding_model")
    else:
        from tools import get_embedding_model
        get_embedding_model_func = get_embedding_model

    try:
        model = get_embedding_model_func()
    except Exception as e:
        logger.error(f"Failed to load embedding model during warmup: {e}")
        return 0

    cached_count = 0
    for t in tools_to_warm:
        h = _get_tool_hash(t)
        if h not in _TOOL_EMBEDDING_CACHE:
            tool_text = _build_tool_representation(t)
            raw_emb = np.array(model.encode(tool_text, show_progress_bar=False), dtype=np.float32)
            norm = np.linalg.norm(raw_emb)
            _TOOL_EMBEDDING_CACHE[h] = raw_emb / norm if norm > 0 else raw_emb
            cached_count += 1

    logger.info(f"Tool embedding cache warmup completed. Warmed {cached_count} tools (Total cached: {len(_TOOL_EMBEDDING_CACHE)}).")
    return cached_count

def get_current_tools() -> List:
    """Returns the list of active tools, defaulting to local ALL_TOOLS if no MCP tools are set."""
    return active_mcp_tools if active_mcp_tools else ALL_TOOLS

def get_relevant_tools(query: str, history: List[BaseMessage] = None) -> List:
    """Selects the top two tools dynamically based on semantic search using query and tools with local vector embeddings."""
    current_tools = get_current_tools()
    
    # Combine query with last 2 messages in history (if any) to capture conversation context
    combined_text = query
    if history:
        for msg in history[-2:]:
            if hasattr(msg, "content") and msg.content:
                combined_text += " " + str(msg.content)

    import numpy as np

    candidate_tools = [t for t in current_tools if getattr(t, "name", "") != "request_all_available_tools"]
    if not candidate_tools:
        candidate_tools = list(current_tools)

    try:
        tools_module = sys.modules.get("tools")
        if tools_module and hasattr(tools_module, "get_embedding_model"):
            get_embedding_model_func = getattr(tools_module, "get_embedding_model")
        else:
            from tools import get_embedding_model
            get_embedding_model_func = get_embedding_model

        model = get_embedding_model_func()

        # Build candidate matrix & retrieve cached normalized vectors
        tool_matrix_list = []
        valid_candidates = []
        for t in candidate_tools:
            h = _get_tool_hash(t)
            if h not in _TOOL_EMBEDDING_CACHE:
                tool_text = _build_tool_representation(t)
                raw_emb = np.array(model.encode(tool_text, show_progress_bar=False), dtype=np.float32)
                norm = np.linalg.norm(raw_emb)
                _TOOL_EMBEDDING_CACHE[h] = raw_emb / norm if norm > 0 else raw_emb
            tool_matrix_list.append(_TOOL_EMBEDDING_CACHE[h])
            valid_candidates.append(t)

        if tool_matrix_list:
            tool_matrix = np.vstack(tool_matrix_list)  # Shape: (N, 384)
            query_raw = np.array(model.encode(combined_text, show_progress_bar=False), dtype=np.float32)
            query_norm_val = np.linalg.norm(query_raw)
            query_norm = query_raw / query_norm_val if query_norm_val > 0 else query_raw

            # Vectorized dot product cosine similarity: Shape (N,)
            scores = np.dot(tool_matrix, query_norm)
            tool_scores = list(zip(valid_candidates, scores))
            tool_scores.sort(key=lambda item: item[1], reverse=True)
            matched_tools = [t for t, sim in tool_scores]
        else:
            matched_tools = list(candidate_tools)

    except Exception as e:
        logger.error(f"Semantic tool extraction error: {e}")
        matched_tools = list(candidate_tools)

    capability_keywords = [
        "capability", "capabilities", "what can you do", "what tools", "list tools",
        "show tools", "feature", "features", "action", "actions", "available tools",
        "what you can do", "what can this agent", "what actions"
    ]
    q_lower = query.lower()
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
            
    # Determine tools to bind
    if state.get("all_tools_requested"):
        logger.info("Binding all available tools as requested by agent.")
        active_tools = get_current_tools() + [request_all_available_tools]
    else:
        top_tools = get_relevant_tools(user_query, messages)
        logger.info(f"Dynamically selected tools: {[t.name for t in top_tools]}")
        active_tools = top_tools + [request_all_available_tools]
        
    # Dynamically build system prompt based on active/bound tools
    active_tool_names = [t.name for t in active_tools]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build System Tool Index (all tools + short ~15-word description)
    all_system_tools = get_current_tools()
    tool_index_lines = []
    for t in all_system_tools:
        name = getattr(t, "name", "")
        if name == "request_all_available_tools":
            continue
        desc = getattr(t, "description", "").strip().replace("\n", " ")
        words = desc.split()
        short_desc = " ".join(words[:15]) + ("..." if len(words) > 15 else "")
        tool_index_lines.append(f"- {name}: {short_desc}")
    tool_index_str = "\n".join(tool_index_lines)

    bound_tools_str = ", ".join(active_tool_names)

    prompt_content = f"Current Date and Time: {now_str}. Keep this timestamp in mind for time-sensitive queries, latest news, and tool calls.\n\n"
    prompt_content += RESEARCHER_BASE_PROMPT
    prompt_content += f"\nSystem Tool Index (All Available System Tools):\n{tool_index_str}\n\n"
    prompt_content += f"Currently Bound Active Tools (Full Schema Execution Access): [{bound_tools_str}]\n"
    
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
