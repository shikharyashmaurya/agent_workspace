import os
import sys
import shutil
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_mcp_adapters.client import MultiServerMCPClient

# Force subprocesses to use UTF-8 stream encoding
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"

# Add parent directory of backend (src/) to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GRAPH_OUTPUT_PATH, logger
from tools import DB_PATH
import agents
from backend.services.state_service import set_agent_app, set_mcp_client, set_mcp_tools
from backend.routes import chat_router, health_router, threads_router, webhooks_router
from services.scheduler import ai_news_scheduler

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Path details
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mcp_server_path = os.path.join(base_dir, "mcp_server.py")
    
    logger.info(f"FastAPI lifespan: Starting MCP client connection to server at {mcp_server_path}")
    
    # Pre-load model AND tool vector embeddings into RAM in background so both are ready with 0 delay during chat
    import threading
    import agents
    threading.Thread(target=agents.preload_tool_embeddings, daemon=True).start()
    logger.info("FastAPI lifespan: Background eager warmup of embedding model & pre-calculated tool vectors initiated.")
    
    # Start background AI news scheduler
    ai_news_scheduler.start()
    logger.info("FastAPI lifespan: AI News Webhook Scheduler initialized.")
    
    # 2. Configure MCP Client connection to local MCP Server and optional Everything Server
    npx_cmd = "npx.cmd" if sys.platform.startswith("win") else "npx"
    mcp_servers = {
        "workspace_tools": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [mcp_server_path]
        }
    }
    if shutil.which(npx_cmd):
        mcp_servers["everything_server"] = {
            "transport": "stdio",
            "command": npx_cmd,
            "args": ["-y", "@modelcontextprotocol/server-everything"]
        }
    else:
        logger.info("npx not found in PATH; skipping everything_server.")

    mcp_client = MultiServerMCPClient(mcp_servers)
    set_mcp_client(mcp_client)
    
    # 3. Load tools directly from client
    logger.info("FastAPI lifespan: Connecting to MCP Server and loading tools...")
    mcp_tools = await mcp_client.get_tools()
    set_mcp_tools(mcp_tools)
    logger.info(f"FastAPI lifespan: Loaded {len(mcp_tools)} tools from MCP server.")
    
    # 4. Initialize LangGraph SQLite persistence checkpointer asynchronously
    import aiosqlite
    try:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError:
        from langgraph_checkpoint_sqlite.aio import AsyncSqliteSaver
    
    async with aiosqlite.connect(DB_PATH) as conn:
        memory = AsyncSqliteSaver(conn)
        
        # Set active MCP tools and compile agent workflow
        agents.active_mcp_tools = mcp_tools
        agent_app = agents.workflow.compile(checkpointer=memory, interrupt_before=["tools"])
        set_agent_app(agent_app)
        
        # Generate agent graph png visualization
        try:
            os.makedirs(os.path.dirname(GRAPH_OUTPUT_PATH), exist_ok=True)
            graph_png = agent_app.get_graph().draw_mermaid_png()
            with open(GRAPH_OUTPUT_PATH, "wb") as f:
                f.write(graph_png)
            logger.info(f"FastAPI lifespan: Graph visualization saved to {GRAPH_OUTPUT_PATH}")
        except Exception as e:
            logger.warning(f"FastAPI lifespan: Graph visualization error: {e}")
            
        yield # Application running
        
    ai_news_scheduler.stop()
    logger.info("FastAPI lifespan: AI News Webhook Scheduler stopped cleanly.")
    logger.info("FastAPI lifespan: Database checkpointer cleanly disconnected.")

# Initialize FastAPI app with CORS middleware
app = FastAPI(
    title="Multi-Agent Workspace Backend",
    description="Modular FastAPI Backend for LangGraph Agentic Platform with MCP Tools Integration",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Register modular sub-routers
app.include_router(chat_router)
app.include_router(health_router)
app.include_router(threads_router)
app.include_router(webhooks_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)

