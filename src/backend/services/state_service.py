import os
import sqlite3
from typing import Any, Optional
from tools import DB_PATH, WORKSPACE_DIR

# Global application references set during FastAPI lifespan
_agent_app: Optional[Any] = None
_mcp_client: Optional[Any] = None
_mcp_tools: list = []

def set_agent_app(app: Any):
    global _agent_app
    _agent_app = app

def get_agent_app() -> Optional[Any]:
    return _agent_app

def set_mcp_client(client: Any):
    global _mcp_client
    _mcp_client = client

def get_mcp_client() -> Optional[Any]:
    return _mcp_client

def set_mcp_tools(tools: list):
    global _mcp_tools
    _mcp_tools = tools

def get_mcp_tools() -> list:
    return _mcp_tools

def extract_text_from_content(content: Any) -> str:
    """Extract plain text string representation from message content objects."""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    elif not isinstance(content, str):
        return str(content if content is not None else "")
    return content

def get_db_connection():
    """Get sqlite3 connection with WAL mode and 30-second busy timeout for concurrent multi-user safety."""
    if not os.path.exists(DB_PATH):
        os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    return conn

def list_all_threads() -> list:
    """Query SQLite database checkpointer for distinct thread IDs ordered by most recent activity."""
    if not os.path.exists(DB_PATH):
        return []
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'")
    if not cursor.fetchone():
        conn.close()
        return []
    cursor.execute("SELECT thread_id, MAX(checkpoint_id) as max_cp FROM checkpoints GROUP BY thread_id ORDER BY max_cp DESC")
    threads = [row[0] for row in cursor.fetchall()]
    conn.close()
    return threads

def get_all_threads_metadata() -> list:
    """Query SQLite database checkpointer for threads with max checkpoint_id ordered by recency."""
    if not os.path.exists(DB_PATH):
        return []
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'")
    if not cursor.fetchone():
        conn.close()
        return []
    cursor.execute("SELECT thread_id, MAX(checkpoint_id) as max_cp FROM checkpoints GROUP BY thread_id ORDER BY max_cp DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

def delete_thread_data(thread_id: str) -> bool:
    """Delete checkpoints and state data for a given thread_id."""
    conn = get_db_connection()
    cursor = conn.cursor()
    for table in ["checkpoints", "checkpoint_writes", "checkpoint_blobs", "writes"]:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,))
        if cursor.fetchone():
            cursor.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
    conn.commit()
    conn.close()
    return True
