import sys
from fastapi import APIRouter, HTTPException
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from config import logger
from backend.services.state_service import (
    get_agent_app, extract_text_from_content, list_all_threads, get_all_threads_metadata, delete_thread_data
)

router = APIRouter(prefix="/api/threads", tags=["threads"])

@router.get("")
async def list_threads():
    """List all active threads with their titles (first user query) ordered by recency."""
    try:
        agent_app = get_agent_app()
        rows = get_all_threads_metadata()
        
        threads_metadata = []
        thread_ids = []
        for thread_id, max_cp in rows:
            thread_ids.append(thread_id)
            title = "New Chat"
            if agent_app is not None:
                try:
                    state = await agent_app.aget_state({"configurable": {"thread_id": thread_id}})
                    raw_messages = state.values.get("messages", []) if state.values else []
                    for msg in raw_messages:
                        if isinstance(msg, HumanMessage):
                            text = extract_text_from_content(msg.content).strip()
                            if text:
                                single_line = " ".join(text.split())
                                title = single_line[:35] + "..." if len(single_line) > 35 else single_line
                                break
                except Exception as e:
                    logger.warning(f"Failed to fetch state title for thread {thread_id}: {e}")
                    
            threads_metadata.append({
                "id": thread_id,
                "title": title,
                "max_cp": max_cp
            })
            
        return {"threads": threads_metadata, "thread_ids": thread_ids}
    except Exception as e:
        logger.exception("Error listing threads")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/{thread_id}")
def delete_thread(thread_id: str):
    """Delete all checkpoints and history database entries for a thread."""
    try:
        if thread_id == "default-thread":
            raise HTTPException(status_code=400, detail="Cannot delete default-thread")
        delete_thread_data(thread_id)
        return {"success": True, "message": f"Successfully deleted thread '{thread_id}'"}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.exception(f"Error deleting thread {thread_id}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{thread_id}/messages")
async def get_thread_messages(thread_id: str):
    """Retrieve simplified, structured message history for a thread."""
    agent_app = get_agent_app()
    if agent_app is None:
        raise HTTPException(status_code=503, detail="Agent application is starting up.")
        
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = await agent_app.aget_state(config)
        raw_messages = state.values.get("messages", []) if (state and state.values) else []
        state_tool_history = state.values.get("tool_history", []) if (state and state.values) else []
        
        parsed_history = []
        snapshots = []
        try:
            async for snapshot in agent_app.aget_state_history(config):
                snapshots.append(snapshot)
        except Exception as snap_err:
            logger.warning(f"Failed to fetch state history snapshots for thread {thread_id}: {snap_err}")
            
        for i, msg in enumerate(raw_messages):
            if isinstance(msg, SystemMessage):
                continue
                
            if isinstance(msg, HumanMessage):
                parsed_history.append({
                    "role": "user",
                    "content": extract_text_from_content(msg.content)
                })
                
            elif isinstance(msg, AIMessage):
                tool_calls_parsed = []
                best_tool_history = []
                
                if i > 0:
                    preceding_msg = raw_messages[i-1]
                    preceding_id = getattr(preceding_msg, "id", None) if not isinstance(preceding_msg, dict) else preceding_msg.get("id")
                    msg_id = getattr(msg, "id", None) if not isinstance(msg, dict) else msg.get("id")
                    
                    for snap in snapshots:
                        snap_msgs = snap.values.get("messages", []) if (snap and snap.values) else []
                        has_preceding = False
                        has_current = False
                        
                        for m in snap_msgs:
                            m_id = getattr(m, "id", None) if not isinstance(m, dict) else m.get("id")
                            if preceding_id and m_id == preceding_id:
                                has_preceding = True
                            if msg_id and m_id == msg_id:
                                has_current = True
                                
                        if has_preceding and not has_current:
                            snap_tool_hist = snap.values.get("tool_history", []) if (snap and snap.values) else []
                            if len(snap_tool_hist) > len(best_tool_history):
                                best_tool_history = snap_tool_hist

                if not best_tool_history and state_tool_history:
                    best_tool_history = state_tool_history
                    
                current_assistant_msg_for_tools = None
                for t_msg in best_tool_history:
                    if isinstance(t_msg, AIMessage):
                        tool_calls_parsed = []
                        if hasattr(t_msg, "tool_calls") and t_msg.tool_calls:
                            for tc in t_msg.tool_calls:
                                tool_calls_parsed.append({
                                    "id": tc.get("id"),
                                    "name": tc.get("name"),
                                    "args": tc.get("args"),
                                    "output": None
                                })
                        current_assistant_msg_for_tools = {
                            "tool_calls": tool_calls_parsed
                        }
                    elif isinstance(t_msg, ToolMessage):
                        if current_assistant_msg_for_tools and "tool_calls" in current_assistant_msg_for_tools:
                            for tc in current_assistant_msg_for_tools["tool_calls"]:
                                t_call_id = getattr(t_msg, "tool_call_id", None) or (t_msg.get("tool_call_id") if isinstance(t_msg, dict) else None)
                                t_name = getattr(t_msg, "name", None) or (t_msg.get("name") if isinstance(t_msg, dict) else None)
                                if tc.get("id") == t_call_id or tc.get("name") == t_name:
                                    tc["output"] = extract_text_from_content(getattr(t_msg, "content", ""))
                                    break
                                    
                parsed_history.append({
                    "role": "assistant",
                    "content": extract_text_from_content(msg.content if hasattr(msg, "content") else ""),
                    "tool_calls": tool_calls_parsed
                })
                
        is_interrupted = False
        pending_tool_calls = []
        if state and state.next == ("tools",):
            is_interrupted = True
            tool_history = state.values.get("tool_history", []) if state.values else []
            if tool_history and hasattr(tool_history[-1], "tool_calls"):
                pending_tool_calls = tool_history[-1].tool_calls
                
        return {
            "messages": parsed_history,
            "is_interrupted": is_interrupted,
            "pending_tool_calls": pending_tool_calls
        }
    except Exception as e:
        logger.exception(f"Error fetching messages for thread {thread_id}")
        return {
            "messages": [],
            "is_interrupted": False,
            "pending_tool_calls": [],
            "error": str(e)
        }
