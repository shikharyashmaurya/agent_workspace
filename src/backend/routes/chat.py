import json
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from config import logger
import agents
from backend.services.state_service import get_agent_app, extract_text_from_content

router = APIRouter(prefix="/api/chat", tags=["chat"])

class ChatRequest(BaseModel):
    message: str
    thread_id: str
    strict_approval: Optional[bool] = True

class ApprovalRequest(BaseModel):
    thread_id: str
    action: str  # "approve", "reject", "edit"
    tool_call_id: Optional[str] = None
    edited_args: Optional[Dict[str, Any]] = None
    strict_approval: Optional[bool] = True

@router.post("")
async def chat_interaction(request: ChatRequest):
    """Execute chat reasoning loop and stream updates via Server-Sent Events (SSE)."""
    agent_app = get_agent_app()
    if agent_app is None:
        raise HTTPException(status_code=503, detail="Agent engine starting up. Please try again in a few seconds.")
        
    async def sse_event_generator():
        config = {"configurable": {"thread_id": request.thread_id}}
        
        try:
            if request.message.startswith("PROGRAMMATIC_TOOL_CALL:"):
                parts = request.message.replace("PROGRAMMATIC_TOOL_CALL:", "").strip().split(" | ")
                action = "continue"
                csv_path = ""
                custom_params = ""
                for p in parts:
                    if p.startswith("action="):
                        action = p.split("=", 1)[1]
                    elif p.startswith("csv_path="):
                        csv_path = p.split("=", 1)[1]
                    elif p.startswith("custom_parameters="):
                        custom_params = p.split("=", 1)[1]
                
                yield f"event: tool_call\ndata: {json.dumps({'tool_calls': [{'name': 'analyze_csv_dataset', 'args': {'csv_path': csv_path, 'action': action, 'custom_parameters': custom_params, 'thread_id': request.thread_id}, 'id': 'programmatic_call'}]})}\n\n"
                
                from tools.data_tools import analyze_csv_dataset
                tool_output = analyze_csv_dataset.invoke({
                    "csv_path": csv_path,
                    "action": action,
                    "custom_parameters": custom_params,
                    "thread_id": request.thread_id
                })
                
                content_summary = tool_output[:350] + "..." if len(tool_output) > 350 else tool_output
                yield f"event: tool_result\ndata: {json.dumps({'name': 'analyze_csv_dataset', 'content': content_summary.strip()})}\n\n"
                yield f"event: token\ndata: {json.dumps({'content': tool_output})}\n\n"
                
                await agent_app.aupdate_state(config, {"messages": [
                    HumanMessage(content="Continue analysis" if action == "continue" else "Run analysis"),
                    AIMessage(content=tool_output)
                ]})
                
                yield "event: done\ndata: {}\n\n"
                return

            inputs = {"messages": [HumanMessage(content=request.message)]}
            current_inputs = inputs
            while True:
                async for stream_mode, data in agent_app.astream(current_inputs, config=config, stream_mode=["updates", "messages"]):
                    
                    if stream_mode == "messages":
                        chunk, meta = data
                        node = meta.get("langgraph_node", "?")
                        if node in ("researcher", "force_summarize") and chunk.content:
                            token_text = extract_text_from_content(chunk.content)
                            if token_text:
                                yield f"event: token\ndata: {json.dumps({'content': token_text})}\n\n"
                            
                    elif stream_mode == "updates":
                        for node_name, output in data.items():
                            if node_name == "researcher":
                                tool_history = output.get("tool_history", [])
                                if tool_history:
                                    for msg in tool_history:
                                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                                            yield f"event: tool_call\ndata: {json.dumps({'tool_calls': msg.tool_calls})}\n\n"
                                
                                elif "research_notes" in output and output["research_notes"]:
                                    yield f"event: status_note\ndata: {json.dumps({'content': 'Facts gathered. Summarizing details...'})}\n\n"
                                    
                            elif node_name == "tools":
                                tool_msgs = output.get("tool_history", []) or output.get("messages", [])
                                for msg in tool_msgs:
                                    content = msg.content
                                    if isinstance(content, list):
                                        parts = []
                                        for item in content:
                                            if isinstance(item, dict) and "text" in item:
                                                parts.append(item["text"])
                                            elif isinstance(item, str):
                                                parts.append(item)
                                            else:
                                                parts.append(str(item))
                                        content_str = "\n".join(parts)
                                    else:
                                        content_str = str(content)
                                    content_summary = content_str[:350] + "..." if len(content_str) > 350 else content_str
                                    yield f"event: tool_result\ndata: {json.dumps({'name': msg.name, 'content': content_summary.strip()})}\n\n"
                
                state = await agent_app.aget_state(config)
                if state.next == ("tools",):
                    tool_history = state.values.get("tool_history", [])
                    pending_calls = []
                    if tool_history and hasattr(tool_history[-1], "tool_calls"):
                        pending_calls = tool_history[-1].tool_calls
                    
                    is_approval_needed = False
                    for tc in pending_calls:
                        tool_name = tc.get("name")
                        base_tool_name = tool_name.split("__")[-1] if "__" in tool_name else tool_name
                        action = agents.RISKY_TOOLS.get(base_tool_name)
                        if action == "approval_required":
                            is_approval_needed = True
                        elif action == "approval_optional" and request.strict_approval:
                            is_approval_needed = True
                            
                    if is_approval_needed:
                        logger.info(f"Interrupt before tools: approval required for {pending_calls}")
                        yield f"event: approval_required\ndata: {json.dumps({'tool_calls': pending_calls})}\n\n"
                        return
                    else:
                        logger.info("Interrupt before tools: all tools are safe. Resuming graph automatically.")
                        current_inputs = None
                        continue
                else:
                    break
            
            yield "event: done\ndata: {}\n\n"
            
        except Exception as err:
            logger.exception("Error in SSE chat stream generator")
            yield f"event: error\ndata: {json.dumps({'detail': str(err)})}\n\n"

    return StreamingResponse(sse_event_generator(), media_type="text/event-stream")

@router.post("/approve")
async def chat_approve(request: ApprovalRequest):
    """Handle human-in-the-loop tool approvals, rejections, or edits, and stream remaining graph execution."""
    agent_app = get_agent_app()
    if agent_app is None:
        raise HTTPException(status_code=503, detail="Agent engine starting up. Please try again in a few seconds.")
        
    async def sse_event_generator():
        config = {"configurable": {"thread_id": request.thread_id}}
        
        try:
            state = await agent_app.aget_state(config)
            if state.next != ("tools",):
                yield f"event: error\ndata: {json.dumps({'detail': 'Thread is not currently waiting for tool approval.'})}\n\n"
                return
                
            tool_history = state.values.get("tool_history", [])
            pending_calls = []
            if tool_history and hasattr(tool_history[-1], "tool_calls"):
                pending_calls = tool_history[-1].tool_calls
                
            if not pending_calls:
                yield f"event: error\ndata: {json.dumps({'detail': 'No pending tool calls found in state.'})}\n\n"
                return
                
            if request.action == "reject":
                rejection_msgs = []
                for tc in pending_calls:
                    if not request.tool_call_id or tc.get("id") == request.tool_call_id:
                        rejection_msgs.append(
                            ToolMessage(
                                content="Error: Tool execution was rejected by the user. Do not attempt to retry this exact execution without modifying it or asking for user clarification.",
                                name=tc.get("name"),
                                tool_call_id=tc.get("id")
                            )
                        )
                if rejection_msgs:
                    logger.info(f"Injecting rejection messages for thread {request.thread_id}: {rejection_msgs}")
                    await agent_app.aupdate_state(config, {"tool_history": rejection_msgs}, as_node="tools")
                    
            elif request.action == "edit":
                if not request.tool_call_id:
                    yield f"event: error\ndata: {json.dumps({'detail': 'tool_call_id is required for edit action.'})}\n\n"
                    return
                if request.edited_args is None:
                    yield f"event: error\ndata: {json.dumps({'detail': 'edited_args is required for edit action.'})}\n\n"
                    return
                    
                last_msg = tool_history[-1]
                if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
                    new_tool_calls = []
                    for tc in last_msg.tool_calls:
                        if tc.get("id") == request.tool_call_id:
                            tc_copy = tc.copy()
                            tc_copy["args"] = request.edited_args
                            new_tool_calls.append(tc_copy)
                        else:
                            new_tool_calls.append(tc)
                            
                    new_msg = AIMessage(
                        content=last_msg.content,
                        tool_calls=new_tool_calls,
                        id=last_msg.id
                    )
                    
                    await agent_app.aupdate_state(config, {"tool_history": []}, as_node="researcher")
                    new_history = list(tool_history[:-1]) + [new_msg]
                    await agent_app.aupdate_state(config, {"tool_history": new_history}, as_node="researcher")
                    logger.info(f"Updated tool calls with edited arguments for thread {request.thread_id}")
                    
            elif request.action == "approve":
                logger.info(f"Approved execution of tool calls for thread {request.thread_id}")
                
            else:
                yield f"event: error\ndata: {json.dumps({'detail': f'Unknown action: {request.action}'})}\n\n"
                return
                
            current_inputs = None
            while True:
                async for stream_mode, data in agent_app.astream(current_inputs, config=config, stream_mode=["updates", "messages"]):
                    
                    if stream_mode == "messages":
                        chunk, meta = data
                        node = meta.get("langgraph_node", "?")
                        if node in ("researcher", "force_summarize") and chunk.content:
                            token_text = extract_text_from_content(chunk.content)
                            if token_text:
                                yield f"event: token\ndata: {json.dumps({'content': token_text})}\n\n"
                            
                    elif stream_mode == "updates":
                        for node_name, output in data.items():
                            if node_name == "researcher":
                                t_hist = output.get("tool_history", [])
                                if t_hist:
                                    for msg in t_hist:
                                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                                            yield f"event: tool_call\ndata: {json.dumps({'tool_calls': msg.tool_calls})}\n\n"
                                elif "research_notes" in output and output["research_notes"]:
                                    yield f"event: status_note\ndata: {json.dumps({'content': 'Facts gathered. Summarizing details...'})}\n\n"
                                    
                            elif node_name == "tools":
                                tool_msgs = output.get("tool_history", []) or output.get("messages", [])
                                for msg in tool_msgs:
                                    content = msg.content
                                    if isinstance(content, list):
                                        parts = []
                                        for item in content:
                                            if isinstance(item, dict) and "text" in item:
                                                parts.append(item["text"])
                                            elif isinstance(item, str):
                                                parts.append(item)
                                            else:
                                                parts.append(str(item))
                                        content_str = "\n".join(parts)
                                    else:
                                        content_str = str(content)
                                    content_summary = content_str[:350] + "..." if len(content_str) > 350 else content_str
                                    yield f"event: tool_result\ndata: {json.dumps({'name': msg.name, 'content': content_summary.strip()})}\n\n"
                
                state = await agent_app.aget_state(config)
                if state.next == ("tools",):
                    t_hist = state.values.get("tool_history", [])
                    p_calls = []
                    if t_hist and hasattr(t_hist[-1], "tool_calls"):
                        p_calls = t_hist[-1].tool_calls
                        
                    is_approval_needed = False
                    for tc in p_calls:
                        tool_name = tc.get("name")
                        base_tool_name = tool_name.split("__")[-1] if "__" in tool_name else tool_name
                        action = agents.RISKY_TOOLS.get(base_tool_name)
                        if action == "approval_required":
                            is_approval_needed = True
                        elif action == "approval_optional" and request.strict_approval:
                            is_approval_needed = True
                            
                    if is_approval_needed:
                        logger.info(f"Interrupt before tools (secondary): approval required for {p_calls}")
                        yield f"event: approval_required\ndata: {json.dumps({'tool_calls': p_calls})}\n\n"
                        return
                    else:
                        logger.info("Interrupt before tools (secondary): all tools safe. Resuming.")
                        current_inputs = None
                        continue
                else:
                    break
                    
            yield "event: done\ndata: {}\n\n"
            
        except Exception as err:
            logger.exception("Error in SSE chat approve generator")
            yield f"event: error\ndata: {json.dumps({'detail': str(err)})}\n\n"
            
    return StreamingResponse(sse_event_generator(), media_type="text/event-stream")
