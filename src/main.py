import os
import sys
import sqlite3
import json
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from config import logger, GROQ_API_KEY, GRAPH_OUTPUT_PATH, LANGSMITH_TRACING
from key_manager import key_manager
from agents import workflow, RISKY_TOOLS

def print_help():
    print("""
Available Commands:
  /help            - Show this help menu
  /exit or /quit   - Exit the CLI
  /thread <id>     - Switch or view current conversation thread ID (persists history)
  /clear           - Clear the console screen
  /files           - List files created in the workspace directory
  /keys            - View status of API keys (Groq, Gemini, HuggingFace) and rotation status
""")

def print_welcome():
    print("=" * 70)
    print("       🚀 Groq & LangGraph Multi-Agent CLI Assistant 🚀")
    print("=" * 70)
    print("Single-Agent Architecture:")
    print("  - Active Agent      : Dynamically selects tools and writes the final response.")
    print("State Persistence:")
    print("  - Conversations are saved persistently in a local SQLite database.")
    print("  - Run '/help' for command list, or type 'exit' / 'quit' to leave.")
    print("Key Rotation & Failover:")
    print("  - Total Configured Keys: {total_keys}".format(total_keys=len(key_manager.keys)))
    print("  - Active: {active_keys} | Exhausted: {exhausted_keys} | Invalid: {invalid_keys}".format(
        active_keys=sum(1 for k in key_manager.keys if k.status == "active"),
        exhausted_keys=sum(1 for k in key_manager.keys if k.status == "exhausted"),
        invalid_keys=sum(1 for k in key_manager.keys if k.status == "invalid")
    ))
    print("  - Run '/keys' to view the rotation dashboard.")
    if LANGSMITH_TRACING:
        print("  - 🔗 LangSmith tracing is ENABLED.")
    print("-" * 70)

async def main():
    if not key_manager.keys:
        print("Error: No API keys configured. Please configure at least one key in your .env file.")
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, "chat_history.db")
    
    # Connect to SQLite for checkpointer memory asynchronously
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    
    async with aiosqlite.connect(db_path) as conn:
        # Create checkpointer
        memory = AsyncSqliteSaver(conn)
        
        # Compile workflow with persistence
        app = workflow.compile(checkpointer=memory, interrupt_before=["tools"])
        
        # Generate graph visualization
        try:
            os.makedirs(os.path.dirname(GRAPH_OUTPUT_PATH), exist_ok=True)
            graph_png = app.get_graph().draw_mermaid_png()
            with open(GRAPH_OUTPUT_PATH, "wb") as f:
                f.write(graph_png)
            logger.info(f"Graph visualization saved to {GRAPH_OUTPUT_PATH}")
        except Exception as e:
            logger.warning(f"Could not generate graph visualization: {e}")
        
        print_welcome()
        
        thread_id = "default-thread"
        print(f"Active Session Thread ID: '{thread_id}'")
        
        while True:
            try:
                user_input = input(f"\n[{thread_id}] User > ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ["exit", "quit", "/exit", "/quit"]:
                    print("Goodbye!")
                    break
                    
                if user_input.startswith("/"):
                    parts = user_input.split()
                    cmd = parts[0].lower()
                    
                    if cmd == "/help":
                        print_help()
                    elif cmd == "/clear":
                        os.system("cls" if os.name == "nt" else "clear")
                    elif cmd == "/files":
                        # List files in the workspace files directory
                        ws_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace_files")
                        if not os.path.exists(ws_path) or not os.listdir(ws_path):
                            print("Workspace directory is empty.")
                        else:
                            print("Workspace files:")
                            for f in os.listdir(ws_path):
                                print(f"  - {f}")
                    elif cmd == "/thread":
                        if len(parts) > 1:
                            thread_id = parts[1]
                            print(f"Switched session thread to: '{thread_id}'")
                        else:
                            print(f"Current session thread ID: '{thread_id}'")
                            print("To change session, use: /thread <new-thread-id>")
                    elif cmd == "/keys":
                        print(key_manager.get_status_report())
                    else:
                        print(f"Unknown command: {cmd}. Type /help for available commands.")
                    continue

                # Run query through the LangGraph flow
                inputs = {"messages": [HumanMessage(content=user_input)]}
                config = {"configurable": {"thread_id": thread_id}}
                
                print("\n--- Processing Request ---", flush=True)
                
                current_inputs = inputs
                while True:
                    writer_started = False
                    async for stream_mode, data in app.astream(current_inputs, config=config, stream_mode=["updates", "messages"]):
                        if stream_mode == "messages":
                            chunk, meta = data
                            node = meta.get("langgraph_node", "?")
                            if node in ("researcher", "force_summarize") and chunk.content:
                                if not writer_started:
                                    print(f"\n✍️ [Agent] Output generated:\n")
                                    print("=" * 70)
                                    writer_started = True
                                print(chunk.content, end="", flush=True)
                        elif stream_mode == "updates":
                            for node_name, output in data.items():
                                if node_name == "researcher":
                                    tool_history = output.get("tool_history", [])
                                    if tool_history:
                                        last_msg = tool_history[-1]
                                        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                                            print(f"\n⚙️ [Researcher] Triggered tool calling:")
                                            for tc in last_msg.tool_calls:
                                                print(f"   - Tool: {tc['name']} with arguments: {tc['args']}")
                                    elif "research_notes" in output:
                                        print(f"\n🔍 [Researcher] Facts gathered. Summarizing notes.")
                                        
                                elif node_name == "tools":
                                    print(f"\n📥 [Tools] Executed tool operations:")
                                    tool_msgs = output.get("tool_history", []) or output.get("messages", [])
                                    for msg in tool_msgs:
                                        content_summary = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
                                        print(f"   - {msg.name} output: {content_summary.strip()}")
                    
                    if writer_started:
                        print("\n" + "=" * 70)
                        
                    # Check graph state for interrupts
                    state = await app.aget_state(config)
                    if state.next == ("tools",):
                        tool_history = state.values.get("tool_history", [])
                        pending_calls = []
                        if tool_history and hasattr(tool_history[-1], "tool_calls"):
                            pending_calls = tool_history[-1].tool_calls
                            
                        # Check if any tool call requires approval
                        is_approval_needed = False
                        for tc in pending_calls:
                            tool_name = tc.get("name")
                            base_tool_name = tool_name.split("__")[-1] if "__" in tool_name else tool_name
                            action = RISKY_TOOLS.get(base_tool_name)
                            if action in ("approval_required", "approval_optional"):
                                is_approval_needed = True
                                
                        if is_approval_needed:
                            print(f"\n⚠️  [Approval Required] Risky tool execution requested:")
                            for tc in pending_calls:
                                print(f"   - Tool: {tc['name']}")
                                print(f"     Arguments: {json.dumps(tc['args'], indent=2)}")
                            
                            choice = input("\nApprove (a) / Reject (r) / Edit (e)? ").strip().lower()
                            if choice in ('a', 'approve', ''):
                                print("\nResuming execution with approved tools...")
                                current_inputs = None
                                continue
                            elif choice in ('r', 'reject'):
                                print("\nRejecting tool execution...")
                                rejection_msgs = []
                                for tc in pending_calls:
                                    rejection_msgs.append(
                                        ToolMessage(
                                            content="Error: Tool execution was rejected by the user. Do not attempt to retry this exact execution without modifying it or asking for user clarification.",
                                            name=tc.get("name"),
                                            tool_call_id=tc.get("id")
                                        )
                                    )
                                await app.aupdate_state(config, {"tool_history": rejection_msgs}, as_node="tools")
                                current_inputs = None
                                continue
                            elif choice in ('e', 'edit'):
                                # Allow editing the arguments of the tool call(s)
                                for i, tc in enumerate(pending_calls):
                                    print(f"\nEditing Tool Call {i+1}/{len(pending_calls)}: {tc['name']}")
                                    print(f"Current arguments: {json.dumps(tc['args'])}")
                                    new_args_input = input("Enter new JSON arguments (or press enter to keep current): ").strip()
                                    if new_args_input:
                                        try:
                                            new_args = json.loads(new_args_input)
                                            tc["args"] = new_args
                                        except Exception as err:
                                            print(f"Error parsing JSON: {err}. Keeping original arguments.")
                                
                                # Replace the last AIMessage with the edited tool calls
                                last_msg = tool_history[-1]
                                new_msg = AIMessage(
                                    content=last_msg.content,
                                    tool_calls=pending_calls,
                                    id=last_msg.id
                                )
                                await app.aupdate_state(config, {"tool_history": []}, as_node="researcher")
                                new_history = list(tool_history[:-1]) + [new_msg]
                                await app.aupdate_state(config, {"tool_history": new_history}, as_node="researcher")
                                
                                print("\nResuming execution with edited arguments...")
                                current_inputs = None
                                continue
                            else:
                                print("\nInvalid choice. Rejecting tools by default.")
                                rejection_msgs = []
                                for tc in pending_calls:
                                    rejection_msgs.append(
                                        ToolMessage(
                                            content="Error: Tool execution was rejected by the user.",
                                            name=tc.get("name"),
                                            tool_call_id=tc.get("id")
                                        )
                                    )
                                await app.aupdate_state(config, {"tool_history": rejection_msgs}, as_node="tools")
                                current_inputs = None
                                continue
                        else:
                            # Auto-resume for safe tools
                            current_inputs = None
                            continue
                    else:
                        break
                            
            except KeyboardInterrupt:
                print("\nOperation cancelled. Type 'exit' to quit.")
            except Exception as e:
                print(f"\nError: {e}")
                logger.exception("An error occurred during workflow execution.")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
