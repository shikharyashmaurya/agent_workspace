import logging
import warnings
# Suppress noisy watch warnings from Streamlit watcher for uninstalled optional modules in transformers
logging.getLogger("streamlit.watcher.local_sources_watcher").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*use_container_width.*")

import streamlit as st
import os
import requests
import json
import re
import time
import ast
import uuid

# Set up page configurations
st.set_page_config(
    page_title="Multi-Agent AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

BACKEND_URL = "http://127.0.0.1:8000"

# Custom premium styling using CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .title-container {
        display: flex;
        align-items: center;
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%);
        padding: 2.2rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 2rem;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }
    
    .title-text {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.6rem;
        margin: 0;
    }
    
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 0.6rem;
        margin-bottom: 0;
    }

    .sidebar-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 0.8rem;
        margin-top: 0.5rem;
    }

    .status-trace {
        padding: 0.9rem 1rem;
        border-radius: 8px;
        background-color: rgba(59, 130, 246, 0.12);
        border-left: 4px solid #3b82f6;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: var(--text-color);
        line-height: 1.6;
    }

    .status-trace code {
        background-color: rgba(59, 130, 246, 0.2);
        padding: 2px 7px;
        border-radius: 4px;
        color: #60a5fa;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .status-notes {
        padding: 0.9rem 1rem;
        border-radius: 8px;
        background-color: rgba(168, 85, 247, 0.12);
        border-left: 4px solid #a855f7;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: var(--text-color);
        line-height: 1.6;
    }

    .status-notes code {
        background-color: rgba(168, 85, 247, 0.2);
        padding: 2px 7px;
        border-radius: 4px;
        color: #c084fc;
        font-size: 0.88rem;
        font-weight: 600;
    }
    
    .status-tool-success {
        padding: 0.9rem 1rem;
        border-radius: 8px;
        background-color: rgba(34, 197, 94, 0.12);
        border-left: 4px solid #22c55e;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: var(--text-color);
        line-height: 1.6;
    }

    .status-tool-success code {
        background-color: rgba(34, 197, 94, 0.18);
        padding: 2px 7px;
        border-radius: 4px;
        color: #4ade80;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .status-tool-error {
        padding: 0.9rem 1rem;
        border-radius: 8px;
        background-color: rgba(239, 68, 68, 0.12);
        border-left: 4px solid #ef4444;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
        color: var(--text-color);
        line-height: 1.6;
    }

    .status-tool-error code {
        background-color: rgba(239, 68, 68, 0.18);
        padding: 2px 7px;
        border-radius: 4px;
        color: #f87171;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .status-trace strong, .status-notes strong,
    .status-tool-success strong, .status-tool-error strong {
        color: var(--text-color);
        font-weight: 700;
    }

    .status-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-color);
        opacity: 0.7;
        margin-bottom: 2px;
    }

    .tool-output-pre {
        margin: 6px 0 0 0;
        padding: 8px 10px;
        font-size: 0.85rem;
        white-space: pre-wrap;
        word-wrap: break-word;
        max-height: 250px;
        overflow-y: auto;
        border-radius: 6px;
        background-color: var(--secondary-background-color, rgba(0, 0, 0, 0.25));
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        line-height: 1.5;
    }
    
    /* Highlight links with premium theme color and make them distinct */
    a {
        color: #818cf8 !important;
        text-decoration: underline !important;
        font-weight: 600;
        transition: color 0.2s ease-in-out;
    }
    
    a:hover {
        color: #a78bfa !important;
    }

    @media (prefers-color-scheme: light) {
        .status-trace code {
            color: #1d4ed8 !important;
            background-color: rgba(59, 130, 246, 0.15) !important;
        }
        .status-notes code {
            color: #7e22ce !important;
            background-color: rgba(168, 85, 247, 0.15) !important;
        }
        .status-tool-success code {
            color: #15803d !important;
            background-color: rgba(34, 197, 94, 0.15) !important;
        }
        .status-tool-error code {
            color: #b91c1c !important;
            background-color: rgba(239, 68, 68, 0.15) !important;
        }
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace_files")

# Helper to format tool arguments beautifully
def format_tool_args(args):
    if not args:
        return ""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return args
    if isinstance(args, dict):
        formatted_parts = []
        small_args = {}
        large_args = {}
        for k, v in args.items():
            if isinstance(v, str) and ("\n" in v or len(v) > 100):
                large_args[k] = v
            else:
                small_args[k] = v
        if small_args:
            formatted_parts.append(json.dumps(small_args, indent=2))
        for k, v in large_args.items():
            formatted_parts.append(f"{k.capitalize()}:\n{v}")
        return "\n\n".join(formatted_parts)
    return str(args)

# Helper to format tool outputs by extracting pure text if it is in block/message format
def format_tool_output(output):
    if not output:
        return ""
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except Exception:
            try:
                parsed = ast.literal_eval(output)
            except Exception:
                parsed = output
    else:
        parsed = output
        
    if isinstance(parsed, list):
        text_parts = []
        for block in parsed:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    text_parts.append(block["text"])
                elif "text" in block and block["text"]:
                    text_parts.append(block["text"])
                elif "output" in block and block["output"]:
                    text_parts.append(str(block["output"]))
            else:
                text_parts.append(str(block))
        if text_parts:
            return "\n".join(text_parts)
            
    if isinstance(parsed, dict):
        if parsed.get("type") == "text" and parsed.get("text"):
            return parsed["text"]
        if "text" in parsed and parsed["text"]:
            return parsed["text"]
        if "output" in parsed and parsed["output"]:
            return str(parsed["output"])
            
    return str(output)

# Check backend connection and auto-retry if not available
backend_connected = False
try:
    response = requests.get(f"{BACKEND_URL}/api/threads", timeout=1.0)
    if response.status_code == 200:
        backend_connected = True
except Exception:
    backend_connected = False

if not backend_connected:
    st.markdown("""
        <div style='display: flex; flex-direction: column; align-items: center; justify-content: center; height: 60vh; text-align: center; font-family: "Inter", sans-serif;'>
            <h2 style='font-family: "Outfit", sans-serif; color: var(--text-color); margin-bottom: 1rem;'>🔄 Connecting to Backend Server</h2>
            <p style='color: var(--text-color); opacity: 0.7; max-width: 500px; line-height: 1.6;'>
                Waiting for the FastAPI backend at <code>http://127.0.0.1:8000</code> to start up. 
                The interface will load automatically once the server is ready.
            </p>
        </div>
    """, unsafe_allow_html=True)
    time.sleep(2)
    st.rerun()

# Helper functions to query the FastAPI backend
def get_existing_threads():
    try:
        response = requests.get(f"{BACKEND_URL}/api/threads")
        if response.status_code == 200:
            res_data = response.json()
            raw_threads = res_data.get("threads", [])
            formatted = []
            for item in raw_threads:
                if isinstance(item, dict):
                    formatted.append(item)
                elif isinstance(item, str):
                    formatted.append({"id": item, "title": item})
            return formatted
    except Exception:
        pass
    return []

def get_workspace_files():
    if not os.path.exists(WORKSPACE_DIR):
        os.makedirs(WORKSPACE_DIR, exist_ok=True)
    file_list = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        for f in files:
            rel_path = os.path.relpath(os.path.join(root, f), WORKSPACE_DIR)
            file_list.append(rel_path)
    return sorted(file_list)

# Initialize state - Every application launch starts a fresh empty chat
if "current_thread" not in st.session_state:
    st.session_state.current_thread = f"chat_{uuid.uuid4().hex[:8]}"

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<div class='sidebar-title'>💬 Conversations</div>", unsafe_allow_html=True)
    
    # Instant New Chat button at top of sidebar
    if st.button("➕ New Chat", width="stretch", type="primary"):
        new_tid = f"chat_{uuid.uuid4().hex[:8]}"
        st.session_state.current_thread = new_tid
        st.session_state.conversation_thread_selector = new_tid
        st.rerun()
        
    threads_data = get_existing_threads()
    
    # Ensure current active thread is present in selection list
    existing_ids = [t["id"] for t in threads_data]
    if st.session_state.current_thread not in existing_ids:
        threads_data.insert(0, {"id": st.session_state.current_thread, "title": "➕ New Chat"})
        
    thread_map = {}
    options = []
    for t in threads_data:
        t_id = t["id"]
        t_title = t.get("title", "New Chat")
        if t_title in ("New Chat", "➕ New Chat"):
            label = f"💬 New Chat ({t_id[:6]})"
        else:
            label = f"💬 {t_title}"
        thread_map[t_id] = label
        options.append(t_id)
        
    try:
        current_idx = options.index(st.session_state.current_thread)
    except ValueError:
        current_idx = 0

    st.session_state.conversation_thread_selector = st.session_state.current_thread

    def on_thread_select_change():
        st.session_state.current_thread = st.session_state.conversation_thread_selector
        
    selected_thread_id = st.selectbox(
        "Select Conversation",
        options=options,
        index=current_idx,
        format_func=lambda tid: thread_map.get(tid, tid),
        key="conversation_thread_selector",
        on_change=on_thread_select_change
    )
    
    if selected_thread_id != st.session_state.current_thread:
        st.session_state.current_thread = selected_thread_id
        st.rerun()
        
    # Delete Chat button
    col_del_chat, _ = st.columns([1, 1])
    with col_del_chat:
        if st.button("🗑️ Delete Chat", width="stretch", type="secondary"):
            thread_to_delete = st.session_state.current_thread
            try:
                response = requests.delete(f"{BACKEND_URL}/api/threads/{thread_to_delete}")
                if response.status_code == 200:
                    new_tid = f"chat_{uuid.uuid4().hex[:8]}"
                    st.session_state.current_thread = new_tid
                    st.session_state.conversation_thread_selector = new_tid
                    st.success("Deleted conversation.")
                    st.rerun()
                else:
                    st.error(f"Error: {response.json().get('detail', 'Could not delete')}")
            except Exception as e:
                st.error(f"Error deleting thread: {e}")

    # Workspace File Explorer Section
    st.markdown("<hr style='border-color: rgba(255, 255, 255, 0.15); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-title'>📂 Workspace Files</div>", unsafe_allow_html=True)
    
    with st.expander("📤 Upload File(s) or Folder (.zip)", expanded=False):
        st.markdown("<p style='font-size:0.85rem; color:#94a3b8; margin-bottom: 8px;'>Upload files or folder archives (.zip). They will be stored in <code>workspace_files</code> on the server without adding to chat context until requested.</p>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Choose file(s) or .zip folder",
            accept_multiple_files=True,
            key="workspace_file_uploader",
            help="Files uploaded here will be saved directly into workspace_files on the server."
        )
        extract_zip_opt = st.checkbox("Auto-extract .zip folders", value=True)
        if uploaded_files:
            if st.button("🚀 Upload to Workspace", width="stretch", type="primary"):
                files_payload = []
                for uf in uploaded_files:
                    files_payload.append(("files", (uf.name, uf.getvalue(), uf.type or "application/octet-stream")))
                try:
                    res = requests.post(
                        f"{BACKEND_URL}/api/files/upload",
                        files=files_payload,
                        data={"extract_zip": str(extract_zip_opt).lower()}
                    )
                    if res.status_code == 200:
                        res_json = res.json()
                        st.success(f"✅ {res_json.get('message', 'Files uploaded successfully!')}")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(f"Upload failed: {res.text}")
                except Exception as e:
                    st.error(f"Error uploading files: {e}")

    files = get_workspace_files()
    if not files:
        st.info("No files in workspace yet.")
    else:
        selected_file = st.selectbox(
            "Select file to view/download",
            options=["-- Select a file --"] + files
        )
        if selected_file != "-- Select a file --":
            file_path = os.path.join(WORKSPACE_DIR, selected_file)
            try:
                ext = os.path.splitext(selected_file)[1].lower()
                is_image = ext in [".png", ".jpg", ".jpeg"]
                
                if is_image:
                    st.image(file_path, caption=selected_file, width="stretch")
                    with open(file_path, "rb") as f:
                        file_data = f.read()
                    mime_type = f"image/{ext[1:]}"
                else:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        file_content = f.read()
                    st.text_area("File Preview", value=file_content, height=180, disabled=True)
                    file_data = file_content.encode("utf-8")
                    mime_type = "text/html" if ext == ".html" else "text/plain"
                
                st.download_button(
                    label=f"⬇️ Download {selected_file}",
                    data=file_data,
                    file_name=selected_file,
                    mime=mime_type,
                    width="stretch"
                )
            except Exception as e:
                st.error(f"Error reading file: {e}")

    # Agent Graph Visualization Section
    st.markdown("<hr style='border-color: rgba(255, 255, 255, 0.15); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-title'>📊 Agent Graph</div>", unsafe_allow_html=True)
    
    try:
        graph_status = requests.get(f"{BACKEND_URL}/api/graph")
        if graph_status.status_code == 200:
            st.image(f"{BACKEND_URL}/api/graph", caption="Agent Graph (Researcher ⇄ Tools)", width="stretch")
        else:
            st.info("Graph visualization not yet generated.")
    except Exception:
        st.info("Waiting for FastAPI backend to start...")

    # API Keys Status Section
    st.markdown("<hr style='border-color: rgba(255, 255, 255, 0.15); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-title'>🔑 API Keys Status</div>", unsafe_allow_html=True)
    
    try:
        keys_response = requests.get(f"{BACKEND_URL}/api/keys")
        if keys_response.status_code == 200:
            keys_list = keys_response.json().get("keys", [])
            for key in keys_list:
                name = key["name"]
                provider = key["provider"]
                status = key["status"]
                rem_seconds = key["cooldown_remaining_sec"]
                
                if status == "active":
                    status_indicator = "🟢"
                    status_text = "Active"
                elif status == "exhausted":
                    status_indicator = "🟡"
                    hours = int(rem_seconds // 3600)
                    minutes = int((rem_seconds % 3600) // 60)
                    status_text = f"Exhausted (resets in {hours}h {minutes}m)"
                else:
                    status_indicator = "🔴"
                    status_text = "Invalid"
                    
                st.markdown(f"**{name}** ({provider})\n\n{status_indicator} {status_text}")
        else:
            st.error("Failed to read keys status.")
    except Exception:
        st.info("API Key status details will load after backend starts.")
        
    # Safety Settings Section
    st.markdown("<hr style='border-color: rgba(255, 255, 255, 0.15); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-title'>🔒 Safety Settings</div>", unsafe_allow_html=True)
    
    if "strict_approval" not in st.session_state:
        st.session_state.strict_approval = True
        
    st.session_state.strict_approval = st.toggle(
        "Strict Approval Mode",
        value=st.session_state.strict_approval,
        help="Requires manual approval for risky tool calls (file writing, python code execution) and optionally page validations/plots."
    )

    # Auto-Poster Webhook Controls Section
    st.markdown("<hr style='border-color: rgba(255, 255, 255, 0.15); margin: 1.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-title'>⚡ AI News Webhook Controls</div>", unsafe_allow_html=True)
    
    with st.expander("⚙️ Configure Webhook & Scheduler", expanded=False):
        try:
            webhook_res = requests.get(f"{BACKEND_URL}/api/webhooks/config", timeout=2.0)
            if webhook_res.status_code == 200:
                wh_config = webhook_res.json()
                is_running = wh_config.get("running", False)
                is_enabled = wh_config.get("enabled", True)
                curr_interval = wh_config.get("interval_minutes", 60)
                curr_topic = wh_config.get("search_topic", "latest AI artificial intelligence news breakthroughs")
                curr_depth = wh_config.get("dedup_depth", 5)
                
                status_icon = "🟢" if (is_running and is_enabled) else "⏸️"
                st.markdown(f"**Scheduler Status:** {status_icon} {'Active' if (is_running and is_enabled) else 'Paused'}")
                st.markdown(f"**Last Run:** {wh_config.get('last_run') or 'Never'}")
                st.markdown(f"**Last Status:** `{wh_config.get('last_status') or 'N/A'}`")
                
                st.divider()
                
                new_enabled = st.toggle("Enable Auto-Posting Scheduler", value=is_enabled, key="wh_toggle_enabled")
                new_interval = st.number_input("Posting Interval (Minutes)", min_value=1, max_value=1440, value=curr_interval, step=5, key="wh_input_interval")
                new_topic = st.text_input("News Search Query / Topic", value=curr_topic, key="wh_input_topic")
                new_depth = st.number_input("Deduplication History Depth", min_value=1, max_value=20, value=curr_depth, step=1, key="wh_input_depth")
                
                if st.button("💾 Save Webhook Config", width="stretch", type="primary"):
                    save_payload = {
                        "enabled": new_enabled,
                        "interval_seconds": int(new_interval * 60),
                        "search_topic": new_topic,
                        "dedup_depth": int(new_depth)
                    }
                    save_res = requests.post(f"{BACKEND_URL}/api/webhooks/config", json=save_payload)
                    if save_res.status_code == 200:
                        st.success("✅ Webhook config updated!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(f"Error updating config: {save_res.text}")
                
                st.divider()
                if st.button("🚀 Trigger AI News Post Now", width="stretch", type="secondary"):
                    with st.spinner("Executing AI News fetch, deduplication check & Instagram post..."):
                        trig_res = requests.post(f"{BACKEND_URL}/api/webhooks/trigger-ai-news")
                        if trig_res.status_code == 200:
                            st.success("✅ AI News post job completed!")
                            st.json(trig_res.json())
                        else:
                            st.error(f"Trigger failed: {trig_res.text}")
            else:
                st.warning("Could not connect to Webhook configuration endpoint.")
        except Exception as e:
            st.info("Webhook controls will load when backend server starts.")

# --- MAIN PAGE ---

st.markdown("""
<div class='title-container'>
    <div>
        <h1 class='title-text'>🤖 Agentic Workspace</h1>
        <p class='subtitle-text'>LangGraph Single-Agent Architecture with FastAPI backend, MCP tools connectivity, and Streamlit frontend</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Fetch historical messages for the active thread from backend
parsed_messages = []
is_interrupted = False
pending_tool_calls = []
try:
    history_response = requests.get(f"{BACKEND_URL}/api/threads/{st.session_state.current_thread}/messages")
    if history_response.status_code == 200:
        res_data = history_response.json()
        parsed_messages = res_data.get("messages", [])
        is_interrupted = res_data.get("is_interrupted", False)
        pending_tool_calls = res_data.get("pending_tool_calls", [])
except Exception:
    st.warning("🔄 Connecting to Backend Server...")

# Render clean chat history
for idx_msg, msg in enumerate(parsed_messages):
    role = msg["role"]
    content = msg["content"]
    
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    elif role == "assistant":
        with st.chat_message("assistant"):
            # Show tool executions if any happened during this turn
            tool_calls = msg.get("tool_calls", [])
            tool_outputs_combined = []
            if tool_calls:
                with st.expander("🔍 Research & Tool Activity", expanded=False):
                    for tc in tool_calls:
                        formatted_args = format_tool_args(tc.get("args", ""))
                        trace_html = (
                            f"<div class='status-trace'>"
                            f"<span style='font-size:1.05em;'>⚙️</span> <strong>Researcher</strong> called tool <code>{tc['name']}</code><br>"
                            f"<span class='status-label'>Arguments</span><br>"
                            f"<pre class='tool-output-pre'>{formatted_args}</pre></div>"
                        )
                        st.markdown(trace_html, unsafe_allow_html=True)
                        
                        if tc.get("output"):
                            formatted_output = format_tool_output(tc["output"])
                            tool_outputs_combined.append(formatted_output)
                            content_summary = formatted_output[:2500] + "..." if len(formatted_output) > 2500 else formatted_output
                            content_stripped = content_summary.strip()
                            is_error = content_stripped.lower().startswith("error") or "error:" in content_stripped.lower()[:50] or "no results found" in content_stripped.lower()[:60]
                            trace_class = "status-tool-error" if is_error else "status-tool-success"
                            status_icon = "❌" if is_error else "✅"
                            res_html = (
                                f"<div class='{trace_class}'>"
                                f"<span style='font-size:1.05em;'>{status_icon}</span> <strong>Tool</strong> <code>{tc['name']}</code> <strong>result:</strong><br>"
                                f"<pre class='tool-output-pre'>{content_stripped}</pre></div>"
                            )
                            st.markdown(res_html, unsafe_allow_html=True)

                            # Directly render download buttons for any generated files inside the tool execution expander
                            tc_file_matches = re.findall(r'([\w\-/%]+\.(?:png|jpg|jpeg|md|csv|html|txt|json))', formatted_output)
                            ws_dir_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace_files")
                            tc_seen = set()
                            for f_match in tc_file_matches:
                                from urllib.parse import unquote
                                clean_f = unquote(f_match).strip("`\"'()[]")
                                if clean_f in tc_seen or not clean_f:
                                    continue
                                full_f_path = os.path.join(ws_dir_path, clean_f)
                                if os.path.exists(full_f_path) and os.path.isfile(full_f_path):
                                    tc_seen.add(clean_f)
                                    try:
                                        ext_tc = os.path.splitext(clean_f)[1].lower()
                                        mime_map_tc = {
                                            ".csv": "text/csv", ".png": "image/png", ".jpg": "image/jpeg",
                                            ".jpeg": "image/jpeg", ".md": "text/markdown", ".txt": "text/plain",
                                            ".html": "text/html", ".json": "application/json"
                                        }
                                        mime_tc = mime_map_tc.get(ext_tc, "application/octet-stream")
                                        with open(full_f_path, "rb") as f_data_tc:
                                            btn_data_tc = f_data_tc.read()
                                        st.download_button(
                                            label=f"⬇️ Download {os.path.basename(clean_f)}",
                                            data=btn_data_tc,
                                            file_name=os.path.basename(clean_f),
                                            mime=mime_tc,
                                            key=f"dl_tool_{clean_f.replace('/', '_')}_{tc.get('id', 'tool')}_{idx_msg}"
                                        )
                                    except Exception:
                                        pass
            
            # Normalize content to string
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        parts.append(item["text"])
                    elif isinstance(item, str):
                        parts.append(item)
                    else:
                        parts.append(str(item))
                content = "\n".join(parts)
            elif not isinstance(content, str):
                content = str(content if content is not None else "")

            if content:
                # 1. URL-encode targets of markdown links that contain spaces or parentheses
                def encode_markdown_url(match):
                    label_part = match.group(1)
                    url_part = match.group(2)
                    url_encoded = url_part.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
                    return f"{label_part}({url_encoded})"
                
                content = re.sub(
                    r'(!?\[[^\]]*\])\(([^)]*(?:\([^)]*\)[^)]*)*\.(?:png|jpg|jpeg|md|csv|html|txt|json))\)',
                    encode_markdown_url,
                    content
                )
                
                # 2. Rewrite relative links to absolute backend HTML links opening in a new tab
                def make_inline_file_link(match):
                    label = match.group(1)
                    file_path = match.group(2)
                    url = f"{BACKEND_URL}/api/files/{file_path}"
                    return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{label}</a>'

                content = re.sub(
                    r'(?<!\!)\[([^\]]+)\]\(((?!http[s]?://)[\w\-/%]+\.(?:png|jpg|jpeg|md|csv|html|txt|json))\)',
                    make_inline_file_link,
                    content
                )
                st.markdown(content, unsafe_allow_html=True)
                
            # Scan for and render generated visual assets inline
            str_tool_outputs = [str(o) for o in tool_outputs_combined]
            combined_turn_text = (content or "") + " " + " ".join(str_tool_outputs)
            img_matches = re.findall(r'([\w\-%/]+\.(?:png|jpg|jpeg))', combined_turn_text)
            seen_imgs = set()
            for img_name in img_matches:
                if img_name in seen_imgs:
                    continue
                seen_imgs.add(img_name)
                
                from urllib.parse import unquote
                decoded_img_name = unquote(img_name)
                ws_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace_files")
                path = os.path.join(ws_path, decoded_img_name)
                if os.path.exists(path):
                    st.image(f"{BACKEND_URL}/api/files/{img_name}", caption=f"📊 Generated Visual: {decoded_img_name}", width="stretch")

            # Scan for any workspace files mentioned (e.g. test_plan.json, plan_run_log.json, etc.) and render download buttons
            file_candidates = re.findall(r'([\w\-/%]+\.(?:png|jpg|jpeg|md|csv|html|txt|json))', combined_turn_text)
            seen_files = set()
            ws_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workspace_files")
            
            mime_map = {
                ".csv": "text/csv",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".md": "text/markdown",
                ".txt": "text/plain",
                ".html": "text/html",
                ".json": "application/json"
            }

            for filename in file_candidates:
                from urllib.parse import unquote
                clean_filename = unquote(filename).strip("`\"'()[]")
                if clean_filename in seen_files or not clean_filename:
                    continue
                
                full_path = os.path.join(ws_dir, clean_filename)
                if os.path.exists(full_path) and os.path.isfile(full_path):
                    seen_files.add(clean_filename)
                    try:
                        ext = os.path.splitext(clean_filename)[1].lower()
                        mime = mime_map.get(ext, "application/octet-stream")
                        with open(full_path, "rb") as f_data:
                            btn_data = f_data.read()
                        
                        btn_label = f"⬇️ Download {os.path.basename(clean_filename)}"
                        st.download_button(
                            label=btn_label,
                            data=btn_data,
                            file_name=os.path.basename(clean_filename),
                            mime=mime,
                            key=f"dl_auto_{clean_filename.replace('/', '_')}_{idx_msg}"
                        )
                    except Exception:
                        pass

# Render approval controls if the thread is interrupted
if is_interrupted and pending_tool_calls:
    st.markdown("<h3 style='font-family: Outfit, sans-serif; color: var(--text-color); margin-top: 1.5rem;'>⚠️ Action Approval Required</h3>", unsafe_allow_html=True)
    st.info("The agent is waiting for permission to run the following tool(s). Review and choose Approve, Reject, or Edit.")
    
    for i, tc in enumerate(pending_tool_calls):
        tc_id = tc.get("id")
        tc_name = tc.get("name")
        tc_args = tc.get("args", {})
        args_str = json.dumps(tc_args, indent=2)
        
        # Initialize per-tool edit session state on first render
        editing_key = f"editing_{tc_id}"
        edited_json_key = f"edited_json_{tc_id}"
        if editing_key not in st.session_state:
            st.session_state[editing_key] = False
        if edited_json_key not in st.session_state:
            st.session_state[edited_json_key] = args_str
        
        is_editing = st.session_state[editing_key]
        
        with st.container(border=True):
            st.markdown(f"**Tool {i+1}:** `{tc_name}` (ID: `{tc_id}`)")
            
            if not is_editing:
                # --- DEFAULT MODE: Read-only args display + Approve / Reject / Edit ---
                st.code(args_str, language="json")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("✅ Approve", key=f"approve_{tc_id}", type="primary", width="stretch"):
                        # Clean up edit state for this tool before dispatching
                        st.session_state.pop(editing_key, None)
                        st.session_state.pop(edited_json_key, None)
                        st.session_state.resume_action = {
                            "action": "approve",
                            "tool_call_id": tc_id
                        }
                        st.rerun()
                with col2:
                    if st.button("❌ Reject", key=f"reject_{tc_id}", type="secondary", width="stretch"):
                        st.session_state.pop(editing_key, None)
                        st.session_state.pop(edited_json_key, None)
                        st.session_state.resume_action = {
                            "action": "reject",
                            "tool_call_id": tc_id
                        }
                        st.rerun()
                with col3:
                    if st.button("✏️ Edit", key=f"edit_enter_{tc_id}", type="secondary", width="stretch"):
                        st.session_state[editing_key] = True
                        # Seed the editable JSON from the original args
                        st.session_state[edited_json_key] = args_str
                        st.rerun()
            else:
                # --- EDIT MODE: Editable text_area + Save & Run / Cancel ---
                st.markdown(
                    "<div style='padding: 0.5rem 0.8rem; background: rgba(234, 179, 8, 0.15); border-left: 4px solid #eab308; "
                    "border-radius: 6px; margin-bottom: 0.6rem; font-size: 0.9rem; color: var(--text-color);'>"
                    "✏️ <strong>Edit Mode</strong> — Modify the JSON arguments below, then click <strong>Save & Run</strong> to execute with your changes."
                    "</div>",
                    unsafe_allow_html=True
                )
                
                # on_change callback persists edits into session state on every keystroke
                def _sync_edited_json(key_edited_json=edited_json_key, key_widget=f"args_edit_{tc_id}"):
                    st.session_state[key_edited_json] = st.session_state[key_widget]
                
                st.text_area(
                    "Edit Arguments (JSON)",
                    value=st.session_state[edited_json_key],
                    key=f"args_edit_{tc_id}",
                    height=200,
                    on_change=_sync_edited_json
                )
                
                col_save, col_cancel = st.columns(2)
                with col_save:
                    if st.button("💾 Save & Run", key=f"save_run_{tc_id}", type="primary", width="stretch"):
                        raw_json = st.session_state.get(edited_json_key, args_str)
                        try:
                            edited_args = json.loads(raw_json)
                            # Clean up edit state
                            st.session_state.pop(editing_key, None)
                            st.session_state.pop(edited_json_key, None)
                            st.session_state.resume_action = {
                                "action": "edit",
                                "tool_call_id": tc_id,
                                "edited_args": edited_args
                            }
                            st.rerun()
                        except json.JSONDecodeError as err:
                            st.error(f"⚠️ Invalid JSON — please fix the syntax before saving: {err}")
                with col_cancel:
                    if st.button("↩️ Cancel Edit", key=f"cancel_edit_{tc_id}", type="secondary", width="stretch"):
                        st.session_state[editing_key] = False
                        st.session_state[edited_json_key] = args_str  # Reset to original
                        st.rerun()
# Render per-step decision form and progress stepper
pending_state = None
state_file = None

PIPELINE_STEPS_DISPLAY = [
    ("profile", "Profile"),
    ("clean", "Clean"),
    ("outliers", "Outliers"),
    ("pca", "PCA"),
    ("anomaly", "Anomaly"),
    ("baseline", "Baseline"),
    ("complete", "Complete")
]

if parsed_messages:
    # Combine all message text in this thread to see what datasets are referenced
    history_text = " ".join(msg["content"] for msg in parsed_messages if msg.get("content")).lower()
    
    # Scan workspace for state files for the current active thread
    state_suffix = f"_state_{st.session_state.current_thread}.json"
    for f_name in os.listdir(WORKSPACE_DIR):
        if f_name.endswith(state_suffix):
            dataset_key = f_name.replace(state_suffix, "").lower()
            clean_dataset_key = re.sub(r'[^a-z0-9]', '', dataset_key)
            clean_history_text = re.sub(r'[^a-z0-9]', '', history_text)
            if clean_dataset_key in clean_history_text:
                possible_path = os.path.join(WORKSPACE_DIR, f_name)
                try:
                    with open(possible_path, "r", encoding="utf-8") as f:
                        st_data = json.load(f)
                    if st_data.get("awaiting_step") and st_data.get("pending_decisions"):
                        pending_state = st_data
                        state_file = possible_path
                        break
                except Exception:
                    pass

# Also show progress stepper for any active pipeline (even if not paused)
active_pipeline_state = None
if not pending_state and parsed_messages:
    history_text = " ".join(msg["content"] for msg in parsed_messages if msg.get("content")).lower()
    state_suffix = f"_state_{st.session_state.current_thread}.json"
    for f_name in os.listdir(WORKSPACE_DIR):
        if f_name.endswith(state_suffix):
            dataset_key = f_name.replace(state_suffix, "").lower()
            if dataset_key in history_text:
                possible_path = os.path.join(WORKSPACE_DIR, f_name)
                try:
                    with open(possible_path, "r", encoding="utf-8") as f:
                        st_data = json.load(f)
                    if st_data.get("completed_steps"):
                        active_pipeline_state = st_data
                        break
                except Exception:
                    pass

# Render progress stepper if we have any pipeline state
display_state = pending_state or active_pipeline_state
if display_state and not is_interrupted:
    completed = display_state.get("completed_steps", [])
    current_step = display_state.get("current_step", "profile")
    awaiting = display_state.get("awaiting_step")
    
    # Build progress bar HTML
    step_items = []
    for step_key, step_label in PIPELINE_STEPS_DISPLAY:
        if step_key in completed or (step_key == "complete" and "anomaly" in completed):
            step_items.append(f"<span style='color: #22c55e; font-weight: 600;'>✅ {step_label}</span>")
        elif step_key == awaiting or (step_key == current_step and awaiting):
            step_items.append(f"<span style='color: #f59e0b; font-weight: 600;'>⏳ {step_label}</span>")
        elif step_key == current_step:
            step_items.append(f"<span style='color: #818cf8; font-weight: 600;'>▶ {step_label}</span>")
        else:
            step_items.append(f"<span style='color: rgba(255,255,255,0.35);'>○ {step_label}</span>")
    
    progress_html = " → ".join(step_items)
    st.markdown(
        f"<div style='background: rgba(30, 27, 75, 0.3); border: 1px solid rgba(255,255,255,0.08); "
        f"border-radius: 10px; padding: 12px 18px; margin-top: 1rem; font-size: 0.9rem;'>"
        f"<strong style='font-family: Outfit, sans-serif; color: rgba(255,255,255,0.7);'>Pipeline Progress:</strong> "
        f"{progress_html}</div>",
        unsafe_allow_html=True
    )

# Render per-step decision form if pipeline is paused
if pending_state and not is_interrupted:
    awaiting_step = pending_state.get("awaiting_step", "")
    step_display_map = {"clean": "Data Cleaning", "pca": "PCA", "anomaly": "Anomaly Detection", "baseline": "Baseline Modeling"}
    step_display = step_display_map.get(awaiting_step, awaiting_step.title())
    
    st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"<h3 style='font-family: Outfit, sans-serif; margin:0 0 10px 0;'>⚙️ {step_display} — Configuration</h3>",
            unsafe_allow_html=True
        )
        st.info(f"The pipeline has auto-advanced to the **{step_display}** step and needs your input on the following parameters.")
        
        with st.form(f"step_config_form_{awaiting_step}"):
            decisions = {}
            decision_modes = {}
            
            for q in pending_state["pending_decisions"]:
                key = q["key"]
                question = q["question"]
                options = q["options"]
                default_val = q["default"]
                
                st.markdown(f"**{question}**")
                col_mode, col_val = st.columns([1, 2])
                
                with col_mode:
                    mode = st.selectbox(
                        "Decision Mode",
                        options=["manual", "delegate"],
                        format_func=lambda x: "🟢 Decide myself" if x == "manual" else "🔵 Let LLM decide",
                        key=f"mode_{key}",
                    )
                    decision_modes[key] = mode
                    
                with col_val:
                    if key == "impute_strategy":
                        val = st.selectbox(
                            "Imputation Strategy",
                            options=options,
                            index=options.index(default_val) if default_val in options else 0,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help=f"Default: {default_val}"
                        )
                    elif key == "cols_to_drop":
                        val = st.multiselect(
                            "Select columns to drop",
                            options=options,
                            default=[c for c in default_val if c in options],
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help=f"Default: columns with >80% nulls or single unique value"
                        )
                    elif key == "n_components":
                        val = st.slider(
                            "Number of PCA Components",
                            min_value=min(options) if options else 1,
                            max_value=max(options) if options else 10,
                            value=default_val,
                            step=1,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help=f"Default: {default_val}"
                        )
                    elif key == "n_clusters":
                        val = st.slider(
                            "Number of KMeans Clusters",
                            min_value=min(options) if options else 2,
                            max_value=max(options) if options else 10,
                            value=default_val,
                            step=1,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help=f"Default: {default_val}"
                        )
                    elif key == "collinear_cols_to_drop":
                        val = st.multiselect(
                            "Select collinear columns to drop",
                            options=options,
                            default=default_val,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help="Features highly correlated with others"
                        )
                    elif key == "outlier_remediation_strategy":
                        val = st.selectbox(
                            "Outlier Remediation Strategy",
                            options=options,
                            index=options.index(default_val) if default_val in options else 0,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help=f"Default: {default_val}"
                        )
                    elif key == "target_variable":
                        val = st.selectbox(
                            "Select Target Column for Modeling",
                            options=options,
                            index=options.index(default_val) if default_val in options else 0,
                            key=f"val_{key}",
                            disabled=(mode == "delegate"),
                            help="Fitted model target (classification/regression)"
                        )
                    else:
                        val = default_val
                        
                    decisions[key] = val
                    
            st.markdown("<hr style='margin: 10px 0; border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
            
            col_submit, col_auto = st.columns(2)
            with col_submit:
                submitted_step = st.form_submit_button("▶️ Continue Pipeline", width="stretch")
            with col_auto:
                submitted_auto = st.form_submit_button("🟣 Give All Control to LLM", width="stretch")
            
            if submitted_step or submitted_auto:
                try:
                    with open(state_file, "r", encoding="utf-8") as f:
                        cur_state = json.load(f)
                    
                    if submitted_auto:
                        cur_state["control_mode"] = "autonomous"
                    
                    cur_state["decisions"] = {**cur_state.get("decisions", {}), **decisions}
                    cur_state["decision_modes"] = decision_modes
                    cur_state["awaiting_step"] = None
                    cur_state["pending_decisions"] = []
                    
                    with open(state_file, "w", encoding="utf-8") as f:
                        json.dump(cur_state, f, indent=2)
                        
                    if submitted_auto:
                        st.session_state.active_query = "Please call analyze_csv_dataset tool with action='continue' and custom_parameters='{\"control_mode\": \"autonomous\"}' to resume the pipeline."
                    else:
                        st.session_state.active_query = "Please call analyze_csv_dataset tool with action='continue' to resume the pipeline."
                    st.rerun()
                except Exception as err:
                    st.error(f"Error saving decisions: {err}")
    
    # 🔄 Re-run with Custom Parameters expander (shown when complete)
    if display_state and display_state.get("current_step") == "complete" and not is_interrupted:
        with st.expander("🔄 Re-run with Custom Parameters", expanded=False):
            decisions_config = display_state.get("decisions", {})
            cols = list(display_state.get("columns", {}).keys())
            base_name_str = display_state.get("base_name", re.sub(r'[^a-zA-Z0-9_\-]', '_', os.path.splitext(os.path.basename(display_state["csv_path"]))[0]) if "csv_path" in display_state else "dataset")
            
            with st.form("rerun_custom_params_form"):
                st.markdown("**Data Cleaning Settings**")
                col_mode_imp, col_val_imp = st.columns([1, 2])
                with col_mode_imp:
                    mode_imp = st.selectbox("Imputation Mode", options=["manual", "delegate"], index=0, key="rerun_mode_impute_strategy")
                with col_val_imp:
                    default_imp = decisions_config.get("impute_strategy", "median")
                    val_imp = st.selectbox("Impute Strategy", options=["median", "mean", "zero"], index=["median", "mean", "zero"].index(default_imp) if default_imp in ["median", "mean", "zero"] else 0, key="rerun_val_impute_strategy", disabled=(mode_imp == "delegate"))
                    
                col_mode_drop, col_val_drop = st.columns([1, 2])
                with col_mode_drop:
                    mode_drop = st.selectbox("Drop Mode", options=["manual", "delegate"], index=0, key="rerun_mode_cols_to_drop")
                with col_val_drop:
                    default_drop = decisions_config.get("cols_to_drop", [])
                    val_drop = st.multiselect("Select columns to drop", options=cols, default=[c for c in default_drop if c in cols], key="rerun_val_cols_to_drop", disabled=(mode_drop == "delegate"))

                st.markdown("**PCA Settings**")
                col_mode_pca, col_val_pca = st.columns([1, 2])
                with col_mode_pca:
                    mode_pca = st.selectbox("PCA Mode", options=["manual", "delegate"], index=0, key="rerun_mode_n_components")
                with col_val_pca:
                    default_pca = decisions_config.get("n_components", 3)
                    val_pca = st.slider("PCA Components", min_value=1, max_value=max(10, len(cols)), value=int(default_pca) if isinstance(default_pca, (int, float)) else 3, step=1, key="rerun_val_n_components", disabled=(mode_pca == "delegate"))

                st.markdown("**Anomaly Detection Settings**")
                col_mode_anom, col_val_anom = st.columns([1, 2])
                with col_mode_anom:
                    mode_anom = st.selectbox("Anomaly Mode", options=["manual", "delegate"], index=0, key="rerun_mode_n_clusters")
                with col_val_anom:
                    default_anom = decisions_config.get("n_clusters", 3)
                    val_anom = st.slider("KMeans Clusters", min_value=2, max_value=10, value=int(default_anom) if isinstance(default_anom, (int, float)) else 3, step=1, key="rerun_val_n_clusters", disabled=(mode_anom == "delegate"))

                st.markdown("**Predictive Baseline Settings**")
                col_mode_target, col_val_target = st.columns([1, 2])
                with col_mode_target:
                    mode_target = st.selectbox("Target Mode", options=["manual", "delegate"], index=0, key="rerun_mode_target_variable")
                with col_val_target:
                    default_target = decisions_config.get("target_variable", "None")
                    target_options = ["None"] + cols
                    val_target = st.selectbox("Select Target Variable", options=target_options, index=target_options.index(default_target) if default_target in target_options else 0, key="rerun_val_target_variable", disabled=(mode_target == "delegate"))

                submitted_rerun = st.form_submit_button("🔄 Re-run Analysis Pipeline", width="stretch")
                if submitted_rerun:
                    try:
                        state_file_path = os.path.join(WORKSPACE_DIR, f"{base_name_str}_state_{st.session_state.current_thread}.json")
                        with open(state_file_path, "r", encoding="utf-8") as f:
                            cur_state = json.load(f)
                        
                        cur_state["completed_steps"] = ["profile"]
                        cur_state["history"] = ["profile"]
                        cur_state["current_step"] = "clean"
                        cur_state["awaiting_step"] = None
                        cur_state["pending_decisions"] = []
                        cur_state["clean_run_count"] = 0
                        cur_state["decisions"] = {
                            "impute_strategy": val_imp,
                            "cols_to_drop": val_drop,
                            "n_components": val_pca,
                            "n_clusters": val_anom,
                            "target_variable": val_target
                        }
                        cur_state["decision_modes"] = {
                            "impute_strategy": mode_imp,
                            "cols_to_drop": mode_drop,
                            "n_components": mode_pca,
                            "n_clusters": mode_anom,
                            "target_variable": mode_target
                        }
                        
                        report_file = os.path.join(WORKSPACE_DIR, f"{base_name_str}_analysis_report_{st.session_state.current_thread}.md")
                        if os.path.exists(report_file):
                            try:
                                os.remove(report_file)
                            except Exception:
                                pass
                                
                        with open(state_file_path, "w", encoding="utf-8") as f:
                            json.dump(cur_state, f, indent=2)
                            
                        st.session_state.active_query = "Please call analyze_csv_dataset tool with action='continue' to re-run the pipeline."
                        st.rerun()
                    except Exception as err:
                        st.error(f"Error during re-run configuration: {err}")

    # Decision log expander
    decision_log = display_state.get("decision_log", []) if display_state else []
    if decision_log:
        with st.expander("📜 Decision History", expanded=False):
            for entry in decision_log:
                if isinstance(entry, dict):
                    step = entry.get("step", "?")
                    param = entry.get("param", "?")
                    answer = entry.get("answer", "?")
                    by = entry.get("decided_by", "?")
                    icon_map = {"user": "👤", "llm": "🤖", "default": "📋"}
                    icon = icon_map.get(by, "📋")
                    st.markdown(f"- **[{step.title()}]** `{param}` → `{answer}` {icon} _{by.title()}_")
                else:
                    st.markdown(f"- {entry}")


# Chat Input & Runner
user_query = st.chat_input("Ask a question, run web search, or perform calculations...", disabled=is_interrupted)

if user_query:
    st.session_state.active_query = user_query
    st.rerun()

# Pop execution state variables
active_query = st.session_state.pop("active_query", None)
resume_action = st.session_state.pop("resume_action", None)

if active_query or resume_action:
    # Display user's question immediately
    if active_query:
        with st.chat_message("user"):
            st.markdown(active_query)
        
    with st.chat_message("assistant"):
        # Collapsible live runner status
        status_placeholder = st.status("🔍 Researcher analyzing input...", expanded=True)
        response_placeholder = st.empty()
        final_response = ""
        status_collapsed = False
        
        needs_rerun = False
        approval_paused = False
        
        try:
            if resume_action:
                status_placeholder.update(label=f"🔄 Resuming execution with {resume_action['action'].upper()} decision...", state="running", expanded=True)
                chat_url = f"{BACKEND_URL}/api/chat/approve"
                chat_payload = {
                    "thread_id": st.session_state.current_thread,
                    "action": resume_action["action"],
                    "tool_call_id": resume_action["tool_call_id"],
                    "edited_args": resume_action.get("edited_args"),
                    "strict_approval": st.session_state.strict_approval
                }
            else:
                chat_url = f"{BACKEND_URL}/api/chat"
                chat_payload = {
                    "message": active_query,
                    "thread_id": st.session_state.current_thread,
                    "strict_approval": st.session_state.strict_approval
                }
            
            response = requests.post(chat_url, json=chat_payload, stream=True)
            
            if response.status_code == 200:
                current_event = None
                
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    
                    if line.startswith("event: "):
                        current_event = line[len("event: "):].strip()
                    elif line.startswith("data: "):
                        data_str = line[len("data: "):].strip()
                        data = json.loads(data_str)
                        
                        if current_event == "token":
                            if not status_collapsed:
                                status_placeholder.update(label="✨ Analysis complete! Compiling response...", state="complete", expanded=False)
                                status_collapsed = True
                            token_val = data.get("content", "")
                            if isinstance(token_val, list):
                                token_str = "".join(item.get("text", str(item)) if isinstance(item, dict) else str(item) for item in token_val)
                            elif not isinstance(token_val, str):
                                token_str = str(token_val if token_val is not None else "")
                            else:
                                token_str = token_val
                            final_response += token_str
                            response_placeholder.markdown(final_response)
                            
                        elif current_event == "tool_call":
                            tool_calls = data.get("tool_calls", [])
                            for tc in tool_calls:
                                formatted_args = format_tool_args(tc.get("args", ""))
                                trace_html = (
                                    f"<div class='status-trace'>"
                                    f"<span style='font-size:1.05em;'>⚙️</span> <strong>Researcher</strong> triggered tool call <code>{tc['name']}</code><br>"
                                    f"<span class='status-label'>Arguments</span><br>"
                                    f"<pre class='tool-output-pre'>{formatted_args}</pre></div>"
                                )
                                status_placeholder.markdown(trace_html, unsafe_allow_html=True)
                                
                        elif current_event == "tool_result":
                            name = data.get("name", "")
                            content = data.get("content", "")
                            formatted_output = format_tool_output(content)
                            is_error = formatted_output.lower().startswith("error") or "error:" in formatted_output.lower()[:50] or "no results found" in formatted_output.lower()[:60]
                            trace_class = "status-tool-error" if is_error else "status-tool-success"
                            status_icon = "❌" if is_error else "✅"
                            trace_html = (
                                f"<div class='{trace_class}'>"
                                f"<span style='font-size:1.05em;'>{status_icon}</span> <strong>Tool</strong> <code>{name}</code> <strong>output context:</strong><br>"
                                f"<pre class='tool-output-pre'>{formatted_output}</pre></div>"
                            )
                            status_placeholder.markdown(trace_html, unsafe_allow_html=True)
                            
                        elif current_event == "status_note":
                            note = data.get("content", "")
                            trace_html = f"<div class='status-notes'><span style='font-size:1.05em;'>🔍</span> <strong>Status:</strong> {note}</div>"
                            status_placeholder.markdown(trace_html, unsafe_allow_html=True)
                            
                        elif current_event == "approval_required":
                            approval_paused = True
                            status_placeholder.update(label="⚠️ Action Approval Required", state="complete", expanded=True)
                            break
                            
                        elif current_event == "error":
                            detail = data.get("detail", "Unknown error")
                            st.error(f"Error: {detail}")
                            
                        elif current_event == "done":
                            break
                
                # Close the HTTP response cleanly
                response.close()
                
                if approval_paused:
                    needs_rerun = True
                else:
                    status_placeholder.update(label="✨ Analysis complete! Response compiled.", state="complete", expanded=False)
                    needs_rerun = True
            else:
                status_placeholder.update(label="❌ Backend invocation failed", state="error", expanded=True)
                st.error(f"Backend Server Error: {response.json().get('detail', 'Unknown error')}")
                
        except Exception as e:
            status_placeholder.update(label="❌ Connection failed", state="error", expanded=True)
            st.error(f"Connection Error: {e}")
    
    # CRITICAL: st.rerun() MUST be called OUTSIDE the try/except block.
    # Streamlit's st.rerun() raises RerunException (a BaseException subclass)
    # which gets caught by "except Exception" in some Streamlit versions,
    # preventing the rerun from happening.
    if needs_rerun:
        st.rerun()
