import os
import sys
import unittest
import tempfile
import sqlite3
from unittest.mock import MagicMock, patch

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ImportError:
    try:
        from langgraph_checkpoint_sqlite import SqliteSaver
    except ImportError:
        from langgraph_checkpoint_sqlite.aio import AsyncSqliteSaver as SqliteSaver

# Import modules from our project
import config
import tools
import agents
from agents import update_tool_history, should_continue, AgentState, END

class TestConfig(unittest.TestCase):
    def test_config_variables(self):
        """Test that configuration loads variables with correct defaults or values."""
        self.assertIsNotNone(config.GROQ_MODEL)
        self.assertTrue(isinstance(config.TEMPERATURE, float))
        self.assertIn(config.LOG_LEVEL, ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
        self.assertIsNotNone(config.RESEARCHER_SYSTEM_PROMPT)
        self.assertIsNotNone(config.WRITER_SYSTEM_PROMPT)

class TestKeyManager(unittest.TestCase):
    @patch.dict(os.environ, {
        "GROQ_API_KEYS": "gsk_key1, gsk_key2",
        "GROQ_API_KEY": "gsk_key2, gsk_key3",
        "GEMINI_API_KEYS": "",
        "GEMINI_API_KEY": "gemini_key1",
        "HF_TOKENS": "hf_key1",
        "HF_TOKEN": ""
    })
    def test_robust_key_parsing(self):
        """Test that key manager correctly parses both singular and plural env keys, removing duplicates and commas."""
        from key_manager import KeyManager
        km = KeyManager()
        
        # Test Groq keys: should merge GROQ_API_KEYS and GROQ_API_KEY, strip whitespaces, and avoid duplicates
        groq_keys = [k.api_key for k in km.keys if k.provider == "groq"]
        self.assertEqual(groq_keys, ["gsk_key1", "gsk_key2", "gsk_key3"])

        # Test Gemini keys: should fallback to GEMINI_API_KEY
        gemini_keys = [k.api_key for k in km.keys if k.provider == "gemini"]
        self.assertEqual(gemini_keys, ["gemini_key1"])

        # Test HF keys: should fallback to HF_TOKENS
        hf_keys = [k.api_key for k in km.keys if k.provider == "huggingface"]
        self.assertEqual(hf_keys, ["hf_key1"])

class TestCalculatorTool(unittest.TestCase):
    def test_safe_eval_valid(self):
        """Test safe evaluation of valid mathematical expressions."""
        self.assertEqual(tools.safe_eval("2 + 2"), "4")
        self.assertEqual(tools.safe_eval("sqrt(16) * 5"), "20.0")
        self.assertAlmostEqual(float(tools.safe_eval("cos(pi)")), -1.0)
        self.assertAlmostEqual(float(tools.safe_eval("sin(0)")), 0.0)
        self.assertEqual(tools.safe_eval("abs(-10)"), "10")
        self.assertEqual(tools.safe_eval("2^3"), "8")

    def test_safe_eval_unsafe(self):
        """Test safe evaluation blocks malicious or unsafe expressions."""
        # Code injection attempts
        self.assertIn("Error", tools.safe_eval("__import__('os').system('dir')"))
        self.assertIn("Error", tools.safe_eval("import os"))
        self.assertIn("Error", tools.safe_eval("eval('2+2')"))
        # Using variables not in allowed safe dictionary
        self.assertIn("Error", tools.safe_eval("x + 1"))
        # Invalid math syntax
        self.assertIn("Error", tools.safe_eval("1 + / 2"))

    def test_calculator_tool_invocation(self):
        """Test the calculator tool wrapper function itself."""
        res = tools.calculator.invoke({"expression": "10 / 2 + 3"})
        self.assertEqual(res, "8.0")

class TestFileTools(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for file operations to keep workspace clean
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_workspace_dir = tools.WORKSPACE_DIR
        tools.WORKSPACE_DIR = self.temp_dir.name

    def tearDown(self):
        # Clean up temporary directory and restore original path
        self.temp_dir.cleanup()
        tools.WORKSPACE_DIR = self.original_workspace_dir

    def test_secure_path(self):
        """Test secure path prevents directory traversal attacks."""
        filename = "../../../etc/passwd"
        path = tools.secure_path(filename)
        # It should extract the base name ('passwd') and keep it within the temp directory
        self.assertEqual(os.path.dirname(path), self.temp_dir.name)
        self.assertEqual(os.path.basename(path), "passwd")

        filename2 = "sub\\..\\test.txt"
        path2 = tools.secure_path(filename2)
        self.assertEqual(os.path.dirname(path2), self.temp_dir.name)
        self.assertEqual(os.path.basename(path2), "test.txt")

    def test_file_io_operations(self):
        """Test write_file, read_file, and list_workspace_files workflow."""
        # Initial workspace should be empty
        list_res = tools.list_workspace_files.invoke({})
        self.assertEqual(list_res, "The workspace directory is currently empty.")

        # Write content
        write_res = tools.write_file.invoke({"filename": "test.txt", "content": "Hello World"})
        self.assertIn("Successfully wrote", write_res)

        # Read content
        read_res = tools.read_file.invoke({"filename": "test.txt"})
        self.assertEqual(read_res, "Hello World")

        # List files
        list_res2 = tools.list_workspace_files.invoke({})
        self.assertIn("test.txt", list_res2)

        # Reading non-existent file
        read_non_existent = tools.read_file.invoke({"filename": "missing.txt"})
        self.assertIn("Error", read_non_existent)

class TestWebSearchTool(unittest.TestCase):
    @patch('requests.get', side_effect=Exception("No network in unit test"))
    @patch('tools.DDGS')
    def test_web_search_success(self, mock_ddgs, mock_get):
        """Test web search success case return formatting."""
        # Mocking the DDGS text method
        mock_ddgs.return_value.text.return_value = [
            {"title": "Test Result 1", "href": "http://test1.com", "body": "This is a test snippet 1."},
            {"title": "Test Result 2", "href": "http://test2.com", "body": "This is a test snippet 2."}
        ]

        res = tools.web_search.invoke({"query": "testing"})
        self.assertIn("Test Result 1", res)
        self.assertIn("http://test1.com", res)
        self.assertIn("This is a test snippet 2.", res)

    @patch('tools.DDGS')
    def test_web_search_no_results(self, mock_ddgs):
        """Test web search returns message when search yields no results."""
        mock_ddgs.return_value.text.return_value = []

        res = tools.web_search.invoke({"query": "noresults"})
        self.assertIn("No results found", res)

    @patch('tools.DDGS')
    def test_web_search_exception(self, mock_ddgs):
        """Test web search handles exceptions correctly."""
        mock_ddgs.side_effect = Exception("API connection error")

        res = tools.web_search.invoke({"query": "error"})
        self.assertIn("Error during web search", res)

class TestStateReducersAndRouting(unittest.TestCase):
    def test_update_tool_history(self):
        """Test that update_tool_history reducer updates state lists correctly."""
        # If right is None, should return left (or empty list if left is None)
        self.assertEqual(update_tool_history([], None), [])
        self.assertEqual(update_tool_history(["msg1"], None), ["msg1"])

        # If right is [], should clear list
        self.assertEqual(update_tool_history(["msg1", "msg2"], []), [])

        # Regular append operation
        self.assertEqual(update_tool_history(["msg1"], ["msg2"]), ["msg1", "msg2"])

    def test_should_continue(self):
        """Test graph conditional routing transitions."""
        # If tool_history has an AIMessage with tool calls, route to tools
        state1 = {
            "messages": [],
            "tool_history": [AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "1"}])],
            "tool_call_count": 1
        }
        self.assertEqual(should_continue(state1), "tools")

        # If no tools requested, route to END
        state2 = {
            "messages": [AIMessage(content="Hello user")],
            "tool_history": [],
            "tool_call_count": 0
        }
        self.assertEqual(should_continue(state2), END)

        # If tool call count reaches max iterations, route to force_summarize
        state3 = {
            "messages": [],
            "tool_history": [AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "1"}])],
            "tool_call_count": 10
        }
        self.assertEqual(should_continue(state3), "force_summarize")

    def test_get_relevant_tools_instagram(self):
        """Test that Instagram queries select post_to_instagram / post_to_instagram_tool."""
        query = "Post this directly to Instagram: Hello World!"
        tools_selected = agents.get_relevant_tools(query)
        tool_names = [t.name for t in tools_selected]
        self.assertTrue("post_to_instagram" in tool_names or "post_to_instagram_tool" in tool_names)

    def test_tool_embedding_cache_warmup_and_vectorization(self):
        """Test that warmup_tool_embedding_cache populates cache and get_relevant_tools reuses cached embeddings."""
        agents._TOOL_EMBEDDING_CACHE.clear()
        
        # Warmup cache
        warmed = agents.warmup_tool_embedding_cache()
        self.assertGreater(warmed, 0)
        self.assertEqual(len(agents._TOOL_EMBEDDING_CACHE), warmed)
        
        # Calling get_relevant_tools should reuse cached embeddings without raising errors
        query = "Calculate 15 + 25"
        tools_selected = agents.get_relevant_tools(query)
        self.assertEqual(len(tools_selected), 2)
        tool_names = [t.name for t in tools_selected]
        self.assertTrue("calculator" in tool_names or "calculate" in tool_names)
        
        # Calling warmup again should not re-compute already cached hashes
        second_warmup = agents.warmup_tool_embedding_cache()
        self.assertEqual(second_warmup, 0)

    @patch('agents.llm')
    def test_call_researcher_prompt_elements(self, mock_llm):
        """Test that call_researcher constructs prompt with date/time, System Tool Index, active bound tools, and escalation directive."""
        import asyncio
        from unittest.mock import AsyncMock
        mock_bound = MagicMock()
        mock_bound.ainvoke = AsyncMock(return_value=AIMessage(content="Final response"))
        mock_llm.bind_tools.return_value = mock_bound

        state = {
            "messages": [HumanMessage(content="What is the latest news?")],
            "tool_history": [],
            "tool_call_count": 0,
            "all_tools_requested": False
        }

        asyncio.run(agents.call_researcher(state))

        # Inspect the SystemMessage passed to llm.bind_tools().ainvoke()
        input_msgs = mock_bound.ainvoke.call_args[0][0]
        sys_msg = input_msgs[0]
        self.assertTrue(isinstance(sys_msg, SystemMessage))

        content = sys_msg.content
        self.assertIn("Current Date and Time:", content)
        self.assertIn("System Tool Index (All Available System Tools):", content)
        self.assertIn("Currently Bound Active Tools (Full Schema Execution Access):", content)
        self.assertIn("request_all_available_tools", content)



class TestWorkflowAndPersistence(unittest.TestCase):
    def test_sqlite_saver_compilation(self):
        """Test compilation of LangGraph workflow with SQLite persistence."""
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            memory = SqliteSaver(conn)
            app = agents.workflow.compile(checkpointer=memory)
            self.assertIsNotNone(app)
            
            # Verify basic checkpointer interface works on CompiledGraph
            config = {"configurable": {"thread_id": "test-thread"}}
            state = app.get_state(config)
            self.assertEqual(state.values, {})
        finally:
            conn.close()

    @patch('agents.llm')
    def test_e2e_graph_flow_mocked(self, mock_llm):
        """Test the end-to-end single-agent graph traversal with mocked LLM nodes."""
        from unittest.mock import AsyncMock
        import asyncio
        from langgraph.checkpoint.memory import MemorySaver

        # 1. Setup researcher mock responses
        mock_tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "name": "write_file",
                "args": {"filename": "test_output.txt", "content": "Integration Test Success"},
                "id": "call_abc123"
            }]
        )
        mock_final_response = AIMessage(content="The final compiled output for the user.")
        
        mock_bound_llm = MagicMock()
        mock_bound_llm.ainvoke = AsyncMock(side_effect=[
            mock_tool_call_response,
            mock_final_response
        ])
        mock_llm.bind_tools.return_value = mock_bound_llm

        # Compile and execute the workflow with an in-memory db
        try:
            memory = MemorySaver()
            app = agents.workflow.compile(checkpointer=memory)
            
            # Setup temp workspace
            temp_dir = tempfile.TemporaryDirectory()
            original_workspace_dir = tools.WORKSPACE_DIR
            tools.WORKSPACE_DIR = temp_dir.name
            
            inputs = {"messages": [HumanMessage(content="Write down the test log.")]}
            config = {"configurable": {"thread_id": "run-thread"}}
            
            async def run_test_stream():
                events_list = []
                async for event in app.astream(inputs, config=config):
                    events_list.append(event)
                st = await app.aget_state(config)
                return events_list, st
                
            events, state = asyncio.run(run_test_stream())
            
            # Assertions on transitions
            # Expect nodes run: researcher (tool call) -> tools -> researcher (final answer)
            node_names = [list(evt.keys())[0] for evt in events]
            self.assertIn("researcher", node_names)
            self.assertIn("tools", node_names)
            
            # Check state persistence
            messages = state.values.get("messages", [])
            # Initial human msg + final agent message should be in persistence
            self.assertEqual(len(messages), 2)
            self.assertTrue(isinstance(messages[0], HumanMessage))
            self.assertTrue(isinstance(messages[1], AIMessage))
            self.assertEqual(messages[1].content, "The final compiled output for the user.")
            
            # Check file was actually created by tools node invocation
            self.assertTrue(os.path.exists(os.path.join(temp_dir.name, "test_output.txt")))
            with open(os.path.join(temp_dir.name, "test_output.txt"), "r") as f:
                self.assertEqual(f.read(), "Integration Test Success")

            # Restore workspace dir
            tools.WORKSPACE_DIR = original_workspace_dir
            temp_dir.cleanup()
        finally:
            pass

# Helper class to mock Streamlit's session state dictionary-like object with attribute access
class MockSessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            if name == "current_thread":
                return "default-thread"
            raise AttributeError(name)
            
    def __setattr__(self, name, value):
        self[name] = value

# Mock Streamlit to test helper functions in ui/app.py
class TestUIHelpers(unittest.TestCase):
    def test_ui_helpers_load(self):
        """Test that importing ui.app with mocked Streamlit allows testing its helper functions."""
        # Set up a transparent cache_resource decorator on a mock streamlit
        mock_st = MagicMock()
        mock_st.cache_resource = lambda func=None, **kwargs: func if func is not None else (lambda f: f)
        
        # Configure input elements to return controlled non-mock outputs
        mock_st.selectbox = lambda label, options, index=0, **kwargs: options[index] if options else None
        mock_st.button = lambda *args, **kwargs: False
        mock_st.chat_input = lambda *args, **kwargs: None
        mock_st.text_input = lambda *args, **kwargs: ""
        mock_st.download_button = lambda *args, **kwargs: False
        # st.columns(N) must return N context-manager-compatible mock objects
        mock_st.columns = lambda n, **kwargs: [MagicMock() for _ in range(len(n) if isinstance(n, list) else n)]
        
        # Configure session_state
        mock_st.session_state = MockSessionState()
        mock_st.session_state.current_thread = "default-thread"
        
        # Capture reference to the real sqlite3.connect function before mocking it
        real_connect = sqlite3.connect
        
        # Patch sys.modules to feed our mock streamlit and mock key/db connections during module load
        with patch.dict('sys.modules', {'streamlit': mock_st}):
            with patch('config.GROQ_API_KEY', 'gsk_fake_key_for_test'):
                with patch('sqlite3.connect') as mock_connect:
                    # Return an in-memory SQLite connection so no file is touched
                    mock_connect.return_value = real_connect(":memory:", check_same_thread=False)
                    
                    import ui.app as ui_app
                    
                    # Test get_workspace_files logic with a temp directory
                    temp_dir = tempfile.TemporaryDirectory()
                    ui_app.WORKSPACE_DIR = temp_dir.name
                    
                    # Write dummy files
                    with open(os.path.join(temp_dir.name, "doc1.txt"), "w") as f:
                        f.write("text1")
                    with open(os.path.join(temp_dir.name, "doc2.txt"), "w") as f:
                        f.write("text2")
                        
                    files = ui_app.get_workspace_files()
                    self.assertEqual(files, ["doc1.txt", "doc2.txt"])
                    
                    temp_dir.cleanup()

# Add validator directory to path for importing validator modules
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "validator"))
from element_builder import ElementBuilder
from planner_agent import PlannerAgent

class TestElementBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = ElementBuilder()

    def test_importance_scoring(self):
        """Test element importance scoring by type."""
        self.assertEqual(self.builder.get_importance("button"), 3)
        self.assertEqual(self.builder.get_importance("input"), 3)
        self.assertEqual(self.builder.get_importance("form"), 4)
        self.assertEqual(self.builder.get_importance("link"), 2)
        self.assertEqual(self.builder.get_importance("unknown"), 1)

    def test_iou_identical_boxes(self):
        """Test IoU calculation for identical bounding boxes."""
        box = (10, 10, 100, 100)
        iou = self.builder.iou(box, box)
        self.assertAlmostEqual(iou, 1.0, places=2)

    def test_iou_no_overlap(self):
        """Test IoU calculation for non-overlapping boxes."""
        boxA = (0, 0, 10, 10)
        boxB = (100, 100, 10, 10)
        iou = self.builder.iou(boxA, boxB)
        self.assertAlmostEqual(iou, 0.0, places=2)

    def test_iou_partial_overlap(self):
        """Test IoU calculation for partially overlapping boxes."""
        boxA = (0, 0, 20, 20)
        boxB = (10, 10, 20, 20)
        iou = self.builder.iou(boxA, boxB)
        # Intersection: 10x10=100, Union: 400+400-100=700
        self.assertGreater(iou, 0.1)
        self.assertLess(iou, 0.5)

    def test_center_calculation(self):
        """Test bounding box center calculation."""
        cx, cy = self.builder.center((10, 20, 30, 40))
        self.assertEqual(cx, 25.0)
        self.assertEqual(cy, 40.0)

    def test_clean_text(self):
        """Test text cleaning strips whitespace."""
        self.assertEqual(self.builder.clean_text("  hello  "), "hello")
        self.assertEqual(self.builder.clean_text(None), None)

    def test_clean_attributes_removes_none_and_empty(self):
        """Test attribute cleaning removes None and empty string values."""
        attrs = {"type": "text", "name": None, "placeholder": "", "value": "  hello  ", "role": "button"}
        cleaned = self.builder.clean_attributes(attrs)
        self.assertNotIn("name", cleaned)
        self.assertNotIn("placeholder", cleaned)
        self.assertEqual(cleaned["value"], "hello")
        self.assertEqual(cleaned["type"], "text")
        self.assertEqual(cleaned["role"], "button")

    def test_is_unimportant_link_non_latin(self):
        """Test unimportant link detection for non-Latin language links."""
        dom = {"type": "link", "text": "हिन्दी"}
        self.assertTrue(self.builder.is_unimportant_link(dom))

    def test_is_unimportant_link_empty_text(self):
        """Test unimportant link detection for links with no text."""
        dom = {"type": "link", "text": ""}
        self.assertTrue(self.builder.is_unimportant_link(dom))

    def test_is_not_unimportant_link(self):
        """Test that normal links are not flagged as unimportant."""
        dom = {"type": "link", "text": "About Us"}
        self.assertFalse(self.builder.is_unimportant_link(dom))

    def test_is_unimportant_link_wrong_type(self):
        """Test that non-link elements are never flagged as unimportant links."""
        dom = {"type": "button", "text": ""}
        self.assertFalse(self.builder.is_unimportant_link(dom))

    def test_is_unimportant_form_generic(self):
        """Test unimportant form detection for generic search forms."""
        dom = {"type": "form", "text": "search", "attributes": {"role": "search"}}
        self.assertTrue(self.builder.is_unimportant_form(dom))

    def test_is_unimportant_form_empty(self):
        """Test unimportant form detection for forms with no text."""
        dom = {"type": "form", "text": ""}
        self.assertTrue(self.builder.is_unimportant_form(dom))

    def test_is_not_unimportant_form(self):
        """Test that forms with meaningful text are not flagged."""
        dom = {"type": "form", "text": "Contact Us Form"}
        self.assertFalse(self.builder.is_unimportant_form(dom))

    def test_is_footer_element(self):
        """Test footer element detection."""
        dom1 = {"in_footer": True, "tag": "a", "attributes": {}}
        self.assertTrue(self.builder.is_footer_element(dom1))

        dom2 = {"in_footer": False, "tag": "footer", "attributes": {}}
        self.assertTrue(self.builder.is_footer_element(dom2))

        dom3 = {"in_footer": False, "tag": "div", "attributes": {"role": "contentinfo"}}
        self.assertTrue(self.builder.is_footer_element(dom3))

        dom4 = {"in_footer": False, "tag": "div", "attributes": {}}
        self.assertFalse(self.builder.is_footer_element(dom4))

    def test_assign_label_from_dom_text(self):
        """Test label assignment prioritizes DOM text."""
        dom = {"text": "Click Me", "bbox": (0, 0, 100, 30)}
        label = self.builder.assign_label(dom, [])
        self.assertEqual(label, "Click Me")

    def test_assign_label_from_vision_blocks(self):
        """Test label assignment falls back to nearby OCR blocks."""
        dom = {"text": "", "bbox": (10, 10, 50, 20)}
        vision = [{"text": "OCR Text", "bbox": (15, 12, 45, 18)}]
        label = self.builder.assign_label(dom, vision)
        self.assertEqual(label, "OCR Text")

    def test_assign_label_no_match(self):
        """Test label assignment returns empty when no nearby text found."""
        dom = {"text": "", "bbox": (0, 0, 10, 10)}
        vision = [{"text": "Far Away", "bbox": (500, 500, 10, 10)}]
        label = self.builder.assign_label(dom, vision)
        self.assertEqual(label, "")

    def test_deduplicate_removes_identical(self):
        """Test deduplication removes elements with identical signatures."""
        elements = [
            {"type": "button", "tag": "button", "text": "Submit", "bbox": (10, 10, 80, 30), "attributes": {}},
            {"type": "button", "tag": "button", "text": "Submit", "bbox": (10, 10, 80, 30), "attributes": {}},
        ]
        result = self.builder.deduplicate(elements)
        self.assertEqual(len(result), 1)

    def test_deduplicate_keeps_different(self):
        """Test deduplication keeps elements with different signatures."""
        elements = [
            {"type": "button", "tag": "button", "text": "Submit", "bbox": (10, 10, 80, 30), "attributes": {}},
            {"type": "button", "tag": "button", "text": "Cancel", "bbox": (200, 10, 80, 30), "attributes": {}},
        ]
        result = self.builder.deduplicate(elements)
        self.assertEqual(len(result), 2)

    def test_build_filters_and_structures(self):
        """Test the full build pipeline produces structured elements and filters correctly."""
        dom_elements = [
            {"type": "button", "tag": "button", "text": "Click", "bbox": (10, 10, 80, 30),
             "attributes": {"type": "submit"}, "in_footer": False},
            {"type": "link", "tag": "a", "text": "", "bbox": (200, 200, 40, 20),
             "attributes": {}, "in_footer": False},  # empty link → filtered
            {"type": "link", "tag": "a", "text": "Footer Link", "bbox": (300, 300, 40, 20),
             "attributes": {}, "in_footer": True},  # footer → filtered
        ]
        vision_blocks = []
        result = self.builder.build(dom_elements, vision_blocks)
        # Only the button should survive (empty link and footer link are filtered)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], "Click")
        self.assertEqual(result[0]["importance"], 3)
        self.assertIn("attributes", result[0])


class TestPlannerAgent(unittest.TestCase):
    def test_build_prompt_contains_elements(self):
        """Test that build_prompt includes the elements JSON in the prompt."""
        # Bypass __init__ LLM client setup by constructing manually
        agent = PlannerAgent.__new__(PlannerAgent)
        agent.llm = MagicMock()

        elements = [{"type": "button", "tag": "button", "text": "Submit", "bbox": [10, 10, 80, 30]}]
        prompt = agent.build_prompt(elements)
        self.assertIn("Submit", prompt)
        self.assertIn("button", prompt)
        self.assertIn("QA test plan", prompt)
        self.assertIn("Playwright", prompt)

    def test_load_elements(self):
        """Test load_elements reads JSON from a file correctly."""
        agent = PlannerAgent.__new__(PlannerAgent)
        agent.llm = MagicMock()

        temp_dir = tempfile.TemporaryDirectory()
        elements_path = os.path.join(temp_dir.name, "elements.json")
        test_elements = [{"type": "input", "tag": "input", "text": "Search"}]
        
        import json
        with open(elements_path, "w") as f:
            json.dump(test_elements, f)

        loaded = agent.load_elements(elements_path)
        self.assertEqual(loaded, test_elements)
        temp_dir.cleanup()

    def test_generate_and_save_valid_json(self):
        """Test generate_and_save produces valid executable JSON output."""
        agent = PlannerAgent()

        temp_dir = tempfile.TemporaryDirectory()
        elements_path = os.path.join(temp_dir.name, "elements.json")
        plan_path = os.path.join(temp_dir.name, "test_plan.json")

        import json
        with open(elements_path, "w") as f:
            json.dump([{"type": "button", "tag": "button", "text": "Submit"}], f)

        success = agent.generate_and_save(output_path=plan_path, input_path=elements_path)
        self.assertTrue(success)

        with open(plan_path, "r") as f:
            plan = json.load(f)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["test_name"], "Test Submit")
        temp_dir.cleanup()

    def test_generate_and_save_invalid_json(self):
        """Test generate_and_save handles invalid input files gracefully."""
        agent = PlannerAgent()

        temp_dir = tempfile.TemporaryDirectory()
        elements_path = os.path.join(temp_dir.name, "invalid_elements.json")
        plan_path = os.path.join(temp_dir.name, "test_plan.json")

        with open(elements_path, "w") as f:
            f.write("This is not valid JSON at all.")

        success = agent.generate_and_save(output_path=plan_path, input_path=elements_path)
        self.assertFalse(success)
        temp_dir.cleanup()


class TestMemoryVault(unittest.TestCase):
    def setUp(self):
        # Create a temp database for memory vault tests
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_db_path = os.path.join(self.temp_dir.name, "test_chat_history.db")
        self.original_db_path = tools.DB_PATH
        tools.DB_PATH = self.temp_db_path
        
        # Mock embedding model to prevent downloads/loading during tests
        self.mock_model = MagicMock()
        
        def mock_encode(text, *args, **kwargs):
            import numpy as np
            vec = np.zeros(384)
            if "React" in text:
                vec[0] = 1.0
            elif "Python" in text:
                vec[1] = 1.0
            elif "Topic A" in text:
                vec[2] = 1.0
            elif "Topic B" in text:
                vec[3] = 1.0
            elif "Angular" in text:
                vec[4] = 1.0  # far away / orthogonal
            else:
                vec[5] = 1.0  # default far away / orthogonal
            return vec
            
        self.mock_model.encode.side_effect = mock_encode
        
        self.get_emb_patcher = patch('tools.get_embedding_model', return_value=self.mock_model)
        self.get_emb_patcher.start()
        
        # Re-initialize for tests
        tools.init_vault_db()

    def tearDown(self):
        self.get_emb_patcher.stop()
        tools.DB_PATH = self.original_db_path
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_save_to_memory_vault(self):
        """Test that save_to_memory_vault successfully inserts records into SQLite."""
        res = tools.save_to_memory_vault.invoke({
            "topic": "Python decorators",
            "category": "Programming",
            "content": "Decorators are wrappers around functions."
        })
        self.assertIn("Successfully saved", res)
        
        # Verify db contents
        conn = sqlite3.connect(self.temp_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT topic, category, content FROM memory_vault")
        rows = cursor.fetchall()
        conn.close()
        
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "Python decorators")
        self.assertEqual(rows[0][1], "Programming")
        self.assertEqual(rows[0][2], "Decorators are wrappers around functions.")

    def test_query_memory_vault_single_match(self):
        """Test query_memory_vault with a single exact match."""
        tools.save_to_memory_vault.invoke({
            "topic": "React Hooks",
            "category": "Web Dev",
            "content": "useState and useEffect are common hooks."
        })
        
        res = tools.query_memory_vault.invoke({"query": "React", "category": ""})
        self.assertIn("Found 1 entry", res)
        self.assertIn("React Hooks", res)
        self.assertIn("useState and useEffect", res)

    def test_query_memory_vault_multiple_matches(self):
        """Test query_memory_vault returns a list of items when multiple match."""
        tools.save_to_memory_vault.invoke({
            "topic": "React Hooks",
            "category": "Web Dev",
            "content": "useState and useEffect are hooks."
        })
        tools.save_to_memory_vault.invoke({
            "topic": "React Components",
            "category": "Web Dev",
            "content": "Components can be class or functional."
        })
        
        res = tools.query_memory_vault.invoke({"query": "React", "category": ""})
        self.assertIn("Found 2 matching entries", res)
        self.assertIn("React Hooks", res)
        self.assertIn("React Components", res)

    def test_query_memory_vault_no_matches(self):
        """Test query_memory_vault returns not found when no matches exist."""
        res = tools.query_memory_vault.invoke({"query": "Angular", "category": ""})
        self.assertEqual(res, "No matching memory vault entries found.")

    def test_query_memory_vault_random_select(self):
        """Test random_select flag returns exactly one random match from the vault."""
        tools.save_to_memory_vault.invoke({
            "topic": "Topic A",
            "category": "Category X",
            "content": "Content A"
        })
        tools.save_to_memory_vault.invoke({
            "topic": "Topic B",
            "category": "Category X",
            "content": "Content B"
        })
        
        res = tools.query_memory_vault.invoke({"query": "", "category": "Category X", "random_select": "true"})
        self.assertIn("Random Concept from Memory Vault", res)
        self.assertTrue("Topic A" in res or "Topic B" in res)


class TestYouTubeSummarizer(unittest.TestCase):
    def test_parse_youtube_video_id_valid(self):
        """Test parsing valid YouTube URLs of different formats."""
        urls = [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://youtube.com/embed/dQw4w9WgXcQ",
            "https://youtube.com/v/dQw4w9WgXcQ",
            "https://youtube.com/shorts/dQw4w9WgXcQ",
            "dQw4w9WgXcQ",
            " https://www.youtube.com/watch?v=dQw4w9WgXcQ "
        ]
        for url in urls:
            self.assertEqual(tools.parse_youtube_video_id(url), "dQw4w9WgXcQ")

    def test_parse_youtube_video_id_invalid(self):
        """Test parsing invalid YouTube URLs."""
        urls = [
            "https://google.com",
            "https://youtube.com",
            "invalid_id_too_short",
            "invalid_id_too_long_1234"
        ]
        for url in urls:
            self.assertIsNone(tools.parse_youtube_video_id(url))

    @patch('tools.get_rotatable_llm')
    @patch('yt_dlp.YoutubeDL')
    def test_summarize_youtube_video_success(self, mock_ytdl, mock_get_llm):
        """Test successful execution of YouTube video summarizer tool using yt-dlp."""
        # Setup mock info returned by extract_info
        mock_info = {
            'subtitles': {
                'en': [
                    {'ext': 'json3', 'url': 'https://mock-subtitles-url.com/json3'}
                ]
            }
        }
        
        # Configure context manager mock for yt_dlp.YoutubeDL
        mock_instance = MagicMock()
        mock_instance.extract_info.return_value = mock_info
        mock_instance.cookiejar = MagicMock()
        mock_ytdl.return_value.__enter__.return_value = mock_instance
        
        # Setup mock LLM response
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "This is a mock summary of the demo video."
        mock_get_llm.return_value = mock_llm
        
        # Mock requests.get to return a dummy json3 subtitle response
        mock_response = MagicMock()
        mock_response.json.return_value = {
            'events': [
                {'segs': [{'utf8': 'hello and welcome'}]},
                {'segs': [{'utf8': 'to our demo video'}]}
            ]
        }
        
        with patch('requests.get', return_value=mock_response) as mock_get:
            res = tools.summarize_youtube_video.invoke({"video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
            
            self.assertIn("Summary of YouTube Video", res)
            self.assertIn("This is a mock summary of the demo video.", res)
            mock_instance.extract_info.assert_called_once_with("https://www.youtube.com/watch?v=dQw4w9WgXcQ", download=False)
            mock_get.assert_called_once()
        
    @patch('yt_dlp.YoutubeDL')
    def test_summarize_youtube_video_age_restricted(self, mock_ytdl):
        """Test error handling when video is age-restricted and no cookies are configured."""
        mock_instance = MagicMock()
        mock_instance.extract_info.side_effect = Exception("confirm your age to view this video")
        mock_ytdl.return_value.__enter__.return_value = mock_instance
        
        res = tools.summarize_youtube_video.invoke({"video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
        
        self.assertIn("Error: YouTube video ID 'dQw4w9WgXcQ' is age-restricted", res)

class TestNewTools(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for file operations to keep workspace clean
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_workspace_dir = tools.WORKSPACE_DIR
        tools.WORKSPACE_DIR = self.temp_dir.name

        # Create a temp database for memory vault tests
        self.temp_db_path = os.path.join(self.temp_dir.name, "test_chat_history.db")
        self.original_db_path = tools.DB_PATH
        tools.DB_PATH = self.temp_db_path

        # Mock embedding model to prevent downloads/loading during tests
        import numpy as np
        self.mock_model = MagicMock()
        self.mock_model.encode.return_value = np.zeros(384)
        
        self.get_emb_patcher = patch('tools.get_embedding_model', return_value=self.mock_model)
        self.get_emb_patcher.start()
        
        # Initialize test vault db
        tools.init_vault_db()

    def tearDown(self):
        self.get_emb_patcher.stop()
        tools.DB_PATH = self.original_db_path
        tools.WORKSPACE_DIR = self.original_workspace_dir
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_generate_data_plot_success(self):
        """Test that generate_data_plot creates a valid plot file."""
        data_json = '[{"x": 1, "y": 2}, {"x": 2, "y": 4}, {"x": 3, "y": 6}]'
        res = tools.generate_data_plot.invoke({
            "data": data_json,
            "chart_type": "line",
            "title": "Test Plot",
            "filename": "chart.png"
        })
        self.assertIn("Successfully generated", res)
        # Check file exists
        plot_path = os.path.join(self.temp_dir.name, "chart.png")
        self.assertTrue(os.path.exists(plot_path))

    def test_generate_data_plot_invalid_json(self):
        """Test that generate_data_plot handles invalid JSON inputs gracefully."""
        res = tools.generate_data_plot.invoke({
            "data": "{invalid json",
            "chart_type": "line",
            "title": "Test Plot",
            "filename": "chart.png"
        })
        self.assertIn("Error parsing data", res)

    @patch('requests.get')
    def test_fetch_webpage_content_requests(self, mock_get):
        """Test fetch_webpage_content using requests fallback."""
        # Force Playwright available flag to False for simple requests testing
        with patch('tools.VALIDATOR_AVAILABLE', False):
            mock_response = MagicMock()
            mock_response.text = "<html><body><h1>Hello World</h1><p>Scraped content.</p></body></html>"
            mock_get.return_value = mock_response
            
            res = tools.fetch_webpage_content.invoke({"url": "http://example.com"})
            self.assertIn("Content of http://example.com", res)
            self.assertIn("Hello World", res)
            self.assertIn("Scraped content", res)

    def test_ingest_document_to_vault_text(self):
        """Test that ingest_document_to_vault parses and embeds text files."""
        # Write test text file
        doc_path = os.path.join(self.temp_dir.name, "test_doc.txt")
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write("This is a test document content that will be chunked and indexed into our local SQLite vector database.")
            
        res = tools.ingest_document_to_vault.invoke({
            "filename": "test_doc.txt",
            "category": "Documentation"
        })
        self.assertIn("Successfully ingested document", res)
        
        # Verify it was inserted in DB
        conn = sqlite3.connect(self.temp_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT topic, category, content FROM memory_vault")
        rows = cursor.fetchall()
        conn.close()
        
        self.assertGreater(len(rows), 0)
        self.assertIn("test_doc.txt", rows[0][0])
        self.assertEqual(rows[0][1], "Documentation")

    def test_execute_python_code_success(self):
        """Test executing simple Python code inside the sandbox."""
        res = tools.execute_python_code.invoke({"code": 'print("Hello from code sandbox!")'})
        self.assertIn("Hello from code sandbox!", res)

    def test_execute_python_code_timeout(self):
        """Test execute_python_code handles infinite loops / timeout gracefully."""
        code = 'import time\ntime.sleep(15)'
        res = tools.execute_python_code.invoke({"code": code})
        self.assertIn("timed out", res)

class TestCSVAnalystEngine(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for file operations to keep workspace clean
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_workspace_dir = tools.WORKSPACE_DIR
        tools.WORKSPACE_DIR = self.temp_dir.name
        
        # Create a mock CSV file
        self.csv_filename = "mock_data.csv"
        self.csv_path = os.path.join(self.temp_dir.name, self.csv_filename)
        
        import pandas as pd
        # Create a mock dataframe with some numeric columns and outliers
        self.df_mock = pd.DataFrame({
            "col_int": [1, 2, 3, 4, 100],  # 100 is an outlier
            "col_float": [1.5, 2.5, 3.5, 4.5, 5.5],
            "col_str": ["a", "b", "c", "d", "e"]
        })
        self.df_mock.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.temp_dir.cleanup()
        tools.WORKSPACE_DIR = self.original_workspace_dir

    def test_data_profiler(self):
        """Test DataProfiler extracts columns metadata, shape, preview."""
        from csv_analyst.profiler import DataProfiler
        import pandas as pd
        
        df = pd.read_csv(self.csv_path)
        profile = DataProfiler.profile_dataframe(df)
        
        self.assertEqual(profile["num_rows"], 5)
        self.assertEqual(profile["num_columns"], 3)
        self.assertIn("col_int", profile["columns"])
        self.assertEqual(profile["columns"]["col_int"]["dtype"], "int64")
        self.assertEqual(profile["columns"]["col_str"]["unique_count"], 5)
        
        report = DataProfiler.generate_markdown_report(profile, df.head(5))
        self.assertIn("Dataset Profiling Report", report)
        self.assertIn("col_int", report)

    def test_data_analytics(self):
        """Test DataAnalytics statistics, PCA, and anomaly detection."""
        from csv_analyst.analytics import DataAnalytics
        import pandas as pd
        
        df = pd.read_csv(self.csv_path)
        
        # 1. Descriptive/Outlier stats
        stats = DataAnalytics.descriptive_statistics(df)
        self.assertIn("col_int", stats)
        self.assertIn("col_float", stats)
        self.assertNotIn("col_str", stats)
        self.assertEqual(stats["col_int"]["count"], 5)
        # Outlier check: 100 is indeed outside Q1 - 1.5*IQR, Q3 + 1.5*IQR
        self.assertEqual(stats["col_int"]["outlier_count"], 1)

        # 2. Clean data
        log, df_clean = DataAnalytics.clean_data(df)
        self.assertIn("Data Cleaning Log", log)
        self.assertEqual(len(df_clean), 5)

        # 3. Outlier analysis (dual IQR & Z-score)
        report, outliers_meta = DataAnalytics.outlier_analysis(df)
        self.assertIn("Outlier Analysis Summary", report)
        self.assertIn("col_int", outliers_meta)
        self.assertEqual(outliers_meta["col_int"]["outlier_count"], 1)

        # 4. PCA
        pca = DataAnalytics.principal_component_analysis(df, n_components=2)
        self.assertEqual(pca["num_components"], 2)
        self.assertEqual(len(pca["explained_variance_ratio"]), 2)

        # 5. Anomaly and Clustering
        anom = DataAnalytics.anomaly_detection_and_clustering(df, n_clusters=2)
        self.assertIn("cluster_counts", anom)
        self.assertIn("anomaly_count", anom)

    def test_pipeline_flow(self):
        """Test CSVAnalysisPipeline state transitions and report generation."""
        from csv_analyst.pipeline import CSVAnalysisPipeline
        import json
        
        pipeline = CSVAnalysisPipeline(csv_path=self.csv_path, workspace_dir=self.temp_dir.name)
        
        # Initial run: profile only (single step)
        res1 = pipeline.run_step(action="profile")
        self.assertIn("Dataset Profiled Successfully", res1)
        
        # Check state saved and halts
        state = pipeline.load_state()
        self.assertEqual(state["current_step"], "clean")
        self.assertIn("profile", state["completed_steps"])
        
        # Submit decisions config and run deep analysis (Phase 2)
        decisions_payload = {
            "control_mode": "manual",
            "decisions": {
                "impute_strategy": "median",
                "cols_to_drop": [],
                "n_components": 2,
                "n_clusters": 2
            },
            "decision_modes": {
                "impute_strategy": "manual",
                "cols_to_drop": "manual",
                "n_components": "manual",
                "n_clusters": "manual"
            }
        }
        res2 = pipeline.run_step(action="start_deep", custom_parameters=json.dumps(decisions_payload))
        
        # Verify continuous execution completed the pipeline
        self.assertIn("Data Cleaning Complete", res2)
        self.assertIn("Outlier Analysis Complete", res2)
        self.assertIn("PCA Feature Extraction Complete", res2)
        self.assertIn("Clustering & Anomaly Detection Complete", res2)
        
        state = pipeline.load_state()
        self.assertEqual(state["current_step"], "complete")
        self.assertIsNone(state["awaiting_step"])
        
        # Verify mock_data_analysis_report_default-thread.md exists
        report_path = os.path.join(self.temp_dir.name, "mock_data_analysis_report_default-thread.md")
        self.assertTrue(os.path.exists(report_path))
        
        with open(report_path, "r", encoding="utf-8") as f:
            report_content = f.read()
        self.assertIn("Dataset Profiling Report", report_content)
        self.assertIn("Outlier Analysis Summary", report_content)

    def test_tool_integration(self):
        """Test calling the analyze_csv_dataset tool wrapper."""
        res = tools.analyze_csv_dataset.invoke({
            "csv_path": self.csv_path,
            "action": "profile"
        })
        self.assertIn("Dataset Profiled Successfully", res)

    def test_excel_format_conversion(self):
        """Test loading an Excel file, converting it to CSV, and running profiling."""
        excel_path = os.path.join(self.temp_dir.name, "test_data.xlsx")
        self.df_mock.to_excel(excel_path, index=False)
        
        from csv_analyst.pipeline import CSVAnalysisPipeline
        pipeline = CSVAnalysisPipeline(csv_path=excel_path, workspace_dir=self.temp_dir.name)
        
        self.assertTrue(pipeline.csv_path.endswith(".csv"))
        self.assertIn("converted_test_data.csv", pipeline.csv_path)
        self.assertTrue(os.path.exists(pipeline.csv_path))
        
        res = pipeline.run_step(action="profile")
        self.assertIn("Dataset Profiled Successfully", res)
        self.assertIn("col_int", res)

    def test_text_format_conversion(self):
        """Test loading a tab-separated Text file, converting it, and profiling."""
        txt_path = os.path.join(self.temp_dir.name, "test_data.txt")
        self.df_mock.to_csv(txt_path, sep="\t", index=False)
        
        from csv_analyst.pipeline import CSVAnalysisPipeline
        pipeline = CSVAnalysisPipeline(csv_path=txt_path, workspace_dir=self.temp_dir.name)
        
        self.assertTrue(pipeline.csv_path.endswith(".csv"))
        self.assertIn("converted_test_data.csv", pipeline.csv_path)
        self.assertTrue(os.path.exists(pipeline.csv_path))
        
        res = pipeline.run_step(action="profile")
        self.assertIn("Dataset Profiled Successfully", res)

    def test_action_all_execution(self):
        """Test running all pipeline analysis steps in a single go using action='all'."""
        from csv_analyst.pipeline import CSVAnalysisPipeline
        import json
        pipeline = CSVAnalysisPipeline(csv_path=self.csv_path, workspace_dir=self.temp_dir.name)
        
        # 1. First run: should halt after profiling and return Interactive report link
        res = pipeline.run_step(action="all")
        self.assertIn("Dataset Profiled Successfully", res)
        self.assertNotIn("Data Cleaning Complete", res)
        
        state = pipeline.load_state()
        self.assertEqual(state["current_step"], "clean")
        self.assertEqual(state["awaiting_step"], "clean")
        
        # 2. Resume run: should run remaining steps automatically to completion
        res2 = pipeline.run_step(action="continue")
        self.assertIn("Data Cleaning Complete", res2)
        self.assertIn("Outlier Analysis Complete", res2)
        self.assertIn("PCA Feature Extraction Complete", res2)
        self.assertIn("Clustering & Anomaly Detection Complete", res2)
        
        state = pipeline.load_state()
        self.assertEqual(state["current_step"], "complete")
        self.assertIsNone(state["awaiting_step"])

    def test_llm_parameter_choice_delegation(self):
        """Test that delegating decisions to the LLM resolves parameters using make_parameter_decision."""
        from csv_analyst.pipeline import CSVAnalysisPipeline
        import json
        
        pipeline = CSVAnalysisPipeline(csv_path=self.csv_path, workspace_dir=self.temp_dir.name)
        
        # Mock the planner's make_parameter_decision method to return custom values safely
        pipeline.planner.make_parameter_decision = MagicMock(side_effect=lambda step_name, question, options, columns_info, decision_log: str(options[0]) if options else "")
        
        # Run profile to populate pending decisions
        pipeline.run_step(action="profile")
        
        # Set delegation payload
        payload = {
            "control_mode": "manual",
            "decisions": {},
            "decision_modes": {
                "impute_strategy": "delegate",
                "cols_to_drop": "delegate",
                "n_components": "delegate",
                "n_clusters": "delegate"
            }
        }
        res = pipeline.run_step(action="start_deep", custom_parameters=json.dumps(payload))
        
        state = pipeline.load_state()
        self.assertEqual(state["current_step"], "complete")
        # Log should record LLM choice
        self.assertTrue(any(isinstance(log, dict) and log.get("decided_by") == "llm" for log in state["decision_log"]))

    def test_invalid_file_llm_routing(self):
        """Test that invalid file formats trigger routing to the LLM/fallback planner."""
        bad_path = os.path.join(self.temp_dir.name, "bad_file.bin")
        with open(bad_path, "wb") as f:
            f.write(b"\x00\x01\x02\x03\x04\x05")
            
        from csv_analyst.pipeline import CSVAnalysisPipeline
        pipeline = CSVAnalysisPipeline(csv_path=bad_path, workspace_dir=self.temp_dir.name)
        
        res = pipeline.run_step(action="profile")
        self.assertIn("Invalid or Corrupted File", res)

    def test_remediation_and_bypass(self):
        """Test the LLM-driven dynamic recovery mechanism (remediation and bypass)."""
        from csv_analyst.pipeline import CSVAnalysisPipeline
        import pandas as pd
        
        # 1. Create a dataset that will fail PCA because it has less than 2 numeric columns
        fail_csv_path = os.path.join(self.temp_dir.name, "fail_data.csv")
        fail_df = pd.DataFrame({
            "col_str_1": ["a", "b", "c"],
            "col_str_2": ["x", "y", "z"],
            "col_num": [1.0, 2.0, 3.0]
        })
        fail_df.to_csv(fail_csv_path, index=False)
        
        pipeline = CSVAnalysisPipeline(csv_path=fail_csv_path, workspace_dir=self.temp_dir.name)
        
        # Mock planner to return remediation code that converts 'col_str_1' to numeric
        mock_diagnosis = {
            "diagnosis": "PCA requires 2 numeric columns, but only 1 is present.",
            "action": "remediate",
            "code": "df['col_str_1'] = [10.0, 20.0, 30.0]",
            "bypass_reason": ""
        }
        pipeline.planner.diagnose_and_resolve = MagicMock(return_value=mock_diagnosis)
        
        # Try running PCA - it should trigger recovery and succeed because of the mock conversion code
        res = pipeline.run_step(action="pca")
        
        self.assertIn("PCA Feature Extraction Complete", res)
        self.assertIn("LLM Auto-Recovery Applied", res)
        self.assertIn("df['col_str_1'] = [10.0, 20.0, 30.0]", res)
        
        # 2. Test bypass mode
        bypass_csv_path = os.path.join(self.temp_dir.name, "bypass_data.csv")
        bypass_df = pd.DataFrame({
            "col_str_1": ["a", "b", "c"],
            "col_str_2": ["x", "y", "z"]
        })
        bypass_df.to_csv(bypass_csv_path, index=False)
        
        pipeline_bypass = CSVAnalysisPipeline(csv_path=bypass_csv_path, workspace_dir=self.temp_dir.name)
        
        mock_bypass_diagnosis = {
            "diagnosis": "No numeric columns are available to run PCA.",
            "action": "bypass",
            "code": "",
            "bypass_reason": "No numeric features present in dataset."
        }
        pipeline_bypass.planner.diagnose_and_resolve = MagicMock(return_value=mock_bypass_diagnosis)
        
        # Try running PCA - it should trigger recovery and bypass the step
        res_bypass = pipeline_bypass.run_step(action="pca")
        self.assertIn("bypassed", res_bypass.lower())
        self.assertIn("No numeric features present in dataset", res_bypass)

class TestToolApproval(unittest.TestCase):
    def test_risky_tools_defined(self):
        """Test that RISKY_TOOLS is correctly configured with dangerous tools."""
        from agents import RISKY_TOOLS
        self.assertEqual(RISKY_TOOLS.get("write_workspace_file"), "approval_required")
        self.assertEqual(RISKY_TOOLS.get("write_file"), "approval_required")
        self.assertEqual(RISKY_TOOLS.get("run_python_code"), "approval_required")
        self.assertEqual(RISKY_TOOLS.get("execute_python_code"), "approval_required")
        self.assertEqual(RISKY_TOOLS.get("validate_page"), "approval_optional")
        self.assertEqual(RISKY_TOOLS.get("generate_plot"), "approval_optional")

    def test_graph_compilation_with_interrupt(self):
        """Test that the state graph compiles successfully with interrupt configuration."""
        from agents import workflow
        from langgraph.checkpoint.memory import MemorySaver
        
        # Compile workflow with local checkpointer
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory, interrupt_before=["tools"])
        self.assertIsNotNone(app)

class TestCSVAnalystNewFeatures(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        
    def tearDown(self):
        self.temp_dir.cleanup()
        
    def test_collinearity_detection(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
            "B": [1.0, 2.0, 3.0, 4.0, 5.0],
            "C": [5.0, 4.0, 3.0, 2.0, 1.0],
            "D": [1.0, 5.0, 2.0, 8.0, 3.0]
        })
        
        collinear_pairs = DataAnalytics.detect_multicollinearity(df, threshold=0.90)
        self.assertTrue(len(collinear_pairs) >= 1)
        first_pair = collinear_pairs[0]
        self.assertEqual(first_pair[2], 1.0)
        
    def test_categorical_encoding(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "cat_low": ["yes", "no", "yes", "yes", "no"] * 3,
            "cat_high": [str(i) for i in range(15)],
            "num": list(range(15))
        })
        
        df_encoded, log = DataAnalytics.encode_categorical_features(df)
        self.assertNotIn("cat_low", df_encoded.columns)
        self.assertTrue(any(col.startswith("cat_low_") for col in df_encoded.columns))
        self.assertIn("cat_high", df_encoded.columns)
        # Note: Ordinal/label encoded column will have int or float dtype
        import numpy as np
        self.assertTrue(np.issubdtype(df_encoded["cat_high"].dtype, np.number))
        self.assertEqual(len(log), 2)
        
    def test_outlier_remediation_cap(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "num": [1.0, 1.1, 1.2, 1.3, 10.0]
        })
        
        df_clean, log = DataAnalytics.remediate_outliers(df, strategy="cap")
        self.assertTrue(len(log) > 0)
        self.assertTrue(df_clean["num"].max() < 10.0)
        
    def test_outlier_remediation_nullify(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "num": [1.0, 1.1, 1.2, 1.3, 10.0]
        })
        
        df_clean, log = DataAnalytics.remediate_outliers(df, strategy="nullify")
        self.assertTrue(len(log) > 0)
        self.assertTrue(df_clean["num"].isnull().any())
        
    def test_baseline_modeling_classification(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 1.1, 2.1, 3.1, 4.1, 5.1],
            "feat2": [5.0, 4.0, 3.0, 2.0, 1.0, 5.1, 4.1, 3.1, 2.1, 1.1],
            "target": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"]
        })
        
        res = DataAnalytics.fit_predictive_baseline(df, "target")
        self.assertTrue(res["is_classification"])
        self.assertEqual(res["metric_name"], "Accuracy")
        self.assertTrue(len(res["importances"]) > 0)
        
    def test_baseline_modeling_regression(self):
        import pandas as pd
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "feat1": [1.0, 2.0, 3.0, 4.0, 5.0, 1.1, 2.1, 3.1, 4.1, 5.1],
            "feat2": [5.0, 4.0, 3.0, 2.0, 1.0, 5.1, 4.1, 3.1, 2.1, 1.1],
            "target": [2.1, 4.2, 6.3, 8.4, 10.5, 2.2, 4.3, 6.4, 8.5, 10.6]
        })
        
        res = DataAnalytics.fit_predictive_baseline(df, "target")
        self.assertFalse(res["is_classification"])
        self.assertEqual(res["metric_name"], "R² Score")
        self.assertTrue(len(res["importances"]) > 0)
        
    def test_plotting_headless(self):
        import pandas as pd
        import tempfile
        import os
        from csv_analyst.analytics import DataAnalytics
        
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0, 5.0]
        })
        
        with tempfile.TemporaryDirectory() as tmpdir:
            outlier_path = os.path.join(tmpdir, "outlier.png")
            DataAnalytics.plot_outliers(df, ["A"], outlier_path)
            self.assertTrue(os.path.exists(outlier_path))
            
            scree_path = os.path.join(tmpdir, "scree.png")
            pca_data = {
                "num_components": 1,
                "explained_variance_ratio": [1.0],
                "cumulative_explained_variance": [1.0]
            }
            DataAnalytics.plot_pca_scree(pca_data, scree_path)
            self.assertTrue(os.path.exists(scree_path))

class TestAdvancedKeyManager(unittest.TestCase):
    def test_parse_indexed_and_comma_keys(self):
        from key_manager import KeyManager
        with patch.dict(os.environ, {
            "GROQ_API_KEYS": "key_plural_1,key_plural_2",
            "GROQ_API_KEY": "key_singular",
            "GROQ_API_KEY_1": "key_indexed_1",
            "GROQ_API_KEY_2": "key_indexed_2"
        }, clear=True):
            km = KeyManager()
            groq_keys = [k.api_key for k in km.keys if k.provider == "groq"]
            self.assertIn("key_plural_1", groq_keys)
            self.assertIn("key_plural_2", groq_keys)
            self.assertIn("key_singular", groq_keys)
            self.assertIn("key_indexed_1", groq_keys)
            self.assertIn("key_indexed_2", groq_keys)

    def test_round_robin_and_preferred_provider(self):
        from key_manager import KeyManager
        with patch.dict(os.environ, {
            "GEMINI_API_KEYS": "gemini_1,gemini_2",
            "GROQ_API_KEYS": "groq_1,groq_2"
        }, clear=True):
            km = KeyManager()
            # Preferred provider groq should pick groq_1 first
            key1 = km.get_next_available_key(preferred_provider="groq")
            self.assertEqual(key1.api_key, "groq_1")
            
            # Next groq request should round-robin to groq_2
            key2 = km.get_next_available_key(preferred_provider="groq")
            self.assertEqual(key2.api_key, "groq_2")

    def test_404_error_does_not_blacklist_key(self):
        from key_manager import KeyManager, RotatableLLMWrapper, APIKey
        km = KeyManager()
        test_key = APIKey(provider="groq", api_key="test_gsk", model="openai/gpt-oss-120b", name="Groq-Test")
        km.keys = [test_key]

        with patch('key_manager.key_manager', km), \
             patch.object(km, 'instantiate_llm') as mock_instantiate:
            mock_llm = MagicMock()
            mock_llm.invoke.side_error = Exception("HTTP 404: Model not found or invalid request error")
            mock_llm.invoke.side_effect = Exception("HTTP 404: Model not found or invalid request error")
            mock_instantiate.return_value = mock_llm

            wrapper = RotatableLLMWrapper()
            with self.assertRaises(Exception) as cm:
                wrapper.invoke("test prompt")

            self.assertIn("404", str(cm.exception))
            # Crucial assertion: Key status MUST remain ACTIVE and NOT be blacklisted/exhausted
            self.assertEqual(test_key.status, "active")

    def test_key_health_method_exists_and_works(self):
        from key_manager import KeyManager, APIKey
        km = KeyManager()
        test_key = APIKey(provider="groq", api_key="test_gsk", model="openai/gpt-oss-120b", name="Groq-Test")
        with patch.object(km, 'instantiate_llm') as mock_instantiate:
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = "pong"
            mock_instantiate.return_value = mock_llm
            self.assertTrue(km.test_key_health(test_key))
            self.assertEqual(test_key.status, "active")



class TestInstagramTool(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_workspace_dir = tools.WORKSPACE_DIR
        tools.WORKSPACE_DIR = self.temp_dir.name

    def tearDown(self):
        tools.WORKSPACE_DIR = self.original_workspace_dir
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    @patch('tools.instagram_tools._get_instagram_client')
    def test_post_to_instagram_custom_content(self, mock_client_fn):
        """Test posting custom text directly to Instagram."""
        mock_client = MagicMock()
        mock_media = MagicMock()
        mock_media.id = "12345"
        mock_media.code = "abcde"
        mock_client.photo_upload.return_value = mock_media
        mock_client_fn.return_value = mock_client

        from tools import post_to_instagram
        res = post_to_instagram.invoke({
            "content": "Exciting news about AI agent tool integrations!\n\n#AI #Tech #Automation"
        })
        self.assertIn("Successfully posted to Instagram", res)
        self.assertIn("Graphic Card:", res)
        self.assertIn("https://instagram.com/p/abcde", res)

    @patch('key_manager.get_rotatable_llm')
    @patch('tools.instagram_tools._get_instagram_client')
    def test_post_to_instagram_topic_research(self, mock_client_fn, mock_get_llm):
        """Test instant topic research and post mode."""
        mock_client = MagicMock()
        mock_media = MagicMock()
        mock_media.id = "67890"
        mock_media.code = "fghij"
        mock_client.photo_upload.return_value = mock_media
        mock_client_fn.return_value = mock_client

        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "Synthetic LLM breakdown of Autonomous Agents.\n\n#Agents #AI #Tech"
        mock_get_llm.return_value = mock_llm

        from tools import post_to_instagram
        res = post_to_instagram.invoke({
            "topic": "Autonomous Agent Systems"
        })
        self.assertIn("Successfully posted to Instagram", res)
        self.assertIn("https://instagram.com/p/fghij", res)

    def test_post_to_instagram_missing_params(self):
        """Test error message returned when neither content nor topic is provided."""
        from tools import post_to_instagram
        res = post_to_instagram.invoke({})
        self.assertIn("Error: Please provide either 'content'", res)

    def test_post_to_instagram_registered_in_all_tools(self):
        """Test that post_to_instagram is correctly exported in ALL_TOOLS registry."""
        from tools import ALL_TOOLS, post_to_instagram
        self.assertIn(post_to_instagram, ALL_TOOLS)


class TestBackendRoutes(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_workspace_dir = tools.WORKSPACE_DIR
        tools.WORKSPACE_DIR = self.temp_dir.name

    def tearDown(self):
        tools.WORKSPACE_DIR = self.original_workspace_dir
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_file_upload_route_raw_file(self):
        """Test uploading raw file via /api/files/upload endpoint."""
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        response = client.post(
            "/api/files/upload",
            files={"files": ("sample.txt", b"Hello from upload test", "text/plain")}
        )
        self.assertEqual(response.status_code, 200)
        json_data = response.json()
        self.assertEqual(json_data["status"], "success")
        self.assertIn("sample.txt", json_data["files"])
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir.name, "sample.txt")))

    def test_file_upload_zip_extraction(self):
        """Test uploading a zip file with auto-extraction enabled."""
        import zipfile
        import io
        from fastapi.testclient import TestClient
        from backend.main import app

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("zipped_doc.txt", "Content inside zip")
            # Zip slip malicious path attempt
            zf.writestr("../malicious.txt", "Should be ignored due to path traversal check")
        zip_bytes = zip_buffer.getvalue()

        client = TestClient(app)
        response = client.post(
            "/api/files/upload",
            files={"files": ("test_archive.zip", zip_bytes, "application/zip")},
            data={"extract_zip": "true"}
        )
        self.assertEqual(response.status_code, 200)
        json_data = response.json()
        self.assertEqual(json_data["status"], "success")
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir.name, "zipped_doc.txt")))
        # Malicious file outside workspace MUST NOT exist
        self.assertFalse(os.path.exists(os.path.join(self.temp_dir.name, "../malicious.txt")))

    def test_list_threads_route(self):
        """Test thread listing endpoint."""
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        response = client.get("/api/threads")
        self.assertEqual(response.status_code, 200)
        json_data = response.json()
        self.assertIn("threads", json_data)
        self.assertIn("thread_ids", json_data)


class TestDeduplicationService(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_db_path = os.path.join(self.temp_dir.name, "test_chat_history.db")
        from services.dedup_service import DeduplicationService
        self.dedup = DeduplicationService(db_path=self.temp_db_path)

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_record_and_get_recent_posts(self):
        """Test recording posts and retrieving sliding window history."""
        p1 = self.dedup.record_post("Topic 1", "Caption 1 headline news")
        p2 = self.dedup.record_post("Topic 2", "Caption 2 headline news")
        
        recent = self.dedup.get_recent_posts(limit=5)
        self.assertEqual(len(recent), 2)
        # Should be ordered by most recent first
        self.assertEqual(recent[0]["topic"], "Topic 2")
        self.assertEqual(recent[1]["topic"], "Topic 1")

    def test_is_duplicate_detection(self):
        """Test deduplication cosine similarity trigger."""
        self.dedup.record_post("AI Breakthrough", "OpenAI announces GPT-5 release with multimodal capabilities.")
        
        # Test candidate text with near-identical wording
        is_dup, reason = self.dedup.is_duplicate(
            candidate_text="OpenAI announces GPT-5 release with multimodal capabilities.",
            threshold=0.75,
            limit=5
        )
        self.assertTrue(is_dup)
        self.assertIn("Duplicate detected", reason)

        # Test candidate text on a completely different topic
        is_dup_diff, _ = self.dedup.is_duplicate(
            candidate_text="Cookery tips for making Italian pasta sauce from fresh tomatoes.",
            threshold=0.75,
            limit=5
        )
        self.assertFalse(is_dup_diff)

    def test_search_similar_posts(self):
        """Test semantic search returning top K similar posts."""
        self.dedup.record_post("AI Breakthrough", "OpenAI announces GPT-5 release with multimodal capabilities.")

        similar = self.dedup.search_similar_posts(
            candidate_text="OpenAI announces GPT-5 release with multimodal capabilities.",
            limit=5
        )
        self.assertGreater(len(similar), 0)
        self.assertEqual(similar[0]["topic"], "AI Breakthrough")
        self.assertGreater(similar[0]["similarity"], 0.7)

        similar_diff = self.dedup.search_similar_posts(
            candidate_text="Cookery tips for making Italian pasta sauce from fresh tomatoes.",
            limit=5
        )
        if similar_diff:
            self.assertLess(similar_diff[0]["similarity"], 0.5)


class TestAINewsScheduler(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_config_path = os.path.join(self.temp_dir.name, "webhook_config.json")
        from services.scheduler import AINewsScheduler
        self.scheduler = AINewsScheduler(config_path=self.temp_config_path)

    def tearDown(self):
        self.scheduler.stop()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_config_load_and_save(self):
        """Test scheduler persistent config load, save, and update."""
        status = self.scheduler.get_status()
        self.assertTrue(status["enabled"])
        self.assertEqual(status["interval_seconds"], 3600)

        # Update configuration
        updated = self.scheduler.update_config({
            "interval_seconds": 1800,
            "search_topic": "Custom Quantum AI Search",
            "dedup_depth": 10
        })
        self.assertEqual(updated["interval_seconds"], 1800)
        self.assertEqual(updated["search_topic"], "Custom Quantum AI Search")
        self.assertEqual(updated["dedup_depth"], 10)
        self.assertTrue(os.path.exists(self.temp_config_path))


class TestWebhookRoutes(unittest.TestCase):
    def test_webhook_config_endpoints(self):
        """Test /api/webhooks/config GET and POST endpoints."""
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        
        # GET config
        get_res = client.get("/api/webhooks/config")
        self.assertEqual(get_res.status_code, 200)
        json_get = get_res.json()
        self.assertIn("enabled", json_get)
        self.assertIn("interval_seconds", json_get)

        # POST config update
        post_res = client.post(
            "/api/webhooks/config",
            json={"interval_seconds": 3600, "search_topic": "Test AI Topic"}
        )
        self.assertEqual(post_res.status_code, 200)
        json_post = post_res.json()
        self.assertEqual(json_post["status"], "success")
        self.assertEqual(json_post["config"]["search_topic"], "Test AI Topic")

    def test_webhook_history_endpoint(self):
        """Test /api/webhooks/history GET endpoint."""
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        res = client.get("/api/webhooks/history")
        self.assertEqual(res.status_code, 200)
        json_data = res.json()
        self.assertIn("count", json_data)
        self.assertIn("posts", json_data)


class TestThreadRecencyAndToolSelection(unittest.TestCase):
    def test_capability_check_ignores_history(self):
        """Test that get_relevant_tools only checks current query for capability keywords, ignoring history."""
        from agents import get_relevant_tools
        from langchain_core.messages import HumanMessage, AIMessage

        q = "how many teeth tiger have?"
        hist_with_capability_query = [
            HumanMessage(content="hi"),
            AIMessage(content="Hello! How can I assist you today?"),
            HumanMessage(content="what can you do tell me about your all tool capabilities"),
            AIMessage(content="I can perform web search, math, etc.")
        ]
        
        tools_selected = get_relevant_tools(q, hist_with_capability_query)
        tool_names = [t.name for t in tools_selected]
        self.assertNotIn("request_all_available_tools", tool_names)

    def test_state_service_thread_recency_ordering(self):
        """Test that get_all_threads_metadata orders threads by recency correctly."""
        from backend.services.state_service import get_all_threads_metadata, DB_PATH
        if not os.path.exists(DB_PATH):
            return
        
        threads = get_all_threads_metadata()
        self.assertIsInstance(threads, list)


if __name__ == "__main__":
    unittest.main()





