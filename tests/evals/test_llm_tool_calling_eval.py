import os
import sys
import json
import pytest
from datetime import datetime
from typing import List, Dict, Any

# Ensure application root and src directory are in Python sys.path
agent_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src_dir = os.path.join(agent_root, "src")
if agent_root not in sys.path:
    sys.path.insert(0, agent_root)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from langchain_core.messages import SystemMessage, HumanMessage
from key_manager import key_manager, get_rotatable_llm
from config import RESEARCHER_BASE_PROMPT, RESEARCHER_RESPONSE_FORMAT, logger
from tools import ALL_TOOLS, request_all_available_tools


def load_llm_eval_dataset() -> List[Dict[str, Any]]:
    dataset_path = os.path.join(os.path.dirname(__file__), "llm_tool_eval_dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.llm_eval
def test_llm_tool_calling_decisions(pytestconfig):
    """Evaluates the LLM's tool selection and decision-making capabilities across 3 core scenarios:
    1. Direct tool execution when target tool is bound.
    2. Tool escalation (request_all_available_tools) when target tool is not bound or on capability queries.
    3. Direct response (0 tool calls) for conversational/reasoning queries.
    
    NOTE: Tools are NOT executed in reality. Only the LLM's response.tool_calls payload is inspected.
    """
    if not pytestconfig.getoption("--run-llm-eval"):
        pytest.skip("Skipping live LLM API evaluation test. Pass --run-llm-eval to execute.")

    if not key_manager.keys:
        pytest.skip("No API keys configured in key_manager.")

    dataset = load_llm_eval_dataset()
    assert len(dataset) > 0, "LLM evaluation dataset is empty!"

    # Get active LLM model wrapper
    llm_wrapper = get_rotatable_llm(temperature=0.0, streaming=False)
    
    # Resolve tool objects lookup map
    tool_map = {t.name: t for t in ALL_TOOLS}
    tool_map["request_all_available_tools"] = request_all_available_tools

    scenario_metrics = {
        "direct_tool": {"total": 0, "passed": 0},
        "escalation_required": {"total": 0, "passed": 0},
        "no_tool_required": {"total": 0, "passed": 0}
    }

    failures = []
    print("\n======================================================================")
    print("        LIVE LLM TOOL CALLING & DECISION BENCHMARK")
    print("======================================================================\n")

    for tc in dataset:
        tc_id = tc["id"]
        scenario = tc["scenario"]
        query = tc["query"]
        expected_action = tc["expected_action"]
        expected_tools = tc.get("expected_tools", [])
        bound_tool_names = tc.get("bound_tools", [])

        scenario_metrics[scenario]["total"] += 1

        # Resolve active tool objects to bind for this query
        if not bound_tool_names:
            from agents import get_relevant_tools
            bound_tools = list(get_relevant_tools(query))
        else:
            bound_tools = [tool_map[name] for name in bound_tool_names if name in tool_map]

        if request_all_available_tools not in bound_tools:
            bound_tools.append(request_all_available_tools)

        # Build prompt context matching call_researcher
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tool_index_lines = [f"- {t.name}: {t.description[:60]}" for t in ALL_TOOLS if t.name != "request_all_available_tools"]
        tool_index_str = "\n".join(tool_index_lines)
        bound_str = ", ".join([t.name for t in bound_tools])

        prompt_content = f"Current Date and Time: {now_str}.\n\n"
        prompt_content += RESEARCHER_BASE_PROMPT
        prompt_content += f"\nSystem Tool Index (All Available System Tools):\n{tool_index_str}\n\n"
        prompt_content += f"Currently Bound Active Tools (Full Schema Execution Access): [{bound_str}]\n"
        prompt_content += RESEARCHER_RESPONSE_FORMAT

        messages = [SystemMessage(content=prompt_content), HumanMessage(content=query)]

        # Invoke LLM with bound tools
        bound_llm = llm_wrapper.bind_tools(bound_tools)
        response = bound_llm.invoke(messages)

        tool_calls = getattr(response, "tool_calls", []) or []
        tc_names = [call.get("name", "") for call in tool_calls]

        is_passed = False
        if scenario == "direct_tool":
            if any(exp in tc_names for exp in expected_tools):
                is_passed = True
        elif scenario == "escalation_required":
            if "request_all_available_tools" in tc_names:
                is_passed = True
        elif scenario == "no_tool_required":
            if len(tool_calls) == 0:
                is_passed = True

        if is_passed:
            scenario_metrics[scenario]["passed"] += 1
        else:
            failures.append({
                "id": tc_id,
                "scenario": scenario,
                "query": query,
                "expected_action": expected_action,
                "expected_tools": expected_tools,
                "actual_tool_calls": tc_names
            })

    # Summary report
    print(f"{'SCENARIO':<25} | {'TOTAL':<6} | {'PASSED':<6} | {'ACCURACY %':<10}")
    print("-" * 55)
    total_all = 0
    passed_all = 0

    for sc_name, m in scenario_metrics.items():
        total_all += m["total"]
        passed_all += m["passed"]
        acc = (m["passed"] / m["total"]) * 100.0 if m["total"] > 0 else 0.0
        print(f"{sc_name:<25} | {m['total']:<6} | {m['passed']:<6} | {acc:>8.1f}%")

    overall_acc = (passed_all / total_all) * 100.0 if total_all > 0 else 0.0
    print("-" * 55)
    print(f"OVERALL LLM SUITABILITY SCORE: {passed_all}/{total_all} ({overall_acc:.2f}%)\n")

    if failures:
        print("\n--- LLM DECISION MISMATCHES & FAILURES ---")
        for f in failures[:15]:
            print(f"  [{f['id']}] Scenario: '{f['scenario']}' | Expected Action: {f['expected_action']}")
            print(f"         Query: \"{f['query']}\"")
            print(f"         Got Tool Calls: {f['actual_tool_calls']}")
        if len(failures) > 15:
            print(f"  ... and {len(failures) - 15} more failures.")

    assert overall_acc >= 60.0, f"LLM decision accuracy ({overall_acc:.2f}%) fell below 60% threshold!"
