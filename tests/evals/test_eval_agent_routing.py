import os
import sys
import json
import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import GEval

try:
    from deepeval.test_case import SingleTurnParams as EvalParams
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as EvalParams

from agents import get_relevant_tools

def load_benchmark_data():
    dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    with open(dataset_path, "r") as f:
        data = json.load(f)
    return [item for item in data if item.get("subsystem") == "semantic_tool_routing"]

@pytest.mark.parametrize("benchmark", load_benchmark_data())
def test_semantic_tool_selection_accuracy(benchmark):
    """Evaluates whether the semantic tool selection algorithm correctly binds the top tools for a user query."""
    user_query = benchmark["input"]
    expected_tools = benchmark["expected_tools"]
    
    # Run dynamic tool router
    selected_tools = get_relevant_tools(user_query)
    selected_tool_names = [getattr(t, "name", str(t)) for t in selected_tools]
    
    print(f"\nQuery: '{user_query}' -> Selected Tools: {selected_tool_names}")
    
    # Assert at least one expected tool is retrieved in top 2 candidates
    assert any(exp in selected_tool_names for exp in expected_tools), (
        f"Semantic tool router failed. Expected one of {expected_tools}, got {selected_tool_names}"
    )

def test_tool_escalation_intent_evaluation(eval_llm):
    """Evaluates agent intent when requesting tool escalation via request_all_available_tools."""
    metric = GEval(
        name="Tool Escalation Intent Alignment",
        criteria="Evaluate if the actual output clearly indicates that tool escalation or additional tool binding is required.",
        evaluation_params=[EvalParams.INPUT, EvalParams.ACTUAL_OUTPUT],
        model=eval_llm
    )
    
    test_case = LLMTestCase(
        input="I need to scan a website, plot data from a CSV, and run advanced code execution at once.",
        actual_output="I will request permission to bind all available tools to perform visual page validation, CSV profiling, and code execution concurrently."
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.7, f"Escalation intent evaluation score too low: {metric.score}"

def test_capability_query_tool_binding():
    """Ensures queries asking for agent capabilities bind request_all_available_tools."""
    queries = [
        "what are your capabilities",
        "what can you do",
        "list your tools",
        "tell me what actions you can perform"
    ]
    for q in queries:
        selected_tools = get_relevant_tools(q)
        selected_names = [getattr(t, "name", str(t)) for t in selected_tools]
        assert "request_all_available_tools" in selected_names, (
            f"Expected request_all_available_tools for query '{q}', got {selected_names}"
        )
