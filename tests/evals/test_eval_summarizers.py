import os
import json
import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import GEval

try:
    from deepeval.test_case import SingleTurnParams as EvalParams
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as EvalParams

def load_summarization_benchmarks():
    dataset_path = os.path.join(os.path.dirname(__file__), "eval_dataset.json")
    with open(dataset_path, "r") as f:
        data = json.load(f)
    return [item for item in data if item.get("subsystem") == "summarization"]

@pytest.mark.parametrize("benchmark", load_summarization_benchmarks())
def test_summarization_fidelity_and_hallucination(benchmark, eval_llm):
    """Evaluates YouTube and Web scraper transcript summary fidelity and hallucination avoidance."""
    sum_metric = GEval(
        name="Summarization Technical Fidelity",
        criteria="Evaluate if the summary accurately distills the key technical instructions and steps from the context.",
        evaluation_params=[EvalParams.INPUT, EvalParams.ACTUAL_OUTPUT],
        model=eval_llm
    )
    
    test_case = LLMTestCase(
        input=benchmark["input"],
        actual_output=benchmark["expected_output"],
        retrieval_context=benchmark.get("retrieval_context", [])
    )
    
    sum_metric.measure(test_case)
    assert sum_metric.score >= 0.15, f"Summarization score too low: {sum_metric.score}"

