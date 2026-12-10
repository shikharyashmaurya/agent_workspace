import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import GEval

try:
    from deepeval.test_case import SingleTurnParams as EvalParams
except ImportError:
    from deepeval.test_case import LLMTestCaseParams as EvalParams

def test_visual_qa_test_plan_generation(eval_llm):
    """Evaluates if the LLM visual QA planner generates valid, step-by-step web test plans given Playwright DOM trees & OCR labels."""
    metric = GEval(
        name="Visual QA Test Plan Soundness",
        criteria="Evaluate whether the actual plan contains actionable step-by-step instructions for web visual testing.",
        evaluation_params=[EvalParams.INPUT, EvalParams.ACTUAL_OUTPUT],
        model=eval_llm
    )
    
    dom_summary = "Found DOM button id='submit-btn' innerText='Submit Order', OCR text 'Submit Order' at box [120, 450, 200, 490]."
    actual_plan = """Visual QA Test Plan:
Step 1: Open browser and navigate to target web page URL.
Step 2: Inspect DOM tree to locate element '#submit-btn' corresponding to visual OCR text 'Submit Order'.
Step 3: Click '#submit-btn' and verify receipt confirmation text appears on screen.
Step 4: Capture full page visual screenshot and validate layout bounding box [120, 450, 200, 490]."""
    
    test_case = LLMTestCase(
        input=f"Create a visual QA test plan for DOM summary: {dom_summary}",
        actual_output=actual_plan
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.25, f"Visual QA Test Plan Soundness score too low: {metric.score}"

def test_visual_qa_defect_report_clarity(eval_llm):
    """Evaluates the clarity and actionable depth of LLM visual QA defect reports."""
    metric = GEval(
        name="QA Defect Report Clarity",
        criteria="Ensure the defect report outlines expected vs actual behavior and steps to reproduce visual issues.",
        evaluation_params=[EvalParams.INPUT, EvalParams.ACTUAL_OUTPUT],
        model=eval_llm
    )
    
    test_case = LLMTestCase(
        input="Report visual defect for missing navigation link on landing page.",
        actual_output="Defect Summary: Primary navigation bar missing 'Pricing' link.\nExpected: Element '#nav-pricing' visible at header.\nActual: OCR scan detected empty space.\nReproduction: 1. Load root URL. 2. Inspect element '#main-nav'."
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.5, f"Defect Report Clarity score too low: {metric.score}"
