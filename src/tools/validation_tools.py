import os
import json
from langchain_core.tools import tool
from .base import logger
from . import base

try:
    try:
        from validator import UIPipeline, PlannerAgent, TestPlanRunner
    except ImportError:
        from pipeline import UIPipeline
        from planner_agent import PlannerAgent
        from plan_runner import TestPlanRunner
    from playwright.sync_api import sync_playwright
    VALIDATOR_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Validator dependencies or modules not fully available: {e}")
    VALIDATOR_AVAILABLE = False

import concurrent.futures

def _run_validation_logic(url: str, run_tests: bool = True) -> str:
    try:
        # Create output file paths in the workspace directory (using dynamic reference)
        elements_path = os.path.join(base.WORKSPACE_DIR, "elements.json")
        plan_path = os.path.join(base.WORKSPACE_DIR, "test_plan.json")
        artifacts_dir = os.path.join(base.WORKSPACE_DIR, "plan_artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)

        report = []
        
        # Step 1: Run UI pipeline to extract elements & take screenshot
        with sync_playwright() as p:
            # Try edge, fallback to bundled chromium
            browser = None
            try:
                browser = p.chromium.launch(channel="msedge", headless=True)
            except Exception:
                try:
                    browser = p.chromium.launch(headless=True)
                except Exception as exc:
                    return f"Error launching browser for validation: {exc}"
            
            page = browser.new_page()
            try:
                page.goto(url, timeout=20000, wait_until="domcontentloaded")
            except Exception as e:
                logger.warning(f"page.goto timed out or failed: {e}")
                
            try:
                page.wait_for_load_state("networkidle", timeout=10000)
            except Exception:
                pass
                
            pipeline = UIPipeline(page)
            # Run pipeline and save to elements.json
            elements = pipeline.run_and_save(elements_path)
            browser.close()
            
        report.append(f"Successfully extracted {len(elements)} functional UI elements.")

        # Step 2: Generate QA test plan using the PlannerAgent
        planner = PlannerAgent()
        success = planner.generate_and_save(output_path=plan_path, input_path=elements_path)
        if not success:
            report.append("Warning: PlannerAgent failed to generate a valid test plan. Extraction results are still available in 'elements.json'.")
            return "\n".join(report)
            
        with open(plan_path, "r") as f:
            plan_data = json.load(f)
        report.append(f"Generated a Playwright QA test plan with {len(plan_data)} test cases. Saved to [test_plan.json](test_plan.json).")

        # Step 3: Run the test plan if requested
        if run_tests:
            report.append("\n=== Running Playwright QA Test Plan ===")
            runner = TestPlanRunner(
                plan_path=plan_path, 
                url=url, 
                headless=True, 
                artifacts_dir=artifacts_dir
            )
            results = runner.run()
            
            # Ensure plan_run_log.json is directly accessible at workspace root as well
            log_src = os.path.join(artifacts_dir, "plan_run_log.json")
            log_dst = os.path.join(base.WORKSPACE_DIR, "plan_run_log.json")
            if os.path.exists(log_src):
                import shutil
                shutil.copy2(log_src, log_dst)
            
            passed = sum(1 for item in results if item["passed"])
            report.append(f"Summary: Passed {passed}/{len(results)} test cases.")
            for res in results:
                status = "PASS" if res["passed"] else "FAIL"
                report.append(f"- {res['test_name']}: {status}")
                if not res["passed"]:
                    # Log the failed steps
                    fail_step = [s for s in res["step_results"] if not s["passed"]]
                    if fail_step:
                        report.append(f"  Failed Step: {fail_step[0].get('action')} on {fail_step[0].get('target')} - Error: {fail_step[0].get('error')}")

            report.append("\nSaved execution log to [plan_run_log.json](plan_run_log.json).")

        return "\n".join(report)

    except Exception as e:
        logger.exception("Error during validate_web_page execution")
        return f"Error executing validate_web_page: {str(e)}"

@tool
def validate_web_page(url: str, run_tests: bool = True) -> str:
    """Navigates to a URL, extracts UI elements using DOM and OCR, 
    generates a Playwright QA test plan, and optionally runs the test plan to verify interactions.
    
    Args:
        url: The absolute web page URL (e.g. 'https://google.com' or a local app URL like 'http://localhost:8501').
        run_tests: If True, executes the generated Playwright test plan and records execution logs. Defaults to True.
        
    Returns:
        A formatted text summary report of the UI elements found, test plan generated, and execution results.
    """
    if not VALIDATOR_AVAILABLE:
        return "Error: Validator dependencies (playwright, opencv-python, pytesseract) or validator files are missing."

    logger.info(f"Running validation on web page: {url}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run_validation_logic, url, run_tests)
        return future.result()
