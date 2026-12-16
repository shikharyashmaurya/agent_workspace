
import os
import sys
import time

from playwright.sync_api import sync_playwright
try:
    from .pipeline import UIPipeline
    from .planner_agent import PlannerAgent
except ImportError:
    from pipeline import UIPipeline
    from planner_agent import PlannerAgent

DEFAULT_URL = "https://google.com/"
DEFAULT_WAIT_SELECTOR = "body"
DEFAULT_TIMEOUT = 20000


def load_env(path=".env"):
    if not os.path.exists(path):
        return

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if key and value and key not in os.environ:
                os.environ[key] = value


load_env()


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    wait_selector = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_WAIT_SELECTOR

    with sync_playwright() as p:
        browser = None

        try:
            print("Trying to launch Microsoft Edge...")
            browser = p.chromium.launch(channel="msedge", headless=True)
            # browser = p.chromium.launch(channel="msedge", headless=False)

        except Exception as edge_error:
            print("Microsoft Edge launch failed.")
            print(f"Reason: {edge_error}")
            print("Falling back to bundled Chromium...")

            try:
                browser = p.chromium.launch(headless=True)

            except Exception as chromium_error:
                print("Bundled Chromium launch also failed.")
                print(f"Reason: {chromium_error}")
                raise

        page = browser.new_page()

        print(f"Navigating to: {url}")
        try:
            page.goto(url, timeout=DEFAULT_TIMEOUT, wait_until="domcontentloaded")
        except Exception as e:
            print(f"Warning: page.goto timed out after {DEFAULT_TIMEOUT}ms: {e}")
            print("Continuing with whatever content loaded so far.")

        try:
            page.wait_for_load_state("networkidle", timeout=DEFAULT_TIMEOUT)
        except Exception as e:
            print(f"Warning: networkidle wait timed out after {DEFAULT_TIMEOUT}ms: {e}")
            print("Proceeding without full network idle.")

        try:
            page.wait_for_selector(wait_selector, timeout=DEFAULT_TIMEOUT)
        except Exception as e:
            print(f"Warning: selector '{wait_selector}' did not appear within {DEFAULT_TIMEOUT}ms: {e}")
            print("Continuing anyway; this may be fine for complex web apps.")

        time.sleep(2)  # extra wait for dynamic content

        validator_dir = os.path.dirname(os.path.abspath(__file__))
        elements_path = os.path.join(validator_dir, "elements.json")
        screenshot_path = os.path.join(validator_dir, "screen.png")
        test_plan_path = os.path.join(validator_dir, "test_plan.json")

        pipeline = UIPipeline(page)
        elements = pipeline.run_and_save(elements_path, screenshot_path)

        print("Final Elements:")
        for el in elements:
            print(el)

        try:
            planner = PlannerAgent()
            print("Generating QA test plan (deterministic engine)...")
            success = planner.generate_and_save(output_path=test_plan_path, input_path=elements_path)
            if success:
                print(f"Saved test plan to {test_plan_path}")
            else:
                print("PlannerAgent failed to generate a valid test plan.")
        except Exception as e:
            print(f"PlannerAgent failed: {e}")

        browser.close()

if __name__ == "__main__":
    main()

