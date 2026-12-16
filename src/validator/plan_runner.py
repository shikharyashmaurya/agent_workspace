import json
import os
import re
import sys
import time
import builtins
from pathlib import Path

from playwright.sync_api import sync_playwright, Error as PlaywrightError

# Redirect all print calls in this module to stderr to prevent corrupting stdio transport under MCP
def print(*args, **kwargs):
    kwargs.setdefault('file', sys.stderr)
    builtins.print(*args, **kwargs)


VALIDATOR_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PLAN_PATH = os.path.join(VALIDATOR_DIR, "test_plan.json")
DEFAULT_URL = "https://google.com"
DEFAULT_ARTIFACTS_DIR = os.path.join(VALIDATOR_DIR, "plan_artifacts")
DEFAULT_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
DEFAULT_ACCEPT_LANGUAGE = "en-US,en;q=0.9"


class TestPlanRunner:
    """
    Phase-2 runner with improvements:
    1. Supports verify_visible, verify_value, verify_text, verify_attribute, verify_url_contains.
    2. Keeps backward compatibility with old generic verify.
    3. Adds robust click fallback for unstable animated/re-rendered elements.
    4. Adds better selector fallback for aria-label links/buttons and normalized text.
    """

    def __init__(self, plan_path=DEFAULT_PLAN_PATH, url=DEFAULT_URL, headless=False, artifacts_dir=DEFAULT_ARTIFACTS_DIR):
        self.plan_path = plan_path
        self.url = url
        self.headless = headless
        self.user_agent = DEFAULT_USER_AGENT
        self.accept_language = DEFAULT_ACCEPT_LANGUAGE
        self.plan = self.load_plan(plan_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.run_log = []

    def load_plan(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Test plan not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and "plans" in data:
            data = data["plans"]

        if not isinstance(data, list):
            raise ValueError("Test plan must be a list or an object with a 'plans' list")

        return data

    def run(self):
        with sync_playwright() as playwright:
            slow_mo = 0 if self.headless else 500
            try:
                browser = playwright.chromium.launch(
                    channel="msedge",
                    headless=self.headless,
                    slow_mo=slow_mo
                )
            except Exception:
                browser = playwright.chromium.launch(
                    headless=self.headless,
                    slow_mo=slow_mo
                )

            context = browser.new_context(
                user_agent=self.user_agent,
                locale="en-US",
                viewport={"width": 1280, "height": 800},
                accept_downloads=False,
                extra_http_headers={"accept-language": self.accept_language},
                java_script_enabled=True,
            )
            self.apply_stealth(context)
            page = context.new_page()

            try:
                self.navigate_to_initial(page)
                self.save_full_screenshot(page, "initial.png")

                results = []
                for case_index, test_case in enumerate(self.plan, start=1):
                    result = self.run_test_case(page, test_case, case_index)
                    results.append(result)
                    print("")
                    try:
                        self.navigate_to_initial(page)
                    except PlaywrightError as e:
                        print(f"Warning: could not reset to initial URL: {e}")
                        try:
                            page.goto(self.url, wait_until="domcontentloaded", timeout=30000)
                        except Exception as recovery_error:
                            print(f"Failed to recover: {recovery_error}")
                            break

                self.save_run_log()
                self.print_summary(results)
                return results
            finally:
                context.close()
                browser.close()

    def run_test_case(self, page, test_case, case_index):
        test_name = test_case.get("test_name", "Unnamed Test")
        steps = test_case.get("steps", [])
        print(f"=== Test: {test_name}")

        case_result = {"test_name": test_name, "passed": True, "step_results": []}

        for index, step in enumerate(steps, start=1):
            action = step.get("action")
            target = step.get("target")
            value = step.get("value")
            step_id = f"case{case_index}_step{index}"
            screenshot_name = f"{self.sanitize_filename(test_name)}_{step_id}.png"
            screenshot_path = self.artifacts_dir / screenshot_name

            try:
                self.execute_step(page, action, target, value, step, test_name)
                self.save_step_screenshot(page, screenshot_path)
                step_result = {
                    "step": index,
                    "action": action,
                    "target": target,
                    "value": value,
                    "passed": True,
                    "screenshot": str(screenshot_path),
                }
                case_result["step_results"].append(step_result)
                print(f"  [PASS] {index}. {action} {target or value} -> screenshot: {screenshot_path}")
            except Exception as exc:
                failure_path = self.artifacts_dir / f"{self.sanitize_filename(test_name)}_{step_id}_fail.png"
                self.save_step_screenshot(page, failure_path)
                step_result = {
                    "step": index,
                    "action": action,
                    "target": target,
                    "value": value,
                    "passed": False,
                    "error": str(exc),
                    "screenshot": str(failure_path),
                }
                case_result["passed"] = False
                case_result["step_results"].append(step_result)
                print(f"  [FAIL] {index}. {action} {target or value}: {exc} -> screenshot: {failure_path}")
                break

        self.run_log.append(case_result)
        return case_result

    def execute_step(self, page, action, target, value, raw_step=None, test_name=None):
        raw_step = raw_step or {}

        if action == "click":
            self.click(page, target, test_name)
        elif action == "type":
            self.type(page, target, value)
        elif action == "verify":
            # Backward compatibility for old plans.
            self.verify(page, target, value, test_name)
        elif action == "verify_visible":
            self.verify_visible(page, target, test_name)
        elif action == "verify_value":
            self.verify_value(page, target, value, test_name)
        elif action == "verify_text":
            self.verify_text(page, target, value, test_name)
        elif action == "verify_attribute":
            self.verify_attribute(page, target, raw_step.get("attribute"), value, test_name)
        elif action == "verify_url_contains":
            self.verify_url_contains(page, value)
        elif action == "navigate":
            self.navigate(page, value)
        elif action == "select":
            self.select_option(page, target, value)
        else:
            raise ValueError(f"Unsupported action: {action}")

    # ------------------------------------------------------------------
    # Selector helpers
    # ------------------------------------------------------------------
    @staticmethod
    def css_text_value(value):
        return json.dumps(value)

    @staticmethod
    def normalize_text(value):
        return " ".join(str(value or "").split()).strip()

    def fallback_selectors(self, selector, text_hint=None):
        selectors = []
        if not selector:
            return selectors

        # aria-label fallback for both anchors and buttons.
        aria_match = re.fullmatch(r'([a-zA-Z0-9_-]+)?\[aria-label="([^"]+)"\]', selector or "")
        if aria_match:
            tag = aria_match.group(1) or ""
            label = aria_match.group(2).strip()
            text_values = [label]

            for prefix in ["Search for ", "Go to ", "Open ", "Visit ", "View ", "Use "]:
                if label.startswith(prefix):
                    text_values.append(label[len(prefix):].strip())

            if text_hint and str(text_hint).startswith("Test "):
                text_values.append(str(text_hint)[len("Test "):].strip())

            for text in text_values:
                text = self.normalize_text(text)
                if not text:
                    continue
                if tag:
                    selectors.append(f"{tag}:has-text({self.css_text_value(text)})")
                selectors.append(f":has-text({self.css_text_value(text)})")

        # Normalize has-text containing newline-heavy values.
        has_text_match = re.search(r":has-text\('(.+)'\)", selector)
        if has_text_match:
            raw_text = has_text_match.group(1)
            normalized = self.normalize_text(raw_text.replace("\\n", " "))
            if normalized and normalized != raw_text:
                selectors.append(selector.replace(raw_text, normalized))

        # If text has a keyboard shortcut or date appended, try the first meaningful part.
        text_match = re.search(r":has-text\('(.+)'\)", selector)
        if text_match:
            raw_text = text_match.group(1).replace("\\n", " ")
            short_text = re.sub(
                r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b",
                "",
                raw_text,
                flags=re.IGNORECASE,
            )
            short_text = self.normalize_text(short_text)
            if short_text and short_text != raw_text:
                selectors.append(selector.replace(text_match.group(1), short_text))

        # Deduplicate while preserving order.
        out = []
        seen = set()
        for s in selectors:
            if s not in seen and s != selector:
                seen.add(s)
                out.append(s)
        return out

    def find_visible_locator(self, page, selector, action_name, text_hint=None):
        if not selector:
            raise ValueError(f"Missing target selector for {action_name} action")

        selectors = [selector] + self.fallback_selectors(selector, text_hint)
        hidden_only_selectors = []

        for candidate_selector in selectors:
            locator = page.locator(candidate_selector)
            try:
                count = locator.count()
            except Exception:
                continue

            if count == 0:
                continue

            for index in range(count):
                candidate = locator.nth(index)
                try:
                    if candidate.is_visible(timeout=700):
                        return candidate
                except Exception:
                    continue

            hidden_only_selectors.append(candidate_selector)

        if hidden_only_selectors:
            raise ValueError(f"{action_name.title()} target matched only hidden elements: {', '.join(hidden_only_selectors)}")

        raise ValueError(f"{action_name.title()} target not found: {selector}")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def click(self, page, selector, text_hint=None):
        locator = self.find_visible_locator(page, selector, "click", text_hint)
        locator.scroll_into_view_if_needed(timeout=5000)
        locator.wait_for(state="visible", timeout=5000)

        try:
            locator.click(timeout=7000)
        except Exception:
            try:
                locator.click(timeout=7000, force=True)
            except Exception:
                box = locator.bounding_box()
                if not box:
                    raise
                page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)

        time.sleep(0.5)

    def type(self, page, selector, text):
        if text is None:
            raise ValueError("Missing value for type action")

        locator = self.find_visible_locator(page, selector, "type")
        locator.fill("")
        locator.type(str(text), delay=50)
        time.sleep(0.5)

    def verify(self, page, selector, expected, text_hint=None):
        # Backward-compatible generic verification.
        if expected is None:
            raise ValueError("Missing expected value for verify action")

        element = self.find_visible_locator(page, selector, "verify", text_hint)
        start_time = time.time()

        while True:
            actual_text = element.text_content() or ""
            actual_attr = element.get_attribute("aria-label") or ""
            is_value_element = element.evaluate("el => ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName)")
            actual_value = element.input_value() if is_value_element else ""

            if str(expected) in actual_text or str(expected) in actual_attr or str(expected) in actual_value:
                return

            if (time.time() - start_time) * 1000 > 4000:
                raise AssertionError(
                    f"Expected '{expected}' not found in element text, aria-label, or value "
                    f"('{actual_text}' / '{actual_attr}' / '{actual_value}')."
                )

            time.sleep(0.2)

    def verify_visible(self, page, selector, text_hint=None):
        locator = self.find_visible_locator(page, selector, "verify_visible", text_hint)
        locator.wait_for(state="visible", timeout=5000)

    def verify_value(self, page, selector, expected, text_hint=None):
        if expected is None:
            raise ValueError("Missing expected value for verify_value action")
        locator = self.find_visible_locator(page, selector, "verify_value", text_hint)
        actual = locator.input_value()
        if str(expected) not in actual:
            raise AssertionError(f"Expected value '{expected}', got '{actual}'")

    def verify_text(self, page, selector, expected, text_hint=None):
        if expected is None:
            raise ValueError("Missing expected value for verify_text action")
        locator = self.find_visible_locator(page, selector, "verify_text", text_hint)
        actual = locator.text_content() or ""
        if str(expected) not in actual:
            raise AssertionError(f"Expected text '{expected}', got '{actual}'")

    def verify_attribute(self, page, selector, attribute, expected, text_hint=None):
        if not attribute:
            raise ValueError("Missing attribute for verify_attribute action")
        if expected is None:
            raise ValueError("Missing expected value for verify_attribute action")
        locator = self.find_visible_locator(page, selector, "verify_attribute", text_hint)
        actual = locator.get_attribute(attribute) or ""
        if str(expected) not in actual:
            raise AssertionError(f"Expected attribute '{attribute}' to contain '{expected}', got '{actual}'")

    def verify_url_contains(self, page, expected):
        if expected is None:
            raise ValueError("Missing expected value for verify_url_contains action")
        page.wait_for_timeout(1000)
        if str(expected) not in page.url:
            raise AssertionError(f"Expected URL to contain '{expected}', got '{page.url}'")

    def navigate(self, page, url):
        if not url:
            raise ValueError("Missing URL for navigate action")
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        time.sleep(1)

    def select_option(self, page, selector, value):
        if value is None:
            raise ValueError("Missing value for select action")
        locator = self.find_visible_locator(page, selector, "select")
        locator.select_option(str(value))
        time.sleep(0.5)

    # ------------------------------------------------------------------
    # Browser/utilities
    # ------------------------------------------------------------------
    def apply_stealth(self, context):
        stealth_js = """
            Object.defineProperty(navigator, 'webdriver', { get: () => false, configurable: true });
            window.navigator.chrome = { runtime: {} };
            Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
            Object.defineProperty(navigator, 'plugins', { get: () => [1, 2, 3, 4, 5] });
            const originalQuery = window.navigator.permissions.query;
            window.navigator.permissions.query = (parameters) =>
                parameters.name === 'notifications'
                    ? Promise.resolve({ state: Notification.permission })
                    : originalQuery(parameters);
        """
        context.add_init_script(stealth_js)

    def save_full_screenshot(self, page, filename):
        path = self.artifacts_dir / filename
        page.screenshot(path=str(path), full_page=True)
        print(f"Saved full-page screenshot: {path}")
        return path

    def save_step_screenshot(self, page, path):
        try:
            page.screenshot(path=str(path), full_page=True)
        except Exception as exc:
            print(f"Warning: failed to save screenshot {path}: {exc}")
        return path

    def navigate_to_initial(self, page):
        print(f"Resetting browser to initial URL: {self.url}")
        page.goto(self.url, wait_until="domcontentloaded", timeout=30000)
        time.sleep(2)

    def save_run_log(self, path=None):
        log_path = Path(path) if path else self.artifacts_dir / "plan_run_log.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.run_log, f, indent=2, ensure_ascii=False)
        print(f"Saved run log: {log_path}")
        return log_path

    def sanitize_filename(self, value):
        safe = str(value).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")
        return "".join(c for c in safe if c.isalnum() or c in "._-")[:100]

    def print_summary(self, results):
        passed = sum(1 for item in results if item["passed"])
        total = len(results)
        print("\n=== Test Plan Summary ===")
        print(f"Passed: {passed}/{total}")
        for result in results:
            status = "PASS" if result["passed"] else "FAIL"
            print(f"- {result['test_name']}: {status}")


def main():
    plan_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PLAN_PATH
    url = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_URL
    headless = os.getenv("HEADLESS", "false").lower() == "true"

    runner = TestPlanRunner(plan_path=plan_path, url=url, headless=headless)
    runner.run()


if __name__ == "__main__":
    main()
