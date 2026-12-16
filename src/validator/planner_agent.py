import json
import os
import re
from typing import Any, Dict, List, Optional, Set

MONTH_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b",
    re.IGNORECASE,
)

HAS_TEXT_RE = re.compile(r":has-text\((['\"])(.*?)\1\)")


class PlannerAgent:
    """
    Phase-1 Deterministic QA Test Plan Generator.

    100% Deterministic Engine (No LLM required):
    1. Loads extracted elements from elements.json.
    2. Cleans and deduplicates noisy or invisible elements.
    3. Builds deterministic selector candidates (IDs, names, aria-labels, placeholders, hrefs, text).
    4. Automatically infers action types (type, click, select) based on element metadata.
    5. Synthesizes realistic test input values (search, email, password, test value).
    6. Generates reliable post-action verification steps (verify_value, verify_visible).
    7. Deduplicates and formats executable test plans in JSON format.
    """

    def __init__(self, model: Optional[str] = None):
        self.model = model or "deterministic-engine"
        self._last_allowed_selectors: Optional[Set[str]] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load_elements(self, element_path: str = "elements.json") -> List[Dict[str, Any]]:
        with open(element_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and "elements" in data:
            data = data["elements"]

        if not isinstance(data, list):
            raise ValueError(
                "elements.json must contain a list of elements or an object with an 'elements' list"
            )

        return data

    def build_prompt(self, elements: List[Dict[str, Any]]) -> str:
        """Compatibility method returning formatted prompt string containing elements."""
        return f"QA test plan generator for Playwright.\nElements:\n{json.dumps(elements, indent=2)}"

    def generate(
        self,
        element_path: str = "elements.json",
        batch_size: int = 30
    ) -> str:
        """Generate executable test plan deterministically from elements.json."""
        elements = self.load_elements(element_path)
        elements = self.clean_elements(elements)
        elements = self.attach_selector_candidates(elements)

        allowed_selectors = self.build_allowed_selectors(elements)
        self._last_allowed_selectors = allowed_selectors

        plan = self.generate_plan_from_elements(elements)
        plan = self.dedupe_final_plan(plan)

        return json.dumps(plan, indent=2, ensure_ascii=False)

    def generate_and_save(
        self,
        output_path: str = "test_plan.json",
        input_path: str = "elements.json",
        batch_size: int = 30
    ) -> bool:
        """Generate test plan deterministically and save to JSON output file."""
        try:
            output = self.generate(
                element_path=input_path,
                batch_size=batch_size
            )

            try:
                parsed = json.loads(output)
            except Exception:
                return False

            if not isinstance(parsed, list) or not parsed:
                return False

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)

            print(f"Saved deterministic QA test plan to {output_path}. Total tests: {len(parsed)}")
            return True

        except Exception as e:
            print("Error: Failed to generate/save executable JSON test plan")
            print(f"Exception: {e}")
            return False

    # ------------------------------------------------------------------
    # Element cleanup & candidate matching
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_text(text: Any) -> str:
        if text is None:
            return ""

        text = str(text)
        text = " ".join(text.split())
        text = MONTH_DATE_RE.sub("", text)
        text = " ".join(text.split())
        return text.strip()

    @staticmethod
    def normalize_attrs(attrs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        attrs = dict(attrs or {})

        if "aria_label" in attrs and "aria-label" not in attrs:
            attrs["aria-label"] = attrs["aria_label"]

        if "aria-label" in attrs and "aria_label" not in attrs:
            attrs["aria_label"] = attrs["aria-label"]

        return attrs

    def element_key(self, el: Dict[str, Any]) -> tuple:
        attrs = self.normalize_attrs(el.get("attributes"))

        return (
            el.get("tag"),
            el.get("type"),
            el.get("role") or attrs.get("role"),
            attrs.get("aria-label") or attrs.get("aria_label"),
            attrs.get("id"),
            attrs.get("name"),
            attrs.get("placeholder"),
            attrs.get("href"),
            self.normalize_text(el.get("text")),
        )

    def clean_elements(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cleaned: List[Dict[str, Any]] = []
        seen = set()

        for raw in elements:
            if not isinstance(raw, dict):
                continue

            el = dict(raw)
            attrs = self.normalize_attrs(el.get("attributes"))

            el["attributes"] = attrs
            el["text"] = self.normalize_text(el.get("text"))

            if el.get("is_visible") is False or el.get("visible") is False:
                continue

            if el.get("disabled") is True or attrs.get("disabled") is True:
                continue

            key = self.element_key(el)

            if key in seen:
                continue

            seen.add(key)
            cleaned.append(el)

        return cleaned

    def clean_selector(self, selector: Optional[str]) -> Optional[str]:
        if not selector:
            return selector

        selector = str(selector).replace("\\n", " ").replace("\n", " ")
        selector = MONTH_DATE_RE.sub("", selector)
        selector = " ".join(selector.split())

        selector = selector.replace("inputtype=", "input[type=")
        selector = selector.replace("textarea[name=", "textarea[name=")

        return selector.strip()

    def canonical_selector(self, selector: Optional[str]) -> Optional[str]:
        selector = self.clean_selector(selector)
        if not selector:
            return selector

        def repl_has_text(match):
            value = self.normalize_text(match.group(2))
            return f":has-text('{value}')"

        selector = HAS_TEXT_RE.sub(repl_has_text, selector)
        selector = re.sub(r'\[([^=\]]+)="([^"]*)"\]', r"[\1='\2']", selector)
        return selector

    @staticmethod
    def quote_variants(prefix: str, value: str, suffix: str = "") -> List[str]:
        return [
            f'{prefix}"{value}"{suffix}',
            f"{prefix}'{value}'{suffix}",
        ]

    def selector_candidates_for_element(self, el: Dict[str, Any]) -> List[str]:
        attrs = self.normalize_attrs(el.get("attributes"))
        tag = str(el.get("tag") or "").strip().lower()
        text = self.normalize_text(el.get("text"))

        candidates: List[str] = []

        for candidate in el.get("selector_candidates") or []:
            if candidate and isinstance(candidate, str):
                candidates.append(candidate)

        aria = attrs.get("aria-label") or attrs.get("aria_label")
        el_id = attrs.get("id")
        name = attrs.get("name")
        placeholder = attrs.get("placeholder")
        href = attrs.get("href")
        role = el.get("role") or attrs.get("role")
        el_type = el.get("type") or attrs.get("type")

        if not tag:
            return []

        if aria:
            candidates.extend(self.quote_variants(f"{tag}[aria-label=", str(aria), "]"))

        if el_id:
            candidates.append(f"{tag}#{el_id}")

        if name:
            candidates.extend(self.quote_variants(f"{tag}[name=", str(name), "]"))

        if placeholder:
            candidates.extend(self.quote_variants(f"{tag}[placeholder=", str(placeholder), "]"))

        if tag == "input" and el_type:
            candidates.extend(self.quote_variants("input[type=", str(el_type), "]"))

        if tag == "a" and href:
            candidates.extend(self.quote_variants("a[href=", str(href), "]"))

        if text and len(text) <= 45:
            candidates.append(f"{tag}:has-text('{text}')")
            candidates.append(f'{tag}:has-text("{text}")')

        if tag == "a" and aria and (el.get("type") == "button" or role == "button"):
            candidates.extend(self.quote_variants("a[aria-label=", str(aria), "]"))

        final: List[str] = []
        seen = set()
        for item in candidates:
            item = self.clean_selector(item)
            if not item:
                continue
            for variant in {item, self.canonical_selector(item)}:
                if variant and variant not in seen:
                    seen.add(variant)
                    final.append(variant)

        return final

    def attach_selector_candidates(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        enriched: List[Dict[str, Any]] = []
        for raw in elements:
            el = dict(raw)
            candidates = self.selector_candidates_for_element(el)
            el["selector_candidates"] = candidates
            enriched.append(el)
        return enriched

    def build_allowed_selectors(self, elements: List[Dict[str, Any]]) -> Set[str]:
        allowed: Set[str] = set()
        for el in elements:
            for selector in self.selector_candidates_for_element(el):
                if selector:
                    allowed.add(selector)
                    canonical = self.canonical_selector(selector)
                    if canonical:
                        allowed.add(canonical)
        return allowed

    # ------------------------------------------------------------------
    # Deterministic Test Plan Generation Engine
    # ------------------------------------------------------------------
    def determine_test_value(self, el: Dict[str, Any], action: str) -> Optional[str]:
        if action not in {"type", "select"}:
            return None

        attrs = self.normalize_attrs(el.get("attributes"))
        name = str(attrs.get("name") or "").lower()
        aria = str(attrs.get("aria-label") or "").lower()
        placeholder = str(attrs.get("placeholder") or "").lower()
        el_type = str(el.get("type") or attrs.get("type") or "").lower()

        combined = f"{name} {aria} {placeholder} {el_type}"

        if "search" in combined or "q" in [name, aria]:
            return "test search"
        if "email" in combined:
            return "test@example.com"
        if "password" in combined or "pass" in combined:
            return "password123"

        if action == "select":
            options = attrs.get("options") or []
            if isinstance(options, list) and options:
                first_opt = options[0]
                if isinstance(first_opt, dict):
                    return str(first_opt.get("value") or first_opt.get("text") or "option1")
                return str(first_opt)
            return "option1"

        return "test value"

    def generate_plan_from_elements(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        plan: List[Dict[str, Any]] = []

        for el in elements:
            candidates = el.get("selector_candidates") or self.selector_candidates_for_element(el)
            if not candidates:
                continue

            target = candidates[0]
            tag = str(el.get("tag") or "").strip().lower()
            attrs = self.normalize_attrs(el.get("attributes"))
            el_type = str(el.get("type") or attrs.get("type") or "").lower()
            text = self.normalize_text(el.get("text"))
            aria = attrs.get("aria-label") or attrs.get("aria_label") or ""
            el_id = attrs.get("id") or ""
            name = attrs.get("name") or ""

            # Determine action
            if tag == "textarea":
                action = "type"
            elif tag == "select":
                action = "select"
            elif tag == "input":
                if el_type in {"submit", "button", "checkbox", "radio", "reset"}:
                    action = "click"
                else:
                    action = "type"
            else:
                action = "click"

            value = self.determine_test_value(el, action)

            # Build step list
            steps: List[Dict[str, Any]] = []
            step1 = {"action": action, "target": target}
            if value is not None:
                step1["value"] = value
            steps.append(step1)

            # Add verification step
            if action in {"type", "select"} and value is not None:
                steps.append({
                    "action": "verify_value",
                    "target": target,
                    "value": value
                })
            elif action == "click" and tag not in {"a", "form"} and len(text) <= 30 and text:
                steps.append({
                    "action": "verify_visible",
                    "target": target
                })

            label_name = text or aria or el_id or name or f"{tag} element"
            test_name = f"Test {label_name.strip()}"

            plan.append({
                "test_name": test_name,
                "steps": steps
            })

        return plan

    def dedupe_final_plan(self, plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cleaned: List[Dict[str, Any]] = []
        seen = set()

        for test in plan:
            if not isinstance(test, dict):
                continue

            test_name = self.normalize_text(test.get("test_name") or "Unnamed Test")
            steps = test.get("steps") or []

            if not isinstance(steps, list) or not steps:
                continue

            dedupe_key = json.dumps(steps, sort_keys=True, ensure_ascii=False)

            if dedupe_key in seen:
                continue

            seen.add(dedupe_key)
            cleaned.append({"test_name": test_name, "steps": steps})

        return cleaned


if __name__ == "__main__":
    planner = PlannerAgent()
    planner.generate_and_save(
        input_path="elements.json",
        output_path="test_plan.json"
    )
