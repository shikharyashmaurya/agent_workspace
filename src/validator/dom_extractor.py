import os
import logging

logger = logging.getLogger('dom_extractor')
logger.setLevel(logging.INFO)

if not logger.handlers:
    validator_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(validator_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    handler = logging.FileHandler(os.path.join(log_dir, 'dom_extractor.log'), encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)



class DOMExtractor:
    """
    Extracts functional UI elements from a webpage using DOM.

    This is the foundation layer:
    - Identifies interactive elements (buttons, inputs, links, etc.)
    - Filters out invisible / non-usable elements
    - Captures geometry (bounding boxes)
    - Extracts useful attributes (text, placeholder, type, etc.)

    NOTE:
    This module is DOM-first. It does NOT depend on OCR.
    """

    def __init__(self, page):
        self.page = page

        # Only include selectors that represent real user interactions
        self.selectors = {
            "button": "button, input[type=submit], input[type=button], [role=button], [role=menuitem], [role=tab], [data-action]",
            "input": "input[type=text], input[type=email], input[type=password], input[type=search], input[name=q], textarea, [contenteditable=true]",
            "link": "a[href], [role=menuitem], [role=tab], [data-nav], [data-href]",
            "dropdown": "select",
            "form": "form",
            "clickable": "[onclick], [role=button], button, a[href], [data-action], [data-nav]"
        }

    def is_valid_element(self, el):
        """
        Filters out unusable elements.

        Conditions:
        - Must have non-zero size
        """

        try:
            box = self.get_bounding_box(el)
            if not box:
                logger.info("Element filtered: no bounding box")
                return False

            if box["width"] < 5 or box["height"] < 5:
                logger.info(f"Element filtered: too small ({box['width']}x{box['height']})")
                return False

            return True

        except Exception as e:
            logger.info(f"Element validation failed: {e}")
            return False

    def extract_attributes(self, el):
        """
        Extract useful attributes from element.

        These help later in:
        - labeling
        - classification
        - LLM reasoning
        """

        try:
            return {
                "type": el.get_attribute("type"),
                "name": el.get_attribute("name"),
                "placeholder": el.get_attribute("placeholder"),
                "value": el.get_attribute("value"),
                "aria_label": el.get_attribute("aria-label"),
                "role": el.get_attribute("role")
            }
        except Exception:
            return {}

    def extract_text(self, el, el_type=None):
        """
        Extract best possible human-visible label.

        Priority:
        1. aria-label / role for form elements
        2. form labels or direct text nodes
        3. innerText
        4. placeholder
        5. value
        """

        try:
            if el_type == "form":
                aria = el.get_attribute("aria-label")
                if aria:
                    return aria.strip()

                role = el.get_attribute("role")
                if role:
                    return role.strip()

                label_text = el.evaluate(
                    "el => el.querySelector('label')?.innerText?.trim() || ''"
                )
                if label_text:
                    return label_text

                direct_text = el.evaluate(
                    "el => Array.from(el.childNodes).filter(node => node.nodeType === Node.TEXT_NODE).map(node => node.textContent.trim()).filter(Boolean).join(' ')"
                )
                if direct_text:
                    return direct_text

                return ""

            text = el.inner_text().strip()
            if text:
                return text

            aria = el.get_attribute("aria-label")
            if aria:
                return aria.strip()

            placeholder = el.get_attribute("placeholder")
            if placeholder:
                return placeholder.strip()

            value = el.get_attribute("value")
            if value:
                return value.strip()

        except Exception:
            pass

        return ""

    def get_bounding_box(self, el):
        """Try Playwright bounding box, then fallback to DOM rect."""
        try:
            box = el.bounding_box()
            if box and box.get("width", 0) > 0 and box.get("height", 0) > 0:
                return box

            rect = el.evaluate("el => el.getBoundingClientRect().toJSON()")
            if rect and rect.get("width", 0) > 0 and rect.get("height", 0) > 0:
                logger.info(f"Bounding box fallback used: {rect}")
                return rect

        except Exception as e:
            logger.debug(f"Bounding box fallback failed: {e}")

        return None

    def get_element_data(self, el, el_type):
        """
        Convert a DOM node into structured data.
        """

        try:
            box = self.get_bounding_box(el)

            bbox = None
            if box:
                bbox = (
                    box["x"],
                    box["y"],
                    box["width"],
                    box["height"]
                )

            return {
                "type": el_type,
                "tag": el.evaluate("el => el.tagName").lower(),
                "text": self.extract_text(el, el_type),
                "attributes": self.extract_attributes(el),
                "bbox": bbox,
                "in_footer": el.evaluate('el => !!el.closest("footer, [role=\\"contentinfo\\"]")'),
                "element": el  # keep reference for later actions
            }

        except Exception as e:
            logger.debug(f"Failed to extract element data: {e}")
            return None

    def extract(self):
        """
        Main extraction method.

        Returns:
            List of structured functional elements.
        """

        results = []
        seen_nodes = set()

        logger.info("Starting DOM extraction...")

        for el_type, selector in self.selectors.items():
            try:
                nodes = self.page.query_selector_all(selector)
                logger.info(f"{el_type}: found {len(nodes)} nodes")
                if nodes:
                    tag = nodes[0].evaluate("el => el.tagName")
                    logger.info(f"{el_type}: first node tag: {tag}")

                valid_count = 0
                for node in nodes:
                    # Avoid duplicates (same node matching multiple selectors)
                    try:
                        node_id = node.evaluate(
                            "el => [el.tagName, el.id, el.name, el.getAttribute('aria-label'), el.getAttribute('role'), el.getAttribute('type'), el.getBoundingClientRect().x, el.getBoundingClientRect().y].join('|')"
                        )
                        if node_id in seen_nodes:
                            continue
                        seen_nodes.add(node_id)
                    except Exception as e:
                        logger.info(f"Node dedupe failed: {e}")

                    if el_type in ["input", "link", "button"]:
                        logger.info(f"{el_type} node debug branch entered")
                        try:
                            debug_info = node.evaluate("el => ({ tag: el.tagName, type: el.type || null, name: el.name || null, placeholder: el.placeholder || null, ariaLabel: el.getAttribute('aria-label'), role: el.getAttribute('role'), visible: el.offsetWidth > 0 || el.offsetHeight > 0 || el.getClientRects().length > 0, rect: el.getBoundingClientRect().toJSON() })")
                            logger.info(f"{el_type} node debug: {debug_info}")
                        except Exception as e:
                            logger.info(f"Node debug failed ({el_type}): {e}")

                    if not self.is_valid_element(node):
                        continue

                    valid_count += 1
                    data = self.get_element_data(node, el_type)

                    if data:
                        results.append(data)

                logger.info(f"{el_type}: {valid_count} valid elements added")

            except Exception as e:
                logger.warning(f"Selector failed ({el_type}): {e}")

        logger.info(f"DOM extraction complete. Elements found: {len(results)}")

        return results
