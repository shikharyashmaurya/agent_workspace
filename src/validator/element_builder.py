import os
import logging
import math

logger = logging.getLogger('element_builder')
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    validator_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(validator_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    handler = logging.FileHandler(os.path.join(log_dir, 'element_builder.log'), encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)



class ElementBuilder:
    """
    Combines DOM elements and OCR text blocks into structured UI elements.

    Responsibilities:
    - Match vision blocks to DOM elements
    - Assign labels to elements
    - Deduplicate overlapping elements
    - Classify element types
    - Assign importance scores
    """

    def __init__(self, distance_threshold=120, iou_threshold=0.5):
        self.distance_threshold = distance_threshold
        self.iou_threshold = iou_threshold

    # -------------------------
    # Geometry helpers
    # -------------------------
    def center(self, bbox):
        x, y, w, h = bbox
        return (x + w / 2, y + h / 2)

    def distance(self, boxA, boxB):
        ax, ay = self.center(boxA)
        bx, by = self.center(boxB)
        return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2)

    def iou(self, boxA, boxB):
        ax, ay, aw, ah = boxA
        bx, by, bw, bh = boxB

        xA = max(ax, bx)
        yA = max(ay, by)
        xB = min(ax + aw, bx + bw)
        yB = min(ay + ah, by + bh)

        inter = max(0, xB - xA) * max(0, yB - yA)
        union = aw * ah + bw * bh - inter + 1e-6

        return inter / union

    # -------------------------
    # Label assignment
    # -------------------------
    def assign_label(self, dom_element, vision_blocks):
        """
        Assign best label to DOM element using:
        - DOM text
        - Nearby OCR blocks
        """

        # Priority 1: DOM text
        if dom_element["text"]:
            return dom_element["text"]

        best_text = ""
        best_score = float("inf")

        for block in vision_blocks:
            dist = self.distance(dom_element["bbox"], block["bbox"])

            if dist < best_score and dist < self.distance_threshold:
                best_score = dist
                best_text = block["text"]

        return best_text

    # -------------------------
    # Importance scoring
    # -------------------------
    def get_importance(self, el_type):
        if el_type in ["button", "input"]:
            return 3
        if el_type in ["form", "modal"]:
            return 4
        if el_type in ["link"]:
            return 2
        return 1

    def clean_text(self, text):
        if isinstance(text, str):
            return text.strip()
        return text

    def clean_attributes(self, attrs):
        cleaned = {}
        for key, value in (attrs or {}).items():
            if value is None:
                continue
            if isinstance(value, str):
                normalized = value.strip()
                if normalized == "":
                    continue
                cleaned[key] = normalized
            else:
                cleaned[key] = value
        return cleaned

    def is_unimportant_link(self, dom_element):
        """Return True for low-value UI links we can ignore gracefully."""
        if dom_element["type"] != "link":
            return False

        text = dom_element.get("text", "") or ""
        if not text:
            return True

        language_links = {
            "हिन्दी",
            "বাংলা",
            "తెలుగు",
            "मराठी",
            "தமிழ்",
            "ગુજરાતી",
            "ಕನ್ನಡ",
            "മലയാളം",
            "ਪੰਜਾਬੀ"
        }

        if text in language_links:
            return True

        if len(text) <= 6 and all(ord(ch) > 127 for ch in text):
            return True

        return False

    def is_unimportant_form(self, dom_element):
        """Return True for generic form containers that should be ignored."""
        if dom_element["type"] != "form":
            return False

        text = (dom_element.get("text") or "").strip()
        if not text:
            return True

        generic_labels = {
            "search",
            "form",
            "search form",
            "query",
            "search box",
            "find"
        }

        if text.lower() in generic_labels:
            return True

        role = (dom_element.get("attributes", {}).get("role") or "").strip().lower()
        if role == "search" and not dom_element.get("attributes", {}).get("aria_label"):
            return True

        return False

    def is_footer_element(self, dom_element):
        """Return True for elements that are part of the page footer."""
        if dom_element.get("in_footer"):
            return True

        if dom_element.get("tag") == "footer":
            return True

        role = (dom_element.get("attributes", {}).get("role") or "").strip().lower()
        if role == "contentinfo":
            return True

        return False

    # -------------------------
    # Deduplication
    # -------------------------
    def deduplicate(self, elements):
        final = []
        seen_signatures = set()

        for el in elements:
            signature = (
                el.get("type", ""),
                el.get("tag", ""),
                el.get("text", ""),
                round(el["bbox"][0], 2),
                round(el["bbox"][1], 2),
                round(el["bbox"][2], 2),
                round(el["bbox"][3], 2),
                tuple(sorted((el.get("attributes") or {}).items()))
            )

            if signature in seen_signatures:
                continue

            duplicate = False
            for f in final:
                if self.iou(el["bbox"], f["bbox"]) > self.iou_threshold:
                    duplicate = True
                    break

            if not duplicate:
                final.append(el)
                seen_signatures.add(signature)

        return final

    # -------------------------
    # Build final elements
    # -------------------------
    def build(self, dom_elements, vision_blocks):
        """
        Main pipeline:
        DOM + Vision → structured elements
        """

        results = []

        logger.info(f"Building elements: DOM={len(dom_elements)}, Vision={len(vision_blocks)}")

        for dom in dom_elements:
            if not dom["bbox"]:
                continue
            if self.is_unimportant_link(dom):
                logger.info(f"Dropping unimportant link: {dom.get('text', '')}")
                continue
            if self.is_unimportant_form(dom):
                logger.info(f"Dropping unimportant form: {dom.get('text', '')}")
                continue
            if self.is_footer_element(dom):
                logger.info(f"Dropping footer element: {dom.get('text', '')}")
                continue
            try:
                label = self.clean_text(self.assign_label(dom, vision_blocks))
                attributes = self.clean_attributes(dom.get("attributes", {}))

                element = {
                    "type": dom["type"],
                    "tag": dom["tag"],
                    "text": label,
                    "bbox": dom["bbox"],
                    "importance": self.get_importance(dom["type"])
                }
                if attributes:
                    element["attributes"] = attributes

                results.append(element)

            except Exception as e:
                logger.debug(f"Element build failed: {e}")
                continue

        # Deduplicate overlapping elements
        results = self.deduplicate(results)

        logger.info(f"Final elements count: {len(results)}")

        return results
