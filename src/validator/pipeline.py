import os
import logging
import json
import time

try:
    from .dom_extractor import DOMExtractor
    from .vision_helper import VisionHelper
    from .element_builder import ElementBuilder
except ImportError:
    from dom_extractor import DOMExtractor
    from vision_helper import VisionHelper
    from element_builder import ElementBuilder

logger = logging.getLogger('pipeline')
logger.setLevel(logging.INFO)

if not logger.handlers:
    validator_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(validator_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    handler = logging.FileHandler(os.path.join(log_dir, 'pipeline.log'), encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)


class UIPipeline:
    """
    Orchestrates:
    DOM → Vision → Element Builder

    This is the glue layer.
    """

    def __init__(self, page):
        self.page = page

        self.dom_extractor = DOMExtractor(page)
        self.vision_helper = VisionHelper()
        self.element_builder = ElementBuilder()

    def capture_screenshot(self, path):
        """
        Capture full page screenshot
        """
        self.page.wait_for_load_state("networkidle")
        time.sleep(1)  # allow UI to stabilize

        self.page.screenshot(path=path, full_page=True)
        logger.info(f"Screenshot saved: {path}")

        return path

    def run(self, screenshot_path=None):
        """
        Full pipeline execution
        """
        if screenshot_path is None:
            validator_dir = os.path.dirname(os.path.abspath(__file__))
            screenshot_path = os.path.join(validator_dir, "screen.png")

        logger.info("Starting UI Pipeline...")

        # Step 1: Screenshot
        screenshot_path = self.capture_screenshot(screenshot_path)

        # Step 2: DOM extraction
        dom_elements = self.dom_extractor.extract()
        logger.info(f"DOM elements: {len(dom_elements)}")

        # Step 3: Vision extraction
        vision_blocks = self.vision_helper.extract(screenshot_path)
        logger.info(f"Vision blocks: {len(vision_blocks)}")

        # Step 4: Build final elements
        final_elements = self.element_builder.build(dom_elements, vision_blocks)

        logger.info(f"Final structured elements: {len(final_elements)}")

        return final_elements

    def run_and_save(self, output_path, screenshot_path=None):
        """
        Run pipeline and save results
        """
        elements = self.run(screenshot_path)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(elements, f, indent=2)

        logger.info(f"Saved elements to {output_path}")

        return elements


