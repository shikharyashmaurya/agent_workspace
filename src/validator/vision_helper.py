
import pytesseract
import cv2
import logging
import os

logger = logging.getLogger('vision_helper')
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    validator_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(validator_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    handler = logging.FileHandler(os.path.join(log_dir, 'vision_helper.log'), encoding='utf-8')

    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)


class VisionHelper:
    """
    OCR-based text block extractor.

    Responsibilities:
    - Run OCR with multiple preprocessing strategies
    - Group words into meaningful text blocks
    - Return structured blocks (text + bbox)

    NOT responsible for:
    - Searching
    - Matching
    - Clicking
    """

    def __init__(self, y_threshold=10, gap_threshold=80, conf_threshold=40):
        self.y_threshold = y_threshold
        self.gap_threshold = gap_threshold
        self.conf_threshold = conf_threshold

        self.preprocessing_methods = [
            "normal", "grayscale", "binary", "denoise", "contrast"
        ]

    # -------------------------
    # Image preprocessing
    # -------------------------
    def preprocess_image(self, image_path, method="normal"):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        if method == "grayscale":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        elif method == "binary":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        elif method == "denoise":
            img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)

        elif method == "contrast":
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            img = cv2.merge([l, a, b])
            img = cv2.cvtColor(img, cv2.COLOR_LAB2BGR)

        return img

    # -------------------------
    # OCR extraction (multi-pass)
    # -------------------------
    def extract_words(self, image_path):
        all_words = []

        for method in self.preprocessing_methods:
            try:
                if method != "normal":
                    processed = self.preprocess_image(image_path, method)
                    temp_path = f"{image_path}.{method}.tmp.png"
                    cv2.imwrite(temp_path, processed)
                    try:
                        data = pytesseract.image_to_data(temp_path, output_type=pytesseract.Output.DICT)
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                else:
                    data = pytesseract.image_to_data(image_path, output_type=pytesseract.Output.DICT)

                for i in range(len(data["text"])):
                    text = data["text"][i].strip()
                    conf = int(data["conf"][i])

                    if text:
                        all_words.append({
                            "text": text,
                            "x": data["left"][i],
                            "y": data["top"][i],
                            "w": data["width"][i],
                            "h": data["height"][i],
                            "conf": conf,
                            "method": method
                        })

                logger.debug(f"OCR method '{method}' extracted words")

            except Exception as e:
                logger.warning(f"OCR failed for method '{method}': {e}")

        logger.info(f"Total raw OCR words: {len(all_words)}")
        return all_words

    # -------------------------
    # Group words into lines
    # -------------------------
    def group_words_into_lines(self, words):
        lines = []

        for word in words:
            placed = False

            for line in lines:
                wc = word["y"] + word["h"] / 2
                lc = line[0]["y"] + line[0]["h"] / 2

                if abs(wc - lc) < self.y_threshold:
                    line.append(word)
                    placed = True
                    break

            if not placed:
                lines.append([word])

        return lines

    # -------------------------
    # Split lines into segments
    # -------------------------
    def split_line_into_segments(self, line):
        line.sort(key=lambda w: w["x"])

        segments = []
        current = [line[0]]

        for i in range(1, len(line)):
            prev = line[i - 1]
            curr = line[i]

            gap = curr["x"] - (prev["x"] + prev["w"])

            if gap > self.gap_threshold:
                segments.append(current)
                current = [curr]
            else:
                current.append(curr)

        segments.append(current)
        return segments

    # -------------------------
    # Build text blocks
    # -------------------------
    def build_blocks(self, words):
        # filter high confidence
        words = [w for w in words if w["conf"] > self.conf_threshold]

        lines = self.group_words_into_lines(words)
        blocks = []

        for line in lines:
            segments = self.split_line_into_segments(line)

            for segment in segments:
                text = " ".join([w["text"] for w in segment]).strip()

                if len(text) < 2:
                    continue

                x1 = min(w["x"] for w in segment)
                y1 = min(w["y"] for w in segment)
                x2 = max(w["x"] + w["w"] for w in segment)
                y2 = max(w["y"] + w["h"] for w in segment)

                blocks.append({
                    "text": text,
                    "bbox": (x1, y1, x2 - x1, y2 - y1)
                })

        logger.info(f"Final text blocks: {len(blocks)}")
        return blocks

    # -------------------------
    # Public API
    # -------------------------
    def extract(self, image_path):
        """
        Full pipeline:
        image → OCR (multi-pass) → words → lines → segments → blocks
        """
        words = self.extract_words(image_path)
        blocks = self.build_blocks(words)
        return blocks
