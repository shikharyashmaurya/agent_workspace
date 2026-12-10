# ==============================================================================
#             UNIFIED AGENTIC WORKSPACE - DOCKERFILE
# ==============================================================================
# Builds a self-contained container including python runtime, Node.js (for npx),
# Tesseract-OCR, graphics libraries, and headless Playwright browser binaries.
# ==============================================================================

# Use official lightweight Python runtime
FROM python:3.11-slim

# Force stdout/stderr output streaming, UTF-8 stdio, and suppress interactive warnings
ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies:
# - git, curl, build tools
# - Tesseract-OCR (required for OCR visual scraper subsystem)
# - libgl1-mesa-glx, libglib2.0-0 (required for OpenCV graphic/image processing)
# - nodejs, npm (required for running npx-based external MCP servers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    nodejs \
    npm \
    && rm -rf /var/lib/apt/lists/*

# Copy python packages list
COPY requirements.txt .

# Install dependencies (caching layer)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install Playwright browser executables and their OS-level dependencies
RUN playwright install --with-deps chromium

# Copy remaining workspace files into container
COPY . .

# Expose ports for:
# - 8000: FastAPI Backend REST & SSE endpoint server
# - 8501: Streamlit Frontend browser dashboard client
EXPOSE 8000 8501

# Run the unified runner to start both services concurrently
CMD ["python", "run.py"]
