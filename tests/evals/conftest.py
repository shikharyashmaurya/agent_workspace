import os
import sys
import pytest
from dotenv import load_dotenv

# Ensure application root and src directory are in Python sys.path
agent_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src_dir = os.path.join(agent_root, "src")

if agent_root not in sys.path:
    sys.path.insert(0, agent_root)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Load environment variables from src/.env
env_path = os.path.join(src_dir, ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)

def pytest_addoption(parser):
    parser.addoption(
        "--run-llm-eval",
        action="store_true",
        default=False,
        help="Execute live LLM tool calling evaluation suite against rotatable API keys."
    )

def pytest_configure(config):
    config.addinivalue_line("markers", "llm_eval: Mark test as requiring live LLM API execution")

# Import DeepEval base model and key manager
from deepeval.models import DeepEvalBaseLLM
from key_manager import get_rotatable_llm, key_manager

# Set initial active API key for DeepEval internal components
try:
    initial_key = key_manager.get_next_available_key()
    os.environ["OPENAI_API_KEY"] = initial_key.api_key
    if initial_key.base_url:
        os.environ["OPENAI_BASE_URL"] = initial_key.base_url
    elif initial_key.provider == "groq":
        os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"
except Exception:
    pass

class KeyManagerDeepEvalLLM(DeepEvalBaseLLM):
    """Custom DeepEval LLM wrapper leveraging multi-provider key rotation from key_manager."""
    
    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self.model_name = model_name

    def load_model(self):
        return get_rotatable_llm(model_name=self.model_name, temperature=0.0)

    def _sync_active_key(self):
        """Sync active rotated key into environment for internal DeepEval framework metrics."""
        try:
            active_key = key_manager.get_next_available_key()
            os.environ["OPENAI_API_KEY"] = active_key.api_key
            if active_key.base_url:
                os.environ["OPENAI_BASE_URL"] = active_key.base_url
            elif active_key.provider == "groq":
                os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"
        except Exception:
            pass

    def generate(self, prompt: str) -> str:
        self._sync_active_key()
        llm = get_rotatable_llm(model_name=self.model_name, temperature=0.0)
        res = llm.invoke(prompt)
        return getattr(res, "content", str(res))

    async def a_generate(self, prompt: str) -> str:
        self._sync_active_key()
        llm = get_rotatable_llm(model_name=self.model_name, temperature=0.0)
        res = await llm.ainvoke(prompt)
        return getattr(res, "content", str(res))

    def get_model_name(self) -> str:
        return self.model_name

# Session-wide rotatable judge model instance
rotatable_eval_llm = KeyManagerDeepEvalLLM()

@pytest.fixture(scope="session")
def eval_llm():
    """Provides rotatable judge LLM for DeepEval metrics."""
    return rotatable_eval_llm

@pytest.fixture(scope="session")
def sample_eval_queries():
    """Provides standard benchmark user queries across agent subsystems."""
    return {
        "web_search": "Find the latest updates on quantum computing breakthroughs in 2026.",
        "math": "Calculate the square root of 144 multiplied by 15.",
        "csv": "Profile dataset sales_data.csv and run PCA anomaly detection.",
        "vault": "Retrieve saved system design concepts from memory vault.",
        "plot": "Generate a line chart plotting monthly active users over time.",
        "weather": "What is the weather forecast in Tokyo today?",
        "youtube": "Summarize the key takeaways from this video URL https://youtube.com/watch?v=example",
        "validate": "Validate webpage https://example.com and check for broken navigation buttons."
    }
