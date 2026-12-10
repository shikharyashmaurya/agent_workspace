import os
import time
import logging
from typing import List, Dict, Any, Optional, Iterator
from langchain_core.language_models.chat_models import BaseChatModel

# Load .env file automatically
def _auto_load_dotenv():
    try:
        from dotenv import load_dotenv
        load_dotenv()
        current_dir = os.path.dirname(os.path.abspath(__file__))
        while current_dir != os.path.dirname(current_dir):
            env_path = os.path.join(current_dir, ".env")
            if os.path.exists(env_path):
                load_dotenv(env_path)
                break
            current_dir = os.path.dirname(current_dir)
    except ImportError:
        current_dir = os.getcwd()
        env_path = os.path.join(current_dir, ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ[k.strip()] = v.strip()

_auto_load_dotenv()

logger = logging.getLogger("agent_system")

class APIKey:
    def __init__(self, provider: str, api_key: str, model: str, name: str, base_url: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.name = name  # Human-readable name like "Groq-Key-1"
        self.base_url = base_url
        self.status = "active"  # "active", "exhausted", "invalid"
        self.exhausted_at = 0.0
        self.last_tested = 0.0

    def is_available(self, cooldown_seconds: float) -> bool:
        if self.status == "invalid":
            return False
        if self.status == "exhausted":
            elapsed = time.time() - self.exhausted_at
            if elapsed > cooldown_seconds:
                logger.info(f"Cooldown completed for {self.name}. Resetting status to active.")
                self.status = "active"
                return True
            return False
        return True

    def get_time_until_reset(self, cooldown_seconds: float) -> float:
        if self.status != "exhausted":
            return 0.0
        elapsed = time.time() - self.exhausted_at
        remaining = cooldown_seconds - elapsed
        return max(0.0, remaining)


class AllKeysExhaustedError(Exception):
    def __init__(self, message: str, reset_info: str):
        super().__init__(message)
        self.reset_info = reset_info


class KeyManager:
    """Production Multi-Provider LLM Key Manager with round-robin rotation, cooldowns, and automatic failover."""

    def __init__(self):
        # Read key cooldown from env (default 24 hours)
        try:
            self.cooldown_seconds = float(os.getenv("KEY_COOLDOWN_HOURS", "24")) * 3600
        except ValueError:
            self.cooldown_seconds = 24 * 3600

        self.keys: List[APIKey] = []
        self.provider_indices: Dict[str, int] = {}
        self._load_keys()

    def _parse_comma_separated_keys(self, plural_env_name: str, singular_env_name: str) -> List[str]:
        keys = []
        plural_val = os.getenv(plural_env_name, "").strip()
        if plural_val:
            keys.extend([k.strip() for k in plural_val.split(",") if k.strip()])
        
        singular_val = os.getenv(singular_env_name, "").strip()
        if singular_val:
            # Also split singular variable in case the user specified multiple comma-separated keys there
            for k in [s.strip() for s in singular_val.split(",") if s.strip()]:
                if k not in keys:
                    keys.append(k)

        # Check indexed keys (e.g. GROQ_API_KEY_1, GROQ_API_KEY_2)
        for idx in range(1, 10):
            k = os.getenv(f"{singular_env_name}_{idx}", "").strip()
            if k and k not in keys:
                keys.append(k)

        return keys

    def _load_keys(self):
        self.keys.clear()

        # 1. Groq Keys (Prioritized first)
        groq_keys = self._parse_comma_separated_keys("GROQ_API_KEYS", "GROQ_API_KEY")
        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        for i, key in enumerate(groq_keys, 1):
            self.keys.append(APIKey(
                provider="groq",
                api_key=key,
                model=groq_model,
                name=f"Groq-Key-{i}"
            ))

        # 2. Gemini Keys
        gemini_keys = self._parse_comma_separated_keys("GEMINI_API_KEYS", "GEMINI_API_KEY")
        gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        for i, key in enumerate(gemini_keys, 1):
            self.keys.append(APIKey(
                provider="gemini",
                api_key=key,
                model=gemini_model,
                name=f"Gemini-Key-{i}"
            ))

        # 3. OpenAI Keys
        openai_keys = self._parse_comma_separated_keys("OPENAI_API_KEYS", "OPENAI_API_KEY")
        openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        for i, key in enumerate(openai_keys, 1):
            self.keys.append(APIKey(
                provider="openai",
                api_key=key,
                model=openai_model,
                name=f"OpenAI-Key-{i}"
            ))

        # 4. Anthropic Keys
        anthropic_keys = self._parse_comma_separated_keys("ANTHROPIC_API_KEYS", "ANTHROPIC_API_KEY")
        anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        for i, key in enumerate(anthropic_keys, 1):
            self.keys.append(APIKey(
                provider="anthropic",
                api_key=key,
                model=anthropic_model,
                name=f"Anthropic-Key-{i}"
            ))

        # 5. HuggingFace Fallback Keys
        hf_keys = self._parse_comma_separated_keys("HF_TOKENS", "HF_TOKEN")
        hf_model = os.getenv("HF_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
        hf_base_url = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
        for i, key in enumerate(hf_keys, 1):
            self.keys.append(APIKey(
                provider="huggingface",
                api_key=key,
                model=hf_model,
                name=f"HF-Key-{i}",
                base_url=hf_base_url
            ))

        logger.info(f"KeyManager initialized with {len(self.keys)} total keys.")

    def get_status_report(self) -> str:
        report = []
        report.append("=" * 60)
        report.append(f"{'API KEY ROTATION STATUS DASHBOARD':^60}")
        report.append("=" * 60)
        report.append(f"{'Key Name':<18} | {'Provider':<12} | {'Status':<10} | {'Reset / Info':<18}")
        report.append("-" * 60)
        
        for key in self.keys:
            if key.status == "active":
                status_str = "ACTIVE"
                info_str = "Ready for use"
            elif key.status == "exhausted":
                status_str = "EXHAUSTED"
                rem_seconds = key.get_time_until_reset(self.cooldown_seconds)
                hours = int(rem_seconds // 3600)
                minutes = int((rem_seconds % 3600) // 60)
                info_str = f"Resets in {hours}h {minutes}m"
            else:
                status_str = "INVALID"
                info_str = "Key rejected by API"
            
            report.append(f"{key.name:<18} | {key.provider:<12} | {status_str:<10} | {info_str:<18}")
            
        report.append("=" * 60)
        return "\n".join(report)

    def get_next_available_key(self, preferred_provider: Optional[str] = None) -> APIKey:
        providers = ["groq", "gemini", "openai", "anthropic", "huggingface"]
        if preferred_provider and preferred_provider in providers:
            providers.remove(preferred_provider)
            providers.insert(0, preferred_provider)

        for provider in providers:
            provider_keys = [k for k in self.keys if k.provider == provider]
            n = len(provider_keys)
            if n == 0:
                continue

            current_idx = self.provider_indices.get(provider, 0)
            for i in range(n):
                cand_idx = (current_idx + i) % n
                key = provider_keys[cand_idx]
                if key.is_available(self.cooldown_seconds):
                    self.provider_indices[provider] = (cand_idx + 1) % n
                    return key
        
        resets = []
        for key in self.keys:
            if key.status == "exhausted":
                rem_seconds = key.get_time_until_reset(self.cooldown_seconds)
                hours = int(rem_seconds // 3600)
                minutes = int((rem_seconds % 3600) // 60)
                resets.append(f"- {key.name} resets in {hours}h {minutes}m")
            elif key.status == "invalid":
                resets.append(f"- {key.name} is INVALID (please update in .env)")
        
        reset_info = "\n".join(resets) if resets else "No keys configured. Please add keys to your .env file."
        msg = "All configured API keys are currently exhausted or invalid!"
        raise AllKeysExhaustedError(msg, reset_info)

    def mark_exhausted(self, key: APIKey):
        logger.warning(f"API key {key.name} ({key.provider}) marked as EXHAUSTED.")
        key.status = "exhausted"
        key.exhausted_at = time.time()

    def mark_invalid(self, key: APIKey):
        logger.error(f"API key {key.name} ({key.provider}) marked as INVALID.")
        key.status = "invalid"

    def test_key_health(self, key: APIKey) -> bool:
        """Test a key's health using a tiny prompt to avoid wasting tokens."""
        if key.status == "invalid":
            return False
            
        logger.info(f"Testing health of key {key.name} ({key.provider})...")
        try:
            test_llm = self.instantiate_llm(key, temperature=0.0, streaming=False)
            test_llm.invoke("hi")
            logger.info(f"Key {key.name} successfully verified as working.")
            key.status = "active"
            return True
        except Exception as e:
            err_str = str(e).lower()
            if _is_auth_error(err_str):
                logger.error(f"Test call failed with authentication error: {e}")
                self.mark_invalid(key)
            elif _is_client_payload_error(err_str):
                logger.warning(f"Test call failed with non-retryable payload/model error: {e}")
            elif _is_rate_limit_or_server_overload(err_str):
                logger.warning(f"Test call failed with rate limit/transient error: {e}")
                self.mark_exhausted(key)
            else:
                logger.warning(f"Test call failed with transient error: {e}")
                self.mark_exhausted(key)
            return False,

    def instantiate_llm(self, key: APIKey, temperature: float = 0.0, streaming: bool = True, **kwargs) -> BaseChatModel:
        """Instantiates the actual LangChain Chat Model for the given APIKey."""
        kwargs = kwargs.copy()
        
        if key.provider == "groq":
            from langchain_groq import ChatGroq
            return ChatGroq(
                model=key.model,
                temperature=temperature,
                api_key=key.api_key,
                streaming=streaming,
                **kwargs
            )
        elif key.provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=key.model,
                temperature=temperature,
                api_key=key.api_key,
                streaming=streaming,
                **kwargs
            )
        elif key.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=key.model,
                temperature=temperature,
                api_key=key.api_key,
                streaming=streaming,
                **kwargs
            )
        elif key.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI
            kwargs.pop("response_format", None)
            if "model_kwargs" in kwargs:
                kwargs["model_kwargs"] = kwargs["model_kwargs"].copy()
                kwargs["model_kwargs"].pop("response_format", None)
                if not kwargs["model_kwargs"]:
                    kwargs.pop("model_kwargs")
            
            return ChatGoogleGenerativeAI(
                model=key.model,
                temperature=temperature,
                google_api_key=key.api_key,
                streaming=streaming,
                **kwargs
            )
        elif key.provider == "huggingface":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=key.model,
                temperature=temperature,
                api_key=key.api_key,
                base_url=key.base_url,
                streaming=streaming,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown provider: {key.provider}")


def _is_auth_error(err_str: str) -> bool:
    auth_terms = [
        "401", "403", "api_key", "api key", "invalid_api_key", "invalid key",
        "authentication", "unauthorized", "access denied", "access_denied",
        "permission_denied", "forbidden"
    ]
    return any(term in err_str for term in auth_terms)


def _is_client_payload_error(err_str: str) -> bool:
    payload_terms = [
        "404", "not_found", "model_not_found", "invalid_request_error",
        "invalid_argument", "bad_request", "400", "context_length_exceeded",
        "maximum context length", "invalid payload", "unsupported_parameter",
        "invalid_value"
    ]
    return any(term in err_str for term in payload_terms)


def _is_rate_limit_or_server_overload(err_str: str) -> bool:
    if _is_client_payload_error(err_str) or _is_auth_error(err_str):
        return False

    rate_limit_and_transient_terms = [
        "quota", "limit", "exhausted", "429", "resource_exhausted", "too_many_requests",
        "ratelimit", "rate_limit", "exceeded your current quota",
        "503", "502", "504", "500", "unavailable", "high demand",
        "overloaded", "connection", "timeout", "service_unavailable",
        "spikes in demand", "try again later", "servererror", "internal_error",
        "internal error", "api_error", "bad gateway", "gateway timeout"
    ]
    return any(term in err_str for term in rate_limit_and_transient_terms)


key_manager = KeyManager()


class RotatableLLMWrapper:
    """Wrapper class that mimics LangChain chat models and handles automatic failover key rotation."""
    
    def __init__(self, temperature: float = 0.0, streaming: bool = True, tools: Optional[List[Any]] = None, preferred_provider: Optional[str] = None, **kwargs):
        self.temperature = temperature
        self.streaming = streaming
        self.tools = tools or []
        self.preferred_provider = preferred_provider
        self.model_kwargs = kwargs
        
    def bind_tools(self, tools: List[Any], **kwargs):
        return RotatableLLMWrapper(
            temperature=self.temperature,
            streaming=self.streaming,
            tools=tools,
            preferred_provider=self.preferred_provider,
            **{**self.model_kwargs, **kwargs}
        )

    def _execute_with_rotation(self, operation_fn):
        while True:
            active_key = key_manager.get_next_available_key(preferred_provider=self.preferred_provider)
            logger.info(f"Using API Key: {active_key.name} for LLM call.")
            
            try:
                llm = key_manager.instantiate_llm(
                    key=active_key,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    **self.model_kwargs
                )
                if self.tools:
                    llm = llm.bind_tools(self.tools)
                return operation_fn(llm)
            except Exception as e:
                err_str = str(e).lower()
                if _is_auth_error(err_str):
                    logger.error(f"LLM call failed with authentication error on key {active_key.name}: {e}")
                    key_manager.mark_invalid(active_key)
                    continue
                elif _is_client_payload_error(err_str):
                    logger.error(f"LLM call failed with non-retryable client payload/model error on key {active_key.name}: {e}")
                    raise e
                elif _is_rate_limit_or_server_overload(err_str):
                    logger.warning(f"LLM call failed with rate limit/transient error on key {active_key.name}: {e}")
                    key_manager.mark_exhausted(active_key)
                    continue
                else:
                    logger.exception(f"Unexpected error encountered during LLM invocation using key {active_key.name}: {e}")
                    raise e

    async def _execute_with_rotation_async(self, operation_fn):
        while True:
            active_key = key_manager.get_next_available_key(preferred_provider=self.preferred_provider)
            logger.info(f"Using API Key: {active_key.name} for async LLM call.")
            
            try:
                llm = key_manager.instantiate_llm(
                    key=active_key,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    **self.model_kwargs
                )
                if self.tools:
                    llm = llm.bind_tools(self.tools)
                return await operation_fn(llm)
            except Exception as e:
                err_str = str(e).lower()
                if _is_auth_error(err_str):
                    logger.error(f"LLM call failed with authentication error on key {active_key.name}: {e}")
                    key_manager.mark_invalid(active_key)
                    continue
                elif _is_client_payload_error(err_str):
                    logger.error(f"LLM call failed with non-retryable client payload/model error on key {active_key.name}: {e}")
                    raise e
                elif _is_rate_limit_or_server_overload(err_str):
                    logger.warning(f"LLM call failed with rate limit/transient error on key {active_key.name}: {e}")
                    key_manager.mark_exhausted(active_key)
                    continue
                else:
                    logger.exception(f"Unexpected error encountered during LLM invocation using key {active_key.name}: {e}")
                    raise e

    def invoke(self, input, config=None, **kwargs):
        def _invoke(llm):
            return llm.invoke(input, config=config, **kwargs)
        return self._execute_with_rotation(_invoke)

    async def ainvoke(self, input, config=None, **kwargs):
        async def _ainvoke(llm):
            return await llm.ainvoke(input, config=config, **kwargs)
        return await self._execute_with_rotation_async(_ainvoke)

    def stream(self, input, config=None, **kwargs):
        while True:
            active_key = key_manager.get_next_available_key(preferred_provider=self.preferred_provider)
            logger.info(f"Using API Key: {active_key.name} for streaming call.")
            
            try:
                llm = key_manager.instantiate_llm(
                    key=active_key,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    **self.model_kwargs
                )
                if self.tools:
                    llm = llm.bind_tools(self.tools)
                
                stream_gen = llm.stream(input, config=config, **kwargs)
                first_chunk = next(stream_gen)
            except StopIteration:
                return
            except Exception as e:
                err_str = str(e).lower()
                if _is_auth_error(err_str):
                    logger.error(f"Stream start failed with auth error on key {active_key.name}: {e}")
                    key_manager.mark_invalid(active_key)
                    continue
                elif _is_client_payload_error(err_str):
                    logger.error(f"Stream start failed with client payload error on key {active_key.name}: {e}")
                    raise e
                elif _is_rate_limit_or_server_overload(err_str):
                    logger.warning(f"Stream start failed with rate limit/transient error on key {active_key.name}: {e}")
                    key_manager.mark_exhausted(active_key)
                    continue
                else:
                    raise
            
            yield first_chunk
            try:
                for chunk in stream_gen:
                    yield chunk
            except Exception as e:
                logger.error(f"Mid-stream error on key {active_key.name}: {e}")
                err_str = str(e).lower()
                if _is_rate_limit_or_server_overload(err_str):
                    key_manager.mark_exhausted(active_key)
                raise
            return

    async def astream(self, input, config=None, **kwargs):
        while True:
            active_key = key_manager.get_next_available_key(preferred_provider=self.preferred_provider)
            logger.info(f"Using API Key: {active_key.name} for async streaming call.")
            
            try:
                llm = key_manager.instantiate_llm(
                    key=active_key,
                    temperature=self.temperature,
                    streaming=self.streaming,
                    **self.model_kwargs
                )
                if self.tools:
                    llm = llm.bind_tools(self.tools)
                
                stream_gen = llm.astream(input, config=config, **kwargs)
                first_chunk = await anext(stream_gen)
            except StopAsyncIteration:
                return
            except Exception as e:
                err_str = str(e).lower()
                if _is_auth_error(err_str):
                    logger.error(f"Stream start failed with auth error on key {active_key.name}: {e}")
                    key_manager.mark_invalid(active_key)
                    continue
                elif _is_client_payload_error(err_str):
                    logger.error(f"Stream start failed with client payload error on key {active_key.name}: {e}")
                    raise e
                elif _is_rate_limit_or_server_overload(err_str):
                    logger.warning(f"Stream start failed with rate limit/transient error on key {active_key.name}: {e}")
                    key_manager.mark_exhausted(active_key)
                    continue
                else:
                    raise
            
            yield first_chunk
            try:
                async for chunk in stream_gen:
                    yield chunk
            except Exception as e:
                logger.error(f"Mid-stream error on key {active_key.name}: {e}")
                err_str = str(e).lower()
                if _is_rate_limit_or_server_overload(err_str):
                    key_manager.mark_exhausted(active_key)
                raise
            return


def get_rotatable_llm(temperature: float = 0.0, streaming: bool = True, preferred_provider: Optional[str] = None, **kwargs) -> RotatableLLMWrapper:
    """Returns a rotatable model wrapper that handles failover automatically across configured keys."""
    return RotatableLLMWrapper(temperature=temperature, streaming=streaming, preferred_provider=preferred_provider, **kwargs)
