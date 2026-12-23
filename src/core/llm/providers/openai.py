"""
OpenAI-compatible provider.

Works with the official OpenAI API and every OpenAI-compatible endpoint
(llama.cpp, LM Studio, vLLM, NVIDIA NIM, ...). The wire format and request
loop are shared (see ``openai_chat.OpenAIChatProvider``); this module only
adds endpoint normalisation, the local-server thinking switches and context
size detection.
"""

import ipaddress
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import urlsplit

from src.config import OLLAMA_NUM_CTX

from ..base import LLMRequest
from ..exceptions import LLMClientConfigError, ProviderError
from ..policy import RetryPolicy
from ..utils.context_detection import ContextDetector
from .openai_chat import OpenAIChatProvider

# How servers name the parameter when they reject it. Older Ollama versions
# answer "invalid reasoning value: 'none'" without the parameter's name.
_REASONING_REJECTION_RE = re.compile(r"reasoning[ _]?(?:effort|value)", re.IGNORECASE)

# Same private names and shared range (Tailscale) as the web UI's endpoint rules.
_PRIVATE_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".intranet",
                     ".corp", ".private", ".ts.net")
_SHARED_ADDRESS_SPACE = ipaddress.ip_network("100.64.0.0/10")


class OpenAICompatibleProvider(OpenAIChatProvider):
    """OpenAI-compatible API provider (llama.cpp, LM Studio, vLLM, OpenAI, NIM, ...)."""

    ENDPOINT_FROM_REQUEST = True
    DISPLAY_NAME = ""  # provider_name is used ("openai", "openai-compatible", "nim")
    STATUS_HINTS = {
        404: "unknown model or wrong endpoint path (expected .../v1/chat/completions)",
    }

    def __init__(self, api_endpoint: str, model: str,
                 api_key: Optional[Union[str, List[str]]] = None,
                 context_window: int = OLLAMA_NUM_CTX, log_callback: Optional[Callable] = None,
                 provider_name: str = "openai-compatible",
                 *,
                 retry_policy: Optional[RetryPolicy] = None,
                 temperature: Optional[float] = None,
                 reasoning_effort: Optional[str] = None):
        # No key pool for keyless local servers (llama.cpp, LM Studio, vLLM).
        super().__init__(
            api_key=api_key, model=model, api_endpoint=self._normalize_endpoint(api_endpoint),
            provider_name=provider_name, context_window=context_window,
            retry_policy=retry_policy, temperature=temperature, reasoning_effort=reasoning_effort, log_callback=log_callback,
        )
        self._detected_context_size: Optional[int] = None
        self._context_detector = ContextDetector()

    def _is_official_openai_endpoint(self) -> bool:
        """Check if the endpoint is the official OpenAI API."""
        return "api.openai.com" in (self.api_endpoint or "")

    def _is_local_endpoint(self) -> bool:
        """Check if the endpoint is a local server (llama.cpp, vLLM, LM Studio, etc.)."""
        endpoint = self.api_endpoint or ""
        return "localhost" in endpoint or "127.0.0.1" in endpoint

    def _is_self_hosted_endpoint(self) -> bool:
        """Check if the endpoint is on this machine or on the private network."""
        try:
            host = (urlsplit(self.api_endpoint or "").hostname or "").rstrip(".")
        except ValueError:
            return False
        if not host:
            return False
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            # A name without a dot (localhost, a Docker service) is never public.
            return "." not in host or host.endswith(_PRIVATE_SUFFIXES)
        return (address.is_loopback or address.is_private
                or (address.version == 4 and address in _SHARED_ADDRESS_SPACE))

    @staticmethod
    def _normalize_endpoint(endpoint: str) -> str:
        """
        Trim pasted API endpoints and expand OpenAI-compatible /v1 URLs.

        Adds '/chat/completions' when the URL ends with '/v1' or '/v1/':
        - http://localhost:11434/v1 -> http://localhost:11434/v1/chat/completions
        - https://api.example.com/v1/ -> https://api.example.com/v1/chat/completions
        Preserve other endpoint paths.
        """
        if not endpoint:
            return endpoint
        endpoint = endpoint.strip().rstrip('/')
        if not endpoint:
            raise LLMClientConfigError("The OpenAI-compatible API endpoint must be a non-empty URL.")
        if endpoint.endswith('/v1'):
            return endpoint + '/chat/completions'
        return endpoint

    def _response_context_limit(self, request: LLMRequest) -> int:
        return request.context_window or self.context_window or 0

    async def _fixed_params(self, request: LLMRequest) -> Dict[str, Any]:
        # Thinking switches only for local servers (llama.cpp, vLLM,
        # LM Studio); the official API and cloud gateways (NIM) reject them.
        # No top-level "thinking" key: strict servers such as Unsloth Studio
        # validate it as an object and reject a boolean with HTTP 400 (#339).
        if not self._is_official_openai_endpoint() and self._is_local_endpoint():
            thinking = bool(self._chosen_effort())
            return {
                "enable_thinking": thinking,
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
        return {}

    def _sends_local_reasoning_effort(self) -> bool:
        """Whether ``reasoning_effort`` is added for a self-hosted model.

        LM Studio ignores the ``enable_thinking`` switches and only obeys
        ``reasoning_effort``. OpenAI's own reasoning models (behind a local
        gateway) are already handled by the base class.
        """
        return (self._is_self_hosted_endpoint()
                and not self.model.startswith(self.REASONING_MODELS))

    async def _optional_params(self, request: LLMRequest) -> Dict[str, Any]:
        params = await super()._optional_params(request)
        if self._sends_local_reasoning_effort():
            params["reasoning_effort"] = self._chosen_effort() or "none"
        return params

    async def _retry_without_optional_params(self, error: ProviderError,
                                             request: LLMRequest) -> bool:
        """Drop ``reasoning_effort`` alone when a self-hosted server rejects it.

        It is dropped rather than stepped down to "minimal" or "low": on a
        server without an Off level those would turn reasoning on. It has its
        own retry, so the other optional parameters keep theirs.
        """
        optional = request.state.get("optional") or {}
        if "reasoning_effort" in optional and self._sends_local_reasoning_effort():
            text = f"{error.message} {error.body}"
            named = bool(_REASONING_REJECTION_RE.search(text))
            unnamed = (error.status_code in (400, 422)
                       and not any(name in text for name in optional))
            if (named and error.status_code in (400, 422, 500)) or unnamed:
                effort = self._chosen_effort_in(optional, ["reasoning_effort"])
                if named:
                    self._stop_if_strict(request.model, effort,
                                         f"the server rejected it ({self._error_detail(error)})")
                    self._rejected_optional.setdefault(request.model, set()).add("reasoning_effort")
                else:
                    request.state["effort_ruled_out"] = effort
                self._log("llm_params_rejected",
                          f"⚠️ [{self.display_name}] HTTP {error.status_code} for '{request.model}'; "
                          f"retrying without reasoning_effort{self._effort_note(effort)}",
                          level=logging.INFO)
                request.state["optional"] = {
                    k: v for k, v in optional.items() if k != "reasoning_effort"}
                return True
        return await super()._retry_without_optional_params(error, request)

    async def get_model_context_size(self) -> int:
        """Query server to get model's context size using ContextDetector."""
        if self._detected_context_size:
            return self._detected_context_size

        client = await self._get_client()
        ctx = await self._context_detector.detect(
            client=client,
            model=self.model,
            endpoint=self.api_endpoint,
            api_key=self.api_key,
            log_callback=self.log_callback
        )

        self._detected_context_size = ctx
        return ctx
