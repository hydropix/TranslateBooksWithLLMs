"""
Classification of provider error messages.

Providers report a prompt that does not fit the model's context window as a
plain HTTP error, so the only signal is the error text. Raising
ContextOverflowError makes the pipeline split the chunk and retry, which is
wasted (and billed) work when the error is really about credentials, credits
or rate limits. This module holds the one keyword list every provider uses.
"""

import re
from typing import Iterable, Optional

# Phrases that, in practice, only appear in context-overflow errors
# (OpenAI, vLLM, llama.cpp, LM Studio, Ollama, Mistral, DeepSeek, Gemini,
# OpenRouter, Anthropic-compatible gateways). Deliberately no bare
# "context", "length", "max_tokens", "exceeds" or "truncate": those also
# appear in auth, quota and parameter-validation errors.
CONTEXT_OVERFLOW_KEYWORDS = (
    "context_length",
    "context length",
    "maximum context",
    "context window",
    "context size",
    "exceed_context",
    "token limit",
    "too many tokens",
    "reduce the length",
    "input too long",
    "input is too long",
    "prompt too long",
    "prompt is too long",
    "maximum input",
    "input token count",
    "too large for model",
)

# Statuses that are never a context overflow, whatever the body says:
# auth (401/403), billing (402) and rate limiting (429).
NEVER_OVERFLOW_STATUSES = frozenset({401, 402, 403, 429})


def is_context_overflow_error(
    message: Optional[str],
    status_code: Optional[int] = None,
    extra_keywords: Iterable[str] = (),
) -> bool:
    """Whether an error means the prompt exceeded the model's context window.

    Args:
        message: Error text (exception string and/or response body).
        status_code: HTTP status when known. 401/402/403/429 always return
            False, so an auth, credit or rate-limit error is never mistaken
            for an overflow (which would trigger repeated chunk splitting).
        extra_keywords: Provider-specific phrases, checked like the shared ones.
    """
    if status_code in NEVER_OVERFLOW_STATUSES:
        return False
    text = str(message or "").lower()
    if not text:
        return False
    return any(keyword in text for keyword in CONTEXT_OVERFLOW_KEYWORDS) or any(
        keyword.lower() in text for keyword in extra_keywords
    )


# Error codes that mean "no credit left", whatever the HTTP status: OpenAI
# answers 429 for an unpaid account, which no wait can clear.
_CREDIT_ERROR_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached"})

# Gemini rejects a bad key with a 400 INVALID_ARGUMENT.
_BAD_KEY_PHRASES = ("api key not valid", "api_key_invalid", "api key expired")

# A 403 is also how a gateway refuses one text (moderation, web firewall), so
# it only counts as an account problem when the answer says so.
_FORBIDDEN_ACCOUNT_PHRASES = (
    "api key", "api_key", "permission", "key limit", "credit", "balance", "billing",
    "does not have access", "not supported in your", "unsupported_country",
)
_FORBIDDEN_CONTENT_PHRASES = ("moderation", "flagged", "content policy", "content_policy", "safety")


# Codes naming an unknown model, and whole sentences that say it without its name.
_UNKNOWN_MODEL_CODES = frozenset({"model_not_found", "invalid_model", "invalid_model_id"})
_UNKNOWN_MODEL_SENTENCES = frozenset({
    "model not found", "model not exist", "model does not exist", "invalid model",
})


def is_model_refusal(message: Optional[str], model: str, status_code: Optional[int],
                     error_code: Optional[str] = None, body: str = "") -> bool:
    """Whether the server says that it does not have the requested ``model``.

    Only a 400, 404 or 410 answer counts: an outage (5xx) or a rate limit may
    quote the same words and still pass. The sentence must name the requested
    model or be exactly one of the known ones, since a bare 404 is also how a
    wrong address answers.
    """
    if status_code not in (400, 404, 410):
        return False
    if (error_code or "").lower() in _UNKNOWN_MODEL_CODES:
        return True
    text = str(message or "").strip().lower().rstrip(".!")
    if text in _UNKNOWN_MODEL_SENTENCES:
        return True
    # LiteLLM routes "openai/name" and reports the error about "name".
    names = {name for name in (model.lower(), model.lower().partition("/")[2]) if name}
    quote = r"""(?:\\?[`'"])?"""
    name = f"{quote}(?:{'|'.join(re.escape(n) for n in sorted(names))}){quote}"
    return re.search(
        rf"\bmodels?(?: |/|: ?){name} (?:is |was )?"
        rf"(?:not found|does not exist|has reached its end of life)"
        rf"|\b(?:invalid|unknown) model(?: name| id| identifier)?:? {name}(?![\w:/-])"
        # Anthropic (through LiteLLM), then NVIDIA NIM, which names no model.
        rf"|not_found_error.{{0,60}}\bmodel: {name}(?![\w:/-])"
        rf"|\bfunction '[\w-]+': not found for account",
        f"{text}\n{str(body or '').lower()}") is not None


def access_refusal(message: Optional[str], status_code: Optional[int],
                   error_code: Optional[str] = None) -> str:
    """Why the provider refuses this account, or ``""`` when it does not.

    Only failures that every other request with the same key would meet too.
    """
    text = f"{message or ''} {error_code or ''}".lower()
    if status_code == 402 or any(code in text for code in _CREDIT_ERROR_CODES):
        return "insufficient credits"
    if status_code == 401:
        return "invalid API key"
    if status_code == 400 and any(phrase in text for phrase in _BAD_KEY_PHRASES):
        return "invalid API key"
    if (status_code == 403 and any(p in text for p in _FORBIDDEN_ACCOUNT_PHRASES)
            and not any(p in text for p in _FORBIDDEN_CONTENT_PHRASES)):
        return "access denied for this key or model"
    return ""
