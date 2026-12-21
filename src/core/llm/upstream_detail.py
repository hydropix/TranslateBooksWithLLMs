"""
When may the error text of an LLM server be shown to the API caller?

Error answers are useful ("model not found", "not enough memory"), but the web
API lets the caller choose the server, and the endpoint rules admit private
addresses on purpose (Ollama, LM Studio). On an instance other machines can
reach, repeating whatever that address answers would let a caller read internal
services through the application.

The text is therefore repeated only when one of these holds:

* the instance is reachable from its own machine only (loopback ``HOST`` and no
  ``ALLOWED_HOSTS``), or the call comes from the command line on such a setup;
* the operator, not a request, chose the server: a public provider, an entry of
  ``LLM_ENDPOINT_ALLOWLIST``, or an endpoint set where the web UI cannot write.

Otherwise callers see the HTTP status plus a fixed sentence for the common
causes, and the full text goes to the application log.
"""
import logging
from typing import Optional, Tuple
from urllib.parse import urlsplit

logger = logging.getLogger("llm.upstream")

_LOOPBACK = frozenset({'localhost', '127.0.0.1', '::1'})

# Hosts that are public LLM services, never an internal machine.
_PUBLIC_HOSTS = frozenset({'api.openai.com', 'integrate.api.nvidia.com'})

# (all of these phrases, fixed sentence). The sentence is ours, so matching
# never repeats anything the server said.
_KNOWN_CAUSES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (('more system memory',), "not enough memory to load the model"),
    (('out of memory',), "not enough memory to load the model"),
    (('no models loaded',), "no model is loaded on the server"),
    (('model', 'not loaded'), "no model is loaded on the server"),
    (('model', 'not found'), "the server does not know this model"),
    (('model', 'does not exist'), "the server does not know this model"),
)


def _origin(url: Optional[str]) -> Optional[Tuple[str, str, Optional[int]]]:
    if not url or '\\' in url:
        return None
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or '').rstrip('.')
        port = parts.port or {'http': 80, 'https': 443}.get(parts.scheme)
    except ValueError:
        return None
    return (parts.scheme, host, port) if host else None


def reachable_from_other_machines() -> bool:
    """True when the web server can be used from outside its own machine."""
    from src import config
    host = str(config.HOST or '').strip().lower().strip('[]').rstrip('.')
    return host not in _LOOPBACK or bool(str(config.ALLOWED_HOSTS or '').strip())


def may_show_upstream_text(endpoint: Optional[str]) -> bool:
    """Whether the text answered by ``endpoint`` may reach the API caller."""
    if not reachable_from_other_machines():
        return True
    origin = _origin(endpoint)
    if origin is None:
        return False
    from src import config
    if origin in {_origin(url) for url in config.operator_endpoints()}:
        return True
    host = origin[1]
    trusted = _PUBLIC_HOSTS | set(config.LLM_ENDPOINT_ALLOWLIST or ())
    return any(host == name or host.endswith('.' + name) for name in trusted)


def known_cause(text: Optional[str]) -> str:
    """Fixed sentence for a recognised failure, or ``''``."""
    lowered = (text or '').lower()
    for phrases, sentence in _KNOWN_CAUSES:
        if all(phrase in lowered for phrase in phrases):
            return sentence
    return ''


def describe_exception(error: BaseException) -> str:
    """Name a transport failure without quoting what the server sent.

    HTTP client exceptions embed the peer's status line or redirect target.
    """
    status = getattr(getattr(error, 'response', None), 'status_code', None)
    return f"HTTP {status}" if status else type(error).__name__
