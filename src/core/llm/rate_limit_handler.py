"""
Centralized HTTP 429 handling with API key rotation support.

Used by cloud LLM providers to deduplicate the rate-limit retry/backoff logic
that was previously copy-pasted across all providers (gemini, openai-compatible,
openrouter, mistral, deepseek, poe).

Behavior on 429:
    1. Compute wait time from response headers (Retry-After or X-RateLimit-Reset)
    2. Mark the failed key as throttled in the pool
    3. If another key is available: rotate without sleeping (caller's next
       acquire() returns the new key)
    4. Else if rate-limit budget remains and the wait is short: sleep until
       the next key becomes available
    5. Else: raise RateLimitError to trigger upstream auto-pause

Rate-limit handling has its own budget, separate from the caller's transient
retry counter (MAX_TRANSLATION_ATTEMPTS): rotating to a spare key must never
consume a retry attempt, otherwise large pools exhaust the retry loop before
trying every key (issue #217).

wait_for_request_slot() is the proactive side: it spaces this process's
request attempt starts per provider (REQUEST_INTERVAL) to help stay within a
requests-per-minute quota.
"""

import asyncio
import logging
import math
import re
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Callable, Dict, Mapping, Optional

from .exceptions import RateLimitError
from .key_pool import KeyPool

logger = logging.getLogger("llm.rate_limit")

# Slack subtracted before rounding a remaining cooldown up to whole seconds
# (see handle_rate_limit). Far above float error, far below anything a server
# would notice.
_CEIL_TOLERANCE_S = 1e-6

# Longest wait, in seconds, slept inside a request: a one-minute quota window
# plus some clock skew. Beyond it the job pauses, which keeps the work saved
# and the stop button responsive.
MAX_IN_REQUEST_WAIT = 65

_DURATION_RE = re.compile(r"(?:\d+(?:\.\d+)?(?:ms|s|m|h|d))+")
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}


def is_retryable_http_status(status_code: int) -> bool:
    """Whether an HTTP status is worth retrying with the same request.

    Client errors (4xx) are caused by the request itself and won't succeed on a
    retry: 404 (model retired/unknown), 400 (bad request), 401/403 (auth), 402
    (billing). Retrying them only wastes time and floods the log. Two exceptions
    are transient: 408 (request timeout, the server gave up waiting) and 429
    (rate limit, handled separately via handle_rate_limit()).

    Server errors (5xx) and anything else are treated as transient and retryable.
    """
    if status_code in (408, 429):
        return True
    return not (400 <= status_code < 500)


def parse_wait_seconds(value: object) -> Optional[float]:
    """Seconds to wait described by a rate-limit header value, None if unreadable.

    Accepts a number of seconds ("12.5"), a duration ("1m30s", "250ms"), an
    HTTP date, and a Unix timestamp in seconds or milliseconds (told apart
    from a delay by its size).
    """
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        pass
    else:
        if not math.isfinite(number):
            return None
        if number >= 1e11:
            return number / 1000 - time.time()
        return number - time.time() if number >= 1e9 else number
    lowered = text.lower()
    if _DURATION_RE.fullmatch(lowered):
        return sum(float(n) * _UNIT_SECONDS[unit] for n, unit in _DURATION_PART_RE.findall(lowered))
    try:
        return parsedate_to_datetime(text).timestamp() - time.time()
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def compute_wait_time(headers: Mapping[str, str], attempt: int) -> int:
    """Derive a wait time in seconds from a 429 response.

    Priority:
        1. Retry-After header — standard
        2. X-RateLimit-Reset header — used by OpenRouter (UTC ms timestamp)
        3. Exponential backoff fallback: min(2 ** (attempt + 2), 60)

    See parse_wait_seconds() for the accepted formats. The hint is returned
    in full, however long: the caller decides whether to sleep or to pause.

    httpx returns case-insensitive headers, but we check both casings to stay
    robust against plain dict mocks in tests.

    Returns:
        Wait time in whole seconds (rounded up), always >= 1.
    """
    for name in ("Retry-After", "X-RateLimit-Reset"):
        seconds = parse_wait_seconds(headers.get(name) or headers.get(name.lower()))
        if seconds is not None:
            return max(math.ceil(seconds - _CEIL_TOLERANCE_S), 1)

    return min(2 ** (attempt + 2), 60)


def rate_limit_budget(pool_size: int, max_attempts: int) -> int:
    """Max number of 429 responses tolerated for a single request.

    One rotation per key in the pool, plus the same number of sleep-waits a
    single-key setup historically got (max_attempts - 1). Past this budget we
    raise RateLimitError even if a key has recovered in the meantime — it is
    the guard against an unbounded rotate loop when keys recover quickly but
    the provider keeps answering 429.
    """
    return pool_size + max_attempts - 1


async def handle_rate_limit(
    pool: KeyPool,
    failed_key: str,
    response_headers: Mapping[str, str],
    rate_limit_events: int,
    max_attempts: int,
    log_callback: Optional[Callable] = None,
) -> None:
    """Mark a key throttled, rotate if possible, sleep if needed, raise if exhausted.

    Caller pattern — `rate_limit_events` is a counter the caller owns, separate
    from its transient-retry counter, so rotations never consume retry attempts:

        if response.status_code == 429:
            rate_limit_events += 1
            await handle_rate_limit(
                self._key_pool, current_key, response.headers,
                rate_limit_events, MAX_TRANSLATION_ATTEMPTS, self.log_callback,
            )
            continue  # without consuming a transient-retry attempt

    Args:
        pool: KeyPool to update.
        failed_key: The key that just received a 429.
        response_headers: Headers from the 429 response.
        rate_limit_events: 1-based count of 429s handled for the current
            request, across all keys (caller increments before each call).
        max_attempts: MAX_TRANSLATION_ATTEMPTS; only used to size the
            rate-limit budget (see rate_limit_budget()).
        log_callback: Optional structured logging callback (key, message).

    Returns:
        None — caller should `continue` the retry loop after this returns.

    Raises:
        RateLimitError: Once `rate_limit_events` exceeds the budget, i.e. every
            key got its rotation and the sleep-waits are spent, or right away
            when no key recovers within MAX_IN_REQUEST_WAIT.
    """
    wait_time = compute_wait_time(response_headers, rate_limit_events - 1)
    await pool.mark_throttled(failed_key, time.monotonic() + wait_time)

    provider = pool.provider_name
    failed_idx = pool.index_of(failed_key)
    pool_size = pool.size
    budget = rate_limit_budget(pool.live_size, max_attempts)

    if rate_limit_events >= budget:
        raise RateLimitError(
            f"{provider} rate limit persisted after {rate_limit_events} "
            f"429 response(s) across {pool_size} key(s)",
            retry_after=wait_time,
            provider=provider,
        )

    # Fast path: another key is ready, rotate without sleeping.
    if pool_size > 1 and await pool.has_available():
        _log(
            log_callback,
            "llm_key_rotated",
            f"🔄 [{provider}] key #{failed_idx}/{pool_size} rate-limited "
            f"(retry-after {wait_time}s), rotating to next key",
        )
        return

    # All keys throttled (or single-key pool) — wait for the earliest recovery.
    remaining = await pool.time_until_next_available()
    # Round up: the cooldown is measured from a monotonic timestamp, so a
    # 7 s Retry-After reads as 6.99... a moment later. Truncating would retry
    # up to a second before the server allows it. The tolerance absorbs float
    # error: when the clock has not ticked since mark_throttled() (Windows
    # ticks every ~15 ms), (now + 7) - now can come out as 7.00000000000001,
    # which a bare ceil() turns into an 8 s sleep.
    sleep_for = max(math.ceil(remaining - _CEIL_TOLERANCE_S) if remaining > 0 else wait_time, 1)
    if sleep_for > MAX_IN_REQUEST_WAIT:
        raise RateLimitError(
            f"{provider} asks to wait {sleep_for}s before the next request "
            f"({pool_size} key(s) rate-limited)",
            retry_after=sleep_for,
            provider=provider,
        )
    _log(
        log_callback,
        "llm_rate_limit",
        f"⚠️ [{provider}] all {pool_size} key(s) rate-limited "
        f"(429 #{rate_limit_events}/{budget}), waiting {sleep_for}s...",
    )
    await asyncio.sleep(sleep_for)


# Monotonic start time of the last request admitted per provider name. Web jobs
# run on their own threads and event loops, hence a threading lock (held for
# the check only, never across the sleep) rather than an asyncio one.
_last_request_start: Dict[str, float] = {}
_request_start_lock = threading.Lock()


async def wait_for_request_slot(provider_name: str) -> None:
    """Space request starts to ``provider_name`` by ``config.REQUEST_INTERVAL``.

    Proactive counterpart of handle_rate_limit(): spacing the attempts this
    process starts helps stay within a requests-per-minute quota. The slot is
    claimed only once it is due, so a waiter cancelled mid-sleep (e.g. when a
    rate-limit pause closes the batch) leaves nothing behind to delay the
    next request.
    """
    from src import config

    while (interval := config.REQUEST_INTERVAL) > 0:
        with _request_start_lock:
            now = time.monotonic()
            last = _last_request_start.get(provider_name)
            wait = 0.0 if last is None else last + interval - now
            if wait <= 0:
                _last_request_start[provider_name] = now
                return
        await asyncio.sleep(wait)


def _log(log_callback: Optional[Callable], event: str, message: str) -> None:
    """Best-effort logging: callback if provided, else the module logger."""
    if log_callback:
        try:
            log_callback(event, message)
            return
        except Exception:
            pass
    logger.warning(message)
