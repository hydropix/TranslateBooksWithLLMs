"""
Unit tests for the API key pool and centralized rate-limit handler.

Covers:
    - KeyPool: construction, dedup, round-robin, throttle skip, exhaustion
    - compute_wait_time: Retry-After / X-RateLimit-Reset / fallback
    - handle_rate_limit: rotation no-sleep, single-key sleep+raise, all-throttled
    - LLMProvider.api_key backwards-compat property
    - base.normalize_api_keys: comma/newline parsing
"""
import time
from email.utils import formatdate

import pytest

from src.core.llm.base import normalize_api_keys
from src.core.llm.exceptions import RateLimitError
from src.core.llm.key_pool import KeyPool
from src.core.llm.rate_limit_handler import (
    compute_wait_time,
    handle_rate_limit,
    is_retryable_http_status,
)


# ---------------------------------------------------------------------------
# KeyPool
# ---------------------------------------------------------------------------

class TestKeyPool:
    def test_single_key(self):
        pool = KeyPool("only-key", provider_name="x")
        assert pool.size == 1
        assert pool.peek() == "only-key"

    def test_dedup_and_filter(self):
        pool = KeyPool(["a", "a", "", "b", " "], provider_name="x")
        # Note: " " (space) is truthy as a string and survives the empty filter,
        # but the dedup keeps order: ["a", "b", " "]. Acceptable: a stray space
        # is the user's input mistake; we don't aggressively trim here.
        # We document this in the test so a future refactor doesn't surprise.
        assert pool.size == 3
        assert pool.peek() == "a"

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            KeyPool([], provider_name="x")
        with pytest.raises(ValueError):
            KeyPool(["", ""], provider_name="x")

    @pytest.mark.asyncio
    async def test_round_robin(self):
        pool = KeyPool(["a", "b", "c"], provider_name="x")
        seq = [await pool.acquire() for _ in range(7)]
        assert seq == ["a", "b", "c", "a", "b", "c", "a"]

    @pytest.mark.asyncio
    async def test_throttle_skip(self):
        pool = KeyPool(["a", "b", "c"], provider_name="x")
        await pool.mark_throttled("b", time.monotonic() + 60)
        seq = [await pool.acquire() for _ in range(5)]
        assert "b" not in seq

    @pytest.mark.asyncio
    async def test_all_throttled_returns_soonest(self):
        pool = KeyPool(["a", "b"], provider_name="x")
        now = time.monotonic()
        await pool.mark_throttled("a", now + 100)
        await pool.mark_throttled("b", now + 50)
        # Both throttled — acquire should still return one (the one expiring first)
        key = await pool.acquire()
        assert key == "b"

    @pytest.mark.asyncio
    async def test_has_available(self):
        pool = KeyPool(["a", "b"], provider_name="x")
        assert await pool.has_available() is True
        await pool.mark_throttled("a", time.monotonic() + 60)
        assert await pool.has_available() is True  # b still free
        await pool.mark_throttled("b", time.monotonic() + 60)
        assert await pool.has_available() is False

    @pytest.mark.asyncio
    async def test_time_until_next_available(self):
        pool = KeyPool(["a"], provider_name="x")
        assert await pool.time_until_next_available() == 0.0
        await pool.mark_throttled("a", time.monotonic() + 30)
        remaining = await pool.time_until_next_available()
        assert 28 <= remaining <= 31


# ---------------------------------------------------------------------------
# compute_wait_time
# ---------------------------------------------------------------------------

class TestComputeWaitTime:
    def test_retry_after(self):
        assert compute_wait_time({"Retry-After": "15"}, attempt=0) == 15
        assert compute_wait_time({"retry-after": "7"}, attempt=0) == 7

    def test_retry_after_invalid_falls_back(self):
        # Non-numeric retry-after → ignored, fall through to backoff
        assert compute_wait_time({"Retry-After": "junk"}, attempt=0) == 4

    def test_x_ratelimit_reset(self):
        future_ms = int((time.time() + 30) * 1000)
        w = compute_wait_time({"X-RateLimit-Reset": str(future_ms)}, attempt=0)
        assert 28 <= w <= 32

    def test_x_ratelimit_reset_is_not_capped(self):
        # The caller pauses on a long wait, so it needs the real one.
        far_future_ms = int((time.time() + 600) * 1000)
        w = compute_wait_time({"X-RateLimit-Reset": str(far_future_ms)}, attempt=0)
        assert 598 <= w <= 601

    @pytest.mark.parametrize("value, expected", [
        ("12.5", 13), ("250ms", 1), ("20s", 20), ("1m30s", 90), ("6m0s", 360), ("1h", 3600),
    ])
    def test_decimal_and_duration_formats(self, value, expected):
        assert compute_wait_time({"Retry-After": value}, attempt=0) == expected

    def test_http_date(self):
        value = formatdate(time.time() + 40, usegmt=True)
        assert 38 <= compute_wait_time({"Retry-After": value}, attempt=0) <= 41

    def test_reset_in_epoch_seconds_or_delay(self):
        epoch = str(int(time.time() + 30))
        assert 28 <= compute_wait_time({"X-RateLimit-Reset": epoch}, attempt=0) <= 31
        assert compute_wait_time({"X-RateLimit-Reset": "30"}, attempt=0) == 30

    @pytest.mark.parametrize("value", ["nan", "inf", "1x", "-", "9" * 400])
    def test_unreadable_hint_falls_back(self, value):
        assert compute_wait_time({"Retry-After": value}, attempt=0) == 4

    def test_exp_backoff_fallback(self):
        assert compute_wait_time({}, attempt=0) == 4
        assert compute_wait_time({}, attempt=1) == 8
        assert compute_wait_time({}, attempt=2) == 16
        # Capped at 60
        assert compute_wait_time({}, attempt=10) == 60

    def test_at_least_one_second(self):
        assert compute_wait_time({"Retry-After": "0"}, attempt=0) == 1


# ---------------------------------------------------------------------------
# is_retryable_http_status
# ---------------------------------------------------------------------------

class TestIsRetryableHttpStatus:
    def test_client_errors_fail_fast(self):
        # 4xx (except 429) are caused by the request and won't recover on retry.
        for code in (400, 401, 402, 403, 404, 410, 422):
            assert is_retryable_http_status(code) is False, code

    def test_rate_limit_is_retryable(self):
        assert is_retryable_http_status(429) is True

    def test_request_timeout_is_retryable(self):
        # Item 8 of issue #231: 408 means the server gave up waiting for the
        # request, which is transient, not a malformed request.
        assert is_retryable_http_status(408) is True

    def test_server_errors_are_retryable(self):
        for code in (500, 502, 503, 504):
            assert is_retryable_http_status(code) is True

    def test_success_codes_are_retryable(self):
        # Not normally reached via HTTPStatusError, but must not be classified
        # as fail-fast.
        assert is_retryable_http_status(200) is True


# ---------------------------------------------------------------------------
# handle_rate_limit
# ---------------------------------------------------------------------------

class TestHandleRateLimit:
    @pytest.mark.asyncio
    async def test_single_key_sleeps_then_raises(self):
        # Budget for 1 key x max_attempts=2 is 2 rate-limit events.
        pool = KeyPool(["only"], provider_name="prov")
        # First 429: budget remains, should sleep ~1s and return
        start = time.monotonic()
        await handle_rate_limit(
            pool, "only", {"Retry-After": "1"},
            rate_limit_events=1, max_attempts=2,
        )
        elapsed = time.monotonic() - start
        assert 0.9 <= elapsed <= 1.5, f"expected ~1s sleep, got {elapsed:.2f}"

        # Second 429: budget exhausted, should raise
        with pytest.raises(RateLimitError) as exc_info:
            await handle_rate_limit(
                pool, "only", {"Retry-After": "1"},
                rate_limit_events=2, max_attempts=2,
            )
        assert exc_info.value.provider == "prov"
        assert exc_info.value.retry_after == 1

    @pytest.mark.asyncio
    async def test_multi_key_rotates_no_sleep(self):
        pool = KeyPool(["k1", "k2", "k3"], provider_name="prov")
        captured = []
        def cb(event, message):
            captured.append((event, message))

        start = time.monotonic()
        await handle_rate_limit(
            pool, "k1", {"Retry-After": "30"},
            rate_limit_events=1, max_attempts=2, log_callback=cb,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 0.1, "rotation should not sleep"
        assert any(event == "llm_key_rotated" for event, _ in captured)

    @pytest.mark.asyncio
    async def test_rotation_allowed_for_every_key_in_pool(self):
        """A 3-key pool with max_attempts=2 (budget=4) must allow rotating
        through keys #2 and #3 without raising — the core of issue #217."""
        pool = KeyPool(["k1", "k2", "k3"], provider_name="prov")
        for events, key in ((1, "k1"), (2, "k2")):
            start = time.monotonic()
            await handle_rate_limit(
                pool, key, {"Retry-After": "30"},
                rate_limit_events=events, max_attempts=2,
            )
            assert time.monotonic() - start < 0.1, "rotation should not sleep"
        assert await pool.acquire() == "k3"

    @pytest.mark.asyncio
    async def test_budget_exhausted_raises(self):
        pool = KeyPool(["k1", "k2"], provider_name="prov")
        # Budget for 2 keys x max_attempts=2 is 3 rate-limit events.
        now = time.monotonic()
        await pool.mark_throttled("k1", now + 60)
        await pool.mark_throttled("k2", now + 60)

        with pytest.raises(RateLimitError) as exc_info:
            await handle_rate_limit(
                pool, "k1", {"Retry-After": "60"},
                rate_limit_events=3, max_attempts=2,
            )
        msg = str(exc_info.value)
        assert "2 key(s)" in msg
        assert exc_info.value.provider == "prov"


class TestRateLimitSleepRounding:
    """The sleep is the remaining cooldown rounded up to whole seconds, never
    one second more than Retry-After because of float error."""

    @staticmethod
    def _freeze_clock(monkeypatch, readings):
        """Serve successive monotonic() readings to the pool and the handler."""
        import types

        import src.core.llm.key_pool as kp_mod
        import src.core.llm.rate_limit_handler as rl_mod

        it = iter(readings)
        fake_time = types.SimpleNamespace(monotonic=lambda: next(it), time=time.time)
        monkeypatch.setattr(kp_mod, "time", fake_time)
        monkeypatch.setattr(rl_mod, "time", fake_time)

        sleeps = []

        async def _record(delay):
            sleeps.append(delay)
        monkeypatch.setattr(rl_mod.asyncio, "sleep", _record)
        return sleeps

    @pytest.mark.asyncio
    async def test_unticked_clock_does_not_add_a_second(self, monkeypatch):
        # (121.00004 + 7) - 121.00004 == 7.000000000000014 in floats. A coarse
        # clock (Windows, ~15 ms ticks) returns the same reading for both
        # calls, which made a bare ceil() sleep 8 s for a 7 s Retry-After.
        t = 121.00004
        assert (t + 7) - t > 7  # the float error this test relies on
        sleeps = self._freeze_clock(monkeypatch, [t, t])
        pool = KeyPool(["only"], provider_name="prov")
        await handle_rate_limit(pool, "only", {"Retry-After": "7"},
                                rate_limit_events=1, max_attempts=2)
        assert sleeps == [7]

    @pytest.mark.asyncio
    async def test_elapsed_time_still_rounds_up(self, monkeypatch):
        # 10 ms passed between marking and measuring: 6.99 s left, sleep 7 s
        # rather than retrying before the server allows it.
        sleeps = self._freeze_clock(monkeypatch, [100.0, 100.01])
        pool = KeyPool(["only"], provider_name="prov")
        await handle_rate_limit(pool, "only", {"Retry-After": "7"},
                                rate_limit_events=1, max_attempts=2)
        assert sleeps == [7]


# ---------------------------------------------------------------------------
# Provider retry loop x key rotation (issue #217)
# ---------------------------------------------------------------------------

class _FakeSuccessResponse:
    """Minimal stand-in for a 200 httpx.Response from the Gemini API."""
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "candidates": [{
                "content": {"parts": [{"text": "translated"}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }


def _make_429_error(url: str):
    import httpx
    request = httpx.Request("POST", url)
    response = httpx.Response(
        429, headers={"Retry-After": "1"}, request=request
    )
    return httpx.HTTPStatusError("429", request=request, response=response)


class TestRotationDoesNotConsumeAttempts:
    """Regression tests for issue #217: key rotation on 429 must not burn the
    transient-retry attempt counter. With the default MAX_TRANSLATION_ATTEMPTS=2
    and a 3-key pool, the old code never tried key #3 and never raised
    RateLimitError (so the pipeline auto-pause never engaged)."""

    def _make_provider(self, monkeypatch, keys, responder):
        from src.core.llm.policy import RetryPolicy
        from src.core.llm.providers import gemini as gemini_mod
        provider = gemini_mod.GeminiProvider(
            api_key=keys, retry_policy=RetryPolicy(max_attempts=2, base_delay=0))

        used_keys = []

        class FakeClient:
            async def post(self, url, headers=None, json=None, timeout=None):
                key = headers["x-goog-api-key"]
                used_keys.append(key)
                return responder(url, key)

        async def fake_get_client():
            return FakeClient()

        monkeypatch.setattr(provider, "_get_client", fake_get_client)
        return provider, used_keys

    @pytest.mark.asyncio
    async def test_spare_key_is_tried_after_two_429s(self, monkeypatch):
        """Keys #1 and #2 are rate-limited, key #3 works: the chunk must be
        translated, not silently dropped."""
        def responder(url, key):
            if key in ("k1", "k2"):
                raise _make_429_error(url)
            return _FakeSuccessResponse()

        provider, used_keys = self._make_provider(
            monkeypatch, ["k1", "k2", "k3"], responder
        )
        result = await provider.generate("hello")

        assert result is not None, (
            "generate() returned None even though a non-throttled key "
            "remained in the pool (issue #217)"
        )
        assert result.content == "translated"
        assert "k3" in used_keys

    @pytest.mark.asyncio
    async def test_exhausted_pool_raises_rate_limit_error(self, monkeypatch):
        """When every key keeps returning 429, generate() must raise
        RateLimitError (pipeline auto-pause), not return None."""
        def responder(url, key):
            raise _make_429_error(url)

        provider, used_keys = self._make_provider(
            monkeypatch, ["k1", "k2", "k3"], responder
        )

        with pytest.raises(RateLimitError):
            await provider.generate("hello")

        assert {"k1", "k2", "k3"} <= set(used_keys), (
            f"every key in the pool should be tried, got {used_keys}"
        )


# ---------------------------------------------------------------------------
# LLMProvider.api_key backwards-compat property
# ---------------------------------------------------------------------------

class TestProviderApiKeyCompat:
    def test_property_returns_first_key(self):
        from src.core.llm.providers.gemini import GeminiProvider
        p = GeminiProvider(api_key="single", model="gemini-2.0-flash")
        assert p.api_key == "single"

    def test_property_with_multi_key(self):
        from src.core.llm.providers.gemini import GeminiProvider
        p = GeminiProvider(api_key=["k1", "k2"], model="gemini-2.0-flash")
        assert p.api_key == "k1"
        assert p._key_pool.size == 2

    def test_no_key_pool_is_none(self):
        from src.core.llm.providers.openai import OpenAICompatibleProvider
        p = OpenAICompatibleProvider(
            api_endpoint="http://localhost:11434/v1/chat/completions",
            model="llama3",
            api_key=None,
        )
        assert p.api_key is None
        assert p._key_pool is None


# ---------------------------------------------------------------------------
# base.normalize_api_keys
# ---------------------------------------------------------------------------

class TestNormalizeApiKeys:
    """The helper always returns list[str] — pool construction handles the rest.

    This is the canonical entry point now used by LLMProvider.__init__, so any
    provider built with a raw comma/newline string ends up with a multi-key pool
    automatically — the cause of the silent rotation failure fixed alongside
    these tests.
    """

    def test_none(self):
        assert normalize_api_keys(None) == []

    def test_empty_string(self):
        assert normalize_api_keys("") == []

    def test_single_key(self):
        assert normalize_api_keys("just-one-key") == ["just-one-key"]

    def test_csv_to_list(self):
        assert normalize_api_keys("k1,k2,k3") == ["k1", "k2", "k3"]

    def test_csv_with_whitespace(self):
        assert normalize_api_keys("  k1 , k2  ,k3 ") == ["k1", "k2", "k3"]

    def test_newline_separated(self):
        assert normalize_api_keys("k1\nk2\nk3") == ["k1", "k2", "k3"]

    def test_mixed_csv_newline(self):
        assert normalize_api_keys("k1,k2\nk3 , k4") == ["k1", "k2", "k3", "k4"]

    def test_trailing_empty_fragments_dropped(self):
        # "k1,," drops the empty trailing fragments → single-key pool
        assert normalize_api_keys("k1,,") == ["k1"]

    def test_only_separators_returns_empty(self):
        assert normalize_api_keys(",  ,  ,") == []

    def test_list_passes_through(self):
        assert normalize_api_keys(["a", "b"]) == ["a", "b"]

    def test_provider_built_from_csv_string_splits(self):
        """The actual bug regression: a provider given a comma-string must
        produce a multi-key pool, not a single key that contains commas."""
        from src.core.llm.providers.gemini import GeminiProvider
        p = GeminiProvider(api_key="k1,k2,k3")
        assert p._key_pool.size == 3
        assert p._key_pool.peek() == "k1"
