"""
Centralized configuration class
"""
import os
import re
import sys
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

from src.utils.env_values import is_secret_variable, names_referenced_by_settings

# Setup debug logger for configuration
_config_logger = logging.getLogger('config')

# Check for DEBUG_MODE early (before .env is loaded, check environment)
_debug_mode = os.getenv('DEBUG_MODE', 'false').lower() == 'true'
if _debug_mode:
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    _config_logger.setLevel(logging.DEBUG)
    _config_logger.debug("🔍 DEBUG_MODE enabled - verbose logging active")

# Get config directory (current working directory)
_config_dir = Path.cwd()

# Check if .env file exists and provide helpful guidance
_env_file = _config_dir / '.env'
_env_example = _config_dir / '.env.example'
_env_exists = _env_file.exists()
_cwd = Path.cwd()

if _debug_mode:
    _config_logger.debug(f"📁 Current working directory: {_cwd}")
    _config_logger.debug(f"📁 Looking for .env at: {_env_file.absolute()}")
    _config_logger.debug(f"📁 .env exists: {_env_exists}")

# Whether the .env file is missing. The actual "no .env" warning is emitted
# later by warn_env_config_missing(), which the entrypoints call AFTER they
# have resolved their effective settings — so the warning shows the real CLI
# arguments (provider, endpoint, model) instead of import-time defaults (#187).
_is_frozen = getattr(sys, 'frozen', False)
ENV_FILE_MISSING = not _env_exists

if ENV_FILE_MISSING and _is_frozen and _debug_mode:
    # Running as executable - silently use defaults
    _config_logger.debug("⚠️  .env not found, using defaults (executable mode)")

# Endpoints the web UI may rewrite in .env, as the process environment (Docker,
# shell) set them before the file is read: see operator_endpoints().
_PROCESS_ENDPOINTS = tuple(
    os.environ.get(name, '') for name in ('OLLAMA_API_ENDPOINT', 'OPENAI_API_ENDPOINT'))

# Every variable the process environment set itself: these win over .env at startup.
_PROCESS_ENV_NAMES = frozenset(os.environ)

# Load .env file if it exists
_dotenv_result = load_dotenv(_env_file)
if _debug_mode:
    _config_logger.debug(f"📁 load_dotenv() returned: {_dotenv_result}")
    _config_logger.debug(f"📁 Loaded .env from: {_env_file.absolute()}")

# Settings that the web UI can update at runtime via /api/settings.
# Listed once so the initial load and reload_config() stay in lockstep.
# Format: (attribute_name, env_var_name, default_value)
_RELOADABLE_ENV_SETTINGS = (
    ('OLLAMA_API_ENDPOINT', 'OLLAMA_API_ENDPOINT', 'http://localhost:11434/api/generate'),
    ('OPENAI_API_ENDPOINT', 'OPENAI_API_ENDPOINT', 'https://api.openai.com/v1/chat/completions'),
    ('DEFAULT_MODEL',       'DEFAULT_MODEL',       'qwen3:14b'),
    ('LLM_PROVIDER',        'LLM_PROVIDER',        'ollama'),
    ('GEMINI_API_KEY',      'GEMINI_API_KEY',      ''),
    ('GEMINI_MODEL',        'GEMINI_MODEL',        'gemini-3.6-flash'),
    ('OPENAI_API_KEY',      'OPENAI_API_KEY',      ''),
    ('OPENROUTER_API_KEY',  'OPENROUTER_API_KEY',  ''),
    ('OPENROUTER_MODEL',    'OPENROUTER_MODEL',    'anthropic/claude-sonnet-5.5'),
    ('MISTRAL_API_KEY',     'MISTRAL_API_KEY',     ''),
    ('MISTRAL_MODEL',       'MISTRAL_MODEL',       'mistral-large-latest'),
    ('DEEPSEEK_API_KEY',    'DEEPSEEK_API_KEY',    ''),
    ('DEEPSEEK_MODEL',      'DEEPSEEK_MODEL',      'deepseek-v4-pro'),
    ('POE_API_KEY',         'POE_API_KEY',         ''),
    ('POE_MODEL',           'POE_MODEL',           'claude-sonnet-5.5'),
    ('NIM_API_KEY',         'NIM_API_KEY',         ''),
    ('NIM_MODEL',           'NIM_MODEL',           'meta/llama-3.1-8b-instruct'),
    # LiteLLM gateway (CLI-only). Provider-prefixed model name, e.g.
    # "anthropic/claude-sonnet-4-6". Keys are read from each provider's native
    # env var (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...), not from a single key.
    ('LITELLM_MODEL',       'LITELLM_MODEL',       ''),
    ('OUTPUT_FILENAME_PATTERN', 'OUTPUT_FILENAME_PATTERN', '{originalName} ({targetLang}).{ext}'),
    ('DISABLE_AUTO_PAUSE',   'DISABLE_AUTO_PAUSE',   'false'),
    # Write `<output>.report.txt` listing untranslated chunks (issue #232).
    ('WRITE_FAILURE_REPORT', 'WRITE_FAILURE_REPORT', 'false'),
    # Webhook notifications — kept here so the web UI can change them at runtime
    # via /api/settings without a server restart. notifier.py reads these via
    # `import src.config as cfg; cfg.NOTIFY_*` so reload_config() takes effect.
    ('NOTIFY_WEBHOOK_URL',     'NOTIFY_WEBHOOK_URL',     ''),
    ('NOTIFY_WEBHOOK_METHOD',  'NOTIFY_WEBHOOK_METHOD',  'POST'),
    ('NOTIFY_WEBHOOK_HEADERS', 'NOTIFY_WEBHOOK_HEADERS', ''),
    ('NOTIFY_WEBHOOK_PAYLOAD', 'NOTIFY_WEBHOOK_PAYLOAD', ''),
    ('NOTIFY_ON_SUCCESS',      'NOTIFY_ON_SUCCESS',      'true'),
    ('NOTIFY_ON_FAILURE',      'NOTIFY_ON_FAILURE',      'true'),
    ('NOTIFY_ON_INTERRUPTION', 'NOTIFY_ON_INTERRUPTION', 'false'),
    ('NOTIFY_TIMEOUT_SECONDS', 'NOTIFY_TIMEOUT_SECONDS', '5'),
    # Parallel translation default (web UI seeds its input from this and can
    # save it back via /api/settings; reloadable so changes apply without a
    # server restart).
    ('PARALLEL_TRANSLATIONS', 'PARALLEL_TRANSLATIONS', '1'),
    # Chunker budget. Reloadable so the web UI can change it without a restart:
    # every runtime consumer resolves it lazily (text_processor.split_text_into_chunks,
    # translate_file, refine_file) rather than snapshotting it at import.
    ('MAX_TOKENS_PER_CHUNK', 'MAX_TOKENS_PER_CHUNK', '450'),
    # Opt-in reasoning effort (empty = off). Reloadable so the web UI applies
    # it to new jobs without a restart; empty string is normalised to None.
    ('REASONING_EFFORT', 'REASONING_EFFORT', ''),
)


_NOTIFY_BOOL_ATTRS = {'NOTIFY_ON_SUCCESS', 'NOTIFY_ON_FAILURE', 'NOTIFY_ON_INTERRUPTION'}
_NOTIFY_INT_ATTRS = {'NOTIFY_TIMEOUT_SECONDS'}
_INT_ATTRS = {'PARALLEL_TRANSLATIONS', 'MAX_TOKENS_PER_CHUNK'}

# Shorter keys are placeholders for local servers ("none", "lm-studio"), which
# may legitimately appear inside another setting.
_MIN_SECRET_CHARS = 16


def _drop_settings_holding_api_keys(g):
    """Reset a reloadable setting whose value contains a provider API key.

    These settings are returned by the API or sent to the webhook, so none may
    carry a key. The web UI refuses to store such a value; this also covers one
    already present in .env.
    """
    secrets = {
        part.strip()
        for attr, _env_var, _default in _RELOADABLE_ENV_SETTINGS if attr.endswith('_API_KEY')
        for part in re.split(r'[,\n]', g[attr] or '')
        if len(part.strip()) >= _MIN_SECRET_CHARS
    }
    for attr, env_var, default in _RELOADABLE_ENV_SETTINGS:
        value = g[attr]
        if attr.endswith('_API_KEY') or not isinstance(value, str):
            continue
        if any(secret in value for secret in secrets):
            _config_logger.warning(
                "Ignoring %s: its value contains a provider API key. "
                "Check this line in .env.", env_var)
            os.environ.pop(env_var, None)
            g[attr] = default or (None if attr == 'REASONING_EFFORT' else '')


# Sent to a server the operator chose, so it may carry that server's own token,
# but never a provider key.
_WEBHOOK_CONTENT_ATTRS = {'NOTIFY_WEBHOOK_URL', 'NOTIFY_WEBHOOK_HEADERS', 'NOTIFY_WEBHOOK_PAYLOAD'}


def _drop_settings_copying_secrets(g, env_file_wins):
    """Reset a reloadable setting that .env fills from a secret variable.

    Unlike _drop_settings_holding_api_keys this looks at which variables the
    line refers to, so it also covers short keys, replaced keys and secrets
    other than the provider keys. References to ordinary variables still work.
    """
    try:
        references = names_referenced_by_settings(_env_file)
    except (OSError, UnicodeDecodeError):
        return
    provider_keys = {env_var for attr, env_var, _ in _RELOADABLE_ENV_SETTINGS
                     if attr.endswith('_API_KEY')} | {'ANTHROPIC_API_KEY'}
    for attr, env_var, default in _RELOADABLE_ENV_SETTINGS:
        if attr.endswith('_API_KEY') or not isinstance(g[attr], str):
            continue
        if not env_file_wins and env_var in _PROCESS_ENV_NAMES:
            continue  # the value in use does not come from .env
        copied = references.get(env_var, set())
        if attr in _WEBHOOK_CONTENT_ATTRS:
            secrets = copied & provider_keys
        else:
            secrets = {name for name in copied if is_secret_variable(name, os.getenv(name, ''))}
        if secrets:
            _config_logger.warning(
                "Ignoring %s: in .env it refers to %s, which looks like a secret. "
                "Check this line in .env.", env_var, ', '.join(sorted(secrets)))
            os.environ.pop(env_var, None)
            g[attr] = default or (None if attr == 'REASONING_EFFORT' else '')


def operator_endpoints():
    """LLM endpoints chosen by the operator, never by a web request.

    Excludes the values /api/settings can write, unless the process environment
    set them. API_ENDPOINT has no web setting, so it always qualifies.
    """
    return tuple(url for url in (
        *_PROCESS_ENDPOINTS, os.getenv('API_ENDPOINT', ''), NIM_API_ENDPOINT,
    ) if url)


def _apply_reloadable_env_settings(env_file_wins=False):
    g = globals()
    for attr, env_var, default in _RELOADABLE_ENV_SETTINGS:
        raw = os.getenv(env_var, default)
        if attr in _NOTIFY_BOOL_ATTRS:
            g[attr] = str(raw).strip().lower() == 'true'
        elif attr in _NOTIFY_INT_ATTRS or attr in _INT_ATTRS:
            try:
                g[attr] = int(raw)
            except (TypeError, ValueError):
                g[attr] = int(default)
        elif attr == 'REASONING_EFFORT':
            g[attr] = str(raw).strip() or None
        else:
            g[attr] = raw
    _drop_settings_holding_api_keys(g)
    _drop_settings_copying_secrets(g, env_file_wins)
    # Either name may set the Ollama server alone (the Docker guides only set
    # API_ENDPOINT). API_ENDPOINT may also hold an OpenAI-style ".../v1/..."
    # URL, which is not an Ollama server.
    legacy = os.getenv('API_ENDPOINT', '').strip()
    if legacy and not os.getenv('OLLAMA_API_ENDPOINT', '').strip() and '/v1' not in legacy:
        g['OLLAMA_API_ENDPOINT'] = legacy
    g['API_ENDPOINT'] = os.getenv('API_ENDPOINT', g['OLLAMA_API_ENDPOINT'])


_apply_reloadable_env_settings()

PORT = int(os.getenv('PORT', '5000'))
REQUEST_TIMEOUT = int(os.getenv('REQUEST_TIMEOUT', '300'))
OLLAMA_NUM_CTX = int(os.getenv('OLLAMA_NUM_CTX', '4096'))

# =============================================================================
# PARALLEL TRANSLATION CONFIGURATION
# =============================================================================
# Number of chunks translated concurrently. Defaults to 1 (fully sequential,
# byte-for-byte identical to the legacy behavior, including cross-chunk
# translation context chaining). Values > 1 dispatch that many LLM requests at
# once in ordered windows; the per-chunk "previous translation" context is
# dropped in that mode, so each chunk is sent with no cross-chunk context at
# all (the source text around a chunk is never part of the prompt).
#
# Only cloud providers benefit: a single local Ollama instance serializes
# requests anyway, so resolve_parallel_workers() forces local providers back to
# 1 regardless of this setting. See is_local_provider().
# PARALLEL_TRANSLATIONS is set via _apply_reloadable_env_settings() (above) so
# the web UI can change it at runtime through /api/settings.

# Upper bound for the parallel worker count, both as a sanity cap and to keep
# the web UI slider/CLI within a reasonable range. Cloud rate limits make very
# high values counter-productive.
MAX_PARALLEL_TRANSLATIONS = int(os.getenv('MAX_PARALLEL_TRANSLATIONS', '16'))

# Extra hostnames the LLM endpoint validator accepts, comma-separated.
# Deliberately not exposed through /api/settings: widening the allowlist from
# the browser would reopen the credential-exfiltration path this guard closes.
LLM_ENDPOINT_ALLOWLIST = tuple(
    h.strip().lower() for h in os.getenv('LLM_ENDPOINT_ALLOWLIST', '').split(',') if h.strip()
)

# Providers that run on the user's own machine and serialize requests through a
# single model instance. Parallel dispatch gives them no speedup and can
# saturate the GPU, so the concurrency control is disabled for them.
LOCAL_PROVIDERS = {'ollama'}


def is_local_provider(provider: Optional[str]) -> bool:
    """Return True for providers that run locally and serialize requests."""
    return (provider or '').strip().lower() in LOCAL_PROVIDERS


def resolve_parallel_workers(provider: Optional[str], requested: Optional[int] = None) -> int:
    """Resolve the effective number of concurrent translation workers.

    Local providers are always forced to 1 (no benefit, risk of saturation).
    Cloud providers honor `requested` (falling back to PARALLEL_TRANSLATIONS),
    clamped to the [1, MAX_PARALLEL_TRANSLATIONS] window.
    """
    if is_local_provider(provider):
        return 1
    if requested is None:
        requested = PARALLEL_TRANSLATIONS
    try:
        requested = int(requested)
    except (TypeError, ValueError):
        requested = 1
    return max(1, min(MAX_PARALLEL_TRANSLATIONS, requested))


def warn_env_config_missing(provider=None, api_endpoint=None, model=None, port=None):
    """Warn that no .env was found, listing the settings actually in effect.

    Entrypoints call this after resolving their effective configuration (CLI
    args for translate.py, config defaults for the web server), so the box
    reflects what the run will really use instead of hardcoded defaults (#187).

    No-op when a .env exists or when running as a frozen executable.
    """
    if not ENV_FILE_MISSING or _is_frozen:
        return

    provider = LLM_PROVIDER if provider is None else provider
    api_endpoint = API_ENDPOINT if api_endpoint is None else api_endpoint
    model = DEFAULT_MODEL if model is None else model
    port = PORT if port is None else port

    print("\n" + "=" * 70)
    print("⚠️  WARNING: .env configuration file not found")
    print("=" * 70)
    print("\nThe application will run with the settings below, but you may want to")
    print("save them to a .env file for your specific setup.\n")

    if _env_example.exists():
        print("📋 QUICK SETUP:")
        print("   1. Copy the template: copy .env.example .env")
        print("   2. Edit .env to match your configuration")
        print("   3. Restart the application\n")
    else:
        print("📋 MANUAL SETUP:")
        print(f"   1. Create a .env file in: {Path.cwd()}")
        print("   2. Add your configuration (see documentation)")
        print("   3. Restart the application\n")

    print("🔧 SETTINGS BEING USED:")
    print(f"   • API Endpoint: {api_endpoint}")
    print(f"   • LLM Provider: {provider}")
    print(f"   • Model: {model}")
    print(f"   • Port: {port}")
    print("\n💡 TIP: These settings are not persisted. Create a .env file to")
    print("   keep them across runs.\n")
    print("=" * 70)
    print("Press Ctrl+C to stop and configure, or wait 5 seconds to continue...")
    print("=" * 70 + "\n")

    # Give user time to read and react
    import time
    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("\n\n⏹️  Startup cancelled by user. Please configure .env and try again.\n")
        sys.exit(0)

# =============================================================================
# THINKING MODEL CONFIGURATION
# =============================================================================
# Models are classified based on their behavior with the 'think' parameter:
#
# 1. UNCONTROLLABLE: Models that think even with think=false (need WARNING)
# 2. CONTROLLABLE: Models that respect think=false (no warning needed)
# 3. STANDARD: Models that don't think at all (no think param needed)
#
# Auto-detection at runtime will classify models by testing with think=true/false

# Models that CANNOT be prevented from thinking - show WARNING to user
# These models either ignore think=false or don't support the param but still think
UNCONTROLLABLE_THINKING_MODELS = [
    "qwen3:30b",      # Qwen3 30B ignores think=false (tested)
    "qwen3-vl",       # Qwen3 Vision models ignore think=false
    "phi4-reasoning", # Phi4 reasoning doesn't support think param but always thinks
    "deepseek-r1",    # DeepSeek R1 reasoning model
    "qwq",            # Qwen QwQ reasoning model
    "marco-o1",       # Alibaba reasoning model
    "exaone-deep",    # LG reasoning model
]

# Models that respect think=false - controllable, no warning needed
CONTROLLABLE_THINKING_MODELS = [
    "qwen3:8b",       # Respects think=false (tested)
    "qwen3:14b",      # Respects think=false (tested)
    "qwen3:4b",       # Smaller Qwen3 models likely controllable
    "qwen3:1.7b",     # Smaller Qwen3 models likely controllable
    "qwen3:0.6b",     # Smaller Qwen3 models likely controllable
    "qwen3.5:9b",     # Qwen3.5 tested
    "qwen3.5:35b",    # Qwen3.5 large - controllable
]

# Legacy alias for backward compatibility
THINKING_MODELS = UNCONTROLLABLE_THINKING_MODELS + CONTROLLABLE_THINKING_MODELS
_max_retries_legacy = os.getenv('MAX_RETRIES')
if _max_retries_legacy and not os.getenv('MAX_TRANSLATION_ATTEMPTS'):
    print(
        f"⚠️  MAX_RETRIES is not a recognized setting and was renamed to "
        f"MAX_TRANSLATION_ATTEMPTS. Accepting MAX_RETRIES={_max_retries_legacy} "
        f"for backward compatibility; please rename it in your .env."
    )
    try:
        MAX_TRANSLATION_ATTEMPTS = int(_max_retries_legacy)
    except ValueError:
        MAX_TRANSLATION_ATTEMPTS = 2
else:
    MAX_TRANSLATION_ATTEMPTS = int(os.getenv('MAX_TRANSLATION_ATTEMPTS', '2'))

# Sampling temperature sent with every request by the OpenAI-compatible
# providers (OpenAI, NVIDIA NIM and local OpenAI-compatible servers), OpenRouter,
# Mistral, DeepSeek, Poe, Gemini and LiteLLM. Lower values favor consistent
# translations; higher values produce more variation. Exceptions: Ollama keeps
# the sampling parameters of the model's Modelfile (thinking models ship tuned
# values there, and low temperatures make them loop), and OpenRouter presets
# carry their own. A model that rejects the parameter (some OpenAI reasoning
# models) gets the request re-sent once without it.
TEMPERATURE = float(os.getenv('TEMPERATURE', '0.3'))

# REASONING_EFFORT (loaded by _apply_reloadable_env_settings, None when empty):
# opt-in reasoning level for OpenRouter reasoning models, OpenAI GPT-5.5+ and
# self-hosted OpenAI-compatible servers.
# Default empty = reasoning off where the model allows it, because reasoning
# rarely helps translation and multiplies cost and time. Values from .env are
# not restricted; only the web UI save path validates against the choices below.
REASONING_EFFORT: str | None
REASONING_EFFORT_CHOICES = ("low", "medium", "high")

# Retry policy of every LLM request (see src/core/llm/policy.py). Transient
# failures (timeouts, 5xx, connection errors) are retried up to
# MAX_TRANSLATION_ATTEMPTS times, waiting RETRY_BASE_DELAY seconds before the
# second attempt and RETRY_BACKOFF_FACTOR times longer before each next one
# (capped at RETRY_MAX_DELAY), plus up to RETRY_JITTER of random extra so
# parallel workers do not retry in lockstep. A web job's own timeout /
# attempts / retry delay settings override these. HTTP 429 has its own budget
# (key rotation never consumes an attempt).
RETRY_BASE_DELAY = float(os.getenv('RETRY_BASE_DELAY', '2'))
RETRY_BACKOFF_FACTOR = float(os.getenv('RETRY_BACKOFF_FACTOR', '2'))
RETRY_MAX_DELAY = float(os.getenv('RETRY_MAX_DELAY', '30'))
RETRY_JITTER = float(os.getenv('RETRY_JITTER', '0.25'))

# Minimum seconds between the starts of two LLM requests to the same provider,
# shared by every job and parallel worker in this process. Use a bit above
# 60 / RPM (e.g. 6.5 for a 10 RPM quota). Retries count as requests. 0 disables
# the pacing.
REQUEST_INTERVAL = max(0.0, float(os.getenv('REQUEST_INTERVAL', '0')))

# Gemini safety filter threshold applied to all four harm categories
# (HARASSMENT, HATE_SPEECH, SEXUALLY_EXPLICIT, DANGEROUS_CONTENT). Default is
# BLOCK_NONE because the tool is used to translate adult-themed novels where
# Gemini's default MEDIUM threshold silently strips chunks and produces empty
# responses. Users who want the default filter can set BLOCK_MEDIUM_AND_ABOVE.
# Valid values: BLOCK_NONE, BLOCK_ONLY_HIGH, BLOCK_MEDIUM_AND_ABOVE,
# BLOCK_LOW_AND_ABOVE, HARM_BLOCK_THRESHOLD_UNSPECIFIED.
GEMINI_SAFETY_THRESHOLD = os.getenv('GEMINI_SAFETY_THRESHOLD', 'BLOCK_NONE')

# Auto-pause on HTTP 429 rate limit
# When True (default): translation pauses after retries are exhausted; user resumes manually.
# When False: translation auto-resumes from the last checkpoint after waiting `retry_after`
# seconds (or RATE_LIMIT_AUTO_RESUME_DELAY if no Retry-After header).
AUTO_PAUSE_ON_RATE_LIMIT = os.getenv('AUTO_PAUSE_ON_RATE_LIMIT', 'true').lower() == 'true'
RATE_LIMIT_AUTO_RESUME_DELAY = int(os.getenv('RATE_LIMIT_AUTO_RESUME_DELAY', '60'))

# Adaptive context optimization settings
# The new strategy starts at a small context and grows as needed based on actual token usage
AUTO_ADJUST_CONTEXT = os.getenv("AUTO_ADJUST_CONTEXT", "true").lower() == "true"
ADAPTIVE_CONTEXT_INITIAL = int(os.getenv("ADAPTIVE_CONTEXT_INITIAL", "2048"))  # Starting context size
ADAPTIVE_CONTEXT_INITIAL_THINKING = int(os.getenv("ADAPTIVE_CONTEXT_INITIAL_THINKING", "6144"))  # Starting context for thinking models (need more space for reasoning)
ADAPTIVE_CONTEXT_STEP = int(os.getenv("ADAPTIVE_CONTEXT_STEP", "2048"))  # Step size for increases
ADAPTIVE_CONTEXT_STABILITY_WINDOW = int(os.getenv("ADAPTIVE_CONTEXT_STABILITY_WINDOW", "5"))  # Chunks to track before reducing

# Repetition loop detection settings
# Thinking models may have natural repetitions in their reasoning, so we use higher thresholds
REPETITION_MIN_PHRASE_LENGTH = int(os.getenv("REPETITION_MIN_PHRASE_LENGTH", "5"))  # Min phrase length to detect
REPETITION_MIN_COUNT = int(os.getenv("REPETITION_MIN_COUNT", "10"))  # Min repetitions for standard models
REPETITION_MIN_COUNT_THINKING = int(os.getenv("REPETITION_MIN_COUNT_THINKING", "15"))  # Min repetitions for thinking models (more lenient)
REPETITION_MIN_COUNT_STREAMING = int(os.getenv("REPETITION_MIN_COUNT_STREAMING", "12"))  # Min repetitions during streaming (early detection)

# Legacy settings (kept for compatibility)
MIN_RECOMMENDED_NUM_CTX = 4096  # Minimum recommended context for chunk_size=25
SAFETY_MARGIN = 1.1  # 10% safety margin for token estimation
MIN_CHUNK_SIZE = int(os.getenv("MIN_CHUNK_SIZE", "5"))
MAX_CHUNK_SIZE = int(os.getenv("MAX_CHUNK_SIZE", "100"))

# Token-based chunking configuration
# All file types use token-based chunking with tiktoken for consistent chunk sizes.
# MAX_TOKENS_PER_CHUNK lives in _RELOADABLE_ENV_SETTINGS (see above) so the web UI
# can change it at runtime; read it via `import src.config as cfg; cfg.MAX_TOKENS_PER_CHUNK`
# or a function-local import to get the live value.
SOFT_LIMIT_RATIO = float(os.getenv('SOFT_LIMIT_RATIO', '0.8'))

# === Translation Buffer Configuration ===
TRANSLATION_OUTPUT_MULTIPLIER = 2
"""Multiplicateur pour la longueur de sortie estimée (certaines langues cibles
peuvent être 2x plus longues que la source)"""

TRANSLATION_TAG_OVERHEAD = 50
"""Tokens réservés pour les balises XML de traduction (<Translated>...</Translated>)"""

try:
    MAX_REFINE_RETRIES = max(0, int(os.getenv('MAX_REFINE_RETRIES', '1')))
except ValueError:
    MAX_REFINE_RETRIES = 1
"""Re-prompts per chunk when the refinement pass corrupts placeholders, before
falling back to the draft translation (0 disables the retry)"""

# === Chunking Limits ===
MIN_CHUNK_SIZE_TOKENS = 50
"""Taille minimale d'un chunk pour éviter la sur-fragmentation"""

# LLM Provider configuration
# LLM_PROVIDER, GEMINI_*, OPENAI_*, OPENROUTER_API_KEY/MODEL, MISTRAL_API_KEY/MODEL,
# DEEPSEEK_API_KEY/MODEL, POE_API_KEY/MODEL, NIM_API_KEY/MODEL are loaded via
# _apply_reloadable_env_settings() so reload_config() can refresh them at runtime.
OPENROUTER_API_ENDPOINT = 'https://openrouter.ai/api/v1/chat/completions'
# Many OpenRouter models reason by default (DeepSeek V4.x, Qwen 3.x), and the
# reasoning tokens are billed as output. The provider sends OpenRouter's unified
# `reasoning` parameter to turn it off, or to the lowest effort on models where
# reasoning is mandatory, using the metadata /api/v1/models advertises.
# Set to 'false' to keep each model's default reasoning.
OPENROUTER_DISABLE_THINKING = os.getenv('OPENROUTER_DISABLE_THINKING', 'true').lower() == 'true'
MISTRAL_API_ENDPOINT = os.getenv('MISTRAL_API_ENDPOINT', 'https://api.mistral.ai/v1/chat/completions')
DEEPSEEK_API_ENDPOINT = os.getenv('DEEPSEEK_API_ENDPOINT', 'https://api.deepseek.com/chat/completions')
# DeepSeek V4 models (deepseek-v4-flash, deepseek-v4-pro) enable thinking by default,
# wasting ~10-25x tokens on translation. Set to 'false' to keep thinking enabled.
DEEPSEEK_DISABLE_THINKING = os.getenv('DEEPSEEK_DISABLE_THINKING', 'true').lower() == 'true'
POE_API_ENDPOINT = os.getenv('POE_API_ENDPOINT', 'https://api.poe.com/v1/chat/completions')
# Most Poe bots reason by default (gemini-3.6-flash: thinking_level=medium,
# grok-4.5 / kimi-k3: reasoning_effort=high, glm-5.x: enable_thinking=true),
# which burns output tokens translation never uses. The provider asks each bot
# for its lowest reasoning setting, using the schema /v1/models advertises.
# Set to 'false' to keep reasoning enabled.
POE_DISABLE_THINKING = os.getenv('POE_DISABLE_THINKING', 'true').lower() == 'true'
# Some Poe bots search the web by default (gemini-3.6-flash, grok-4.5), which
# inflates the prompt of every chunk with results a self-contained book never
# needs. Set to 'false' to allow retrieval.
POE_DISABLE_WEB_SEARCH = os.getenv('POE_DISABLE_WEB_SEARCH', 'true').lower() == 'true'
NIM_API_ENDPOINT = os.getenv('NIM_API_ENDPOINT', 'https://integrate.api.nvidia.com/v1/chat/completions')

# SRT-specific configuration
# Single knob for both translate and refine: every SRT block sent to the
# LLM contains exactly SRT_LINES_PER_BLOCK subtitles (no char cap). Keeping
# block sizes predictable makes [N] marker accounting reliable across the
# whole file. Lower it for tiny models (e.g. 5 for 4B params), raise it
# for large-context models that handle long structured outputs well.
SRT_LINES_PER_BLOCK = int(os.getenv('SRT_LINES_PER_BLOCK', '10'))

# Retries when a translated unit fails the adapter's structural validation
# (e.g. an SRT block whose LLM response is missing [N] index markers).
# Each retry reinforces the prompt with the exact missing markers.
# Total attempts = 1 + this value. After exhaustion the unit keeps its
# best-effort content and is marked failed (job ends 'partial', retryable).
UNIT_VALIDATION_RETRIES = int(os.getenv('UNIT_VALIDATION_RETRIES', '2'))

# Completeness check for plain-text units (TXT). A translation whose token count
# falls below this ratio of the source's is treated as incomplete (the model
# skipped or summarized part of the chunk) and goes through the same
# retry-then-fail path as other validation failures. Deliberately loose: token
# ratios vary by script (Thai or Korean into English can land near 0.3), and it
# only has to catch whole passages going missing. Set to 0 to disable.
MIN_TRANSLATION_LENGTH_RATIO = float(os.getenv('MIN_TRANSLATION_LENGTH_RATIO', '0.25'))
# Units whose source is shorter than this (in tokens) are not ratio-checked:
# headings and one-liners legitimately change length a lot.
MIN_TOKENS_FOR_LENGTH_CHECK = int(os.getenv('MIN_TOKENS_FOR_LENGTH_CHECK', '100'))

# Write every raw LLM response (before tag extraction) to
# data/raw_responses/<translation_id>.jsonl, one JSON object per LLM call.
# Lets you tell whether an odd word was already in the model's output or was
# introduced later. TXT and SRT jobs only. Off by default: the file holds the
# full model output, reasoning included, and grows with the book.
SAVE_RAW_LLM_RESPONSES = os.getenv('SAVE_RAW_LLM_RESPONSES', 'false').lower() == 'true'

# Translation Attribution
# This adds a discrete attribution to your translations (metadata and end page for EPUB, footer for TXT, comment for SRT)
# Please consider keeping this enabled to support the project and help others discover this free tool!
# The attribution is non-intrusive and placed at the end of files. Thank you for your support!
ATTRIBUTION_ENABLED = os.getenv('ATTRIBUTION_ENABLED', os.getenv('SIGNATURE_ENABLED', 'true')).lower() == 'true'
GENERATOR_NAME = "TranslateBook with LLM (TBL)"
GENERATOR_SOURCE = "https://github.com/hydropix/TranslateBookWithLLM"

# When enabled, translated EPUBs get a short attribution page appended to the end
# of the spine, in addition to the OPF metadata. Requires ATTRIBUTION_ENABLED:
# turning the master switch off disables the page too.
ATTRIBUTION_PAGE_ENABLED = os.getenv('ATTRIBUTION_PAGE_ENABLED', 'true').lower() == 'true'
METADATA_VERSION = "1.0"

# Default languages from environment (optional)
# Source language: Auto-detected from file content (langdetect)
# Target language: Auto-detected from browser language in UI
DEFAULT_SOURCE_LANGUAGE = os.getenv('DEFAULT_SOURCE_LANGUAGE', '')  # Empty = auto-detect
DEFAULT_TARGET_LANGUAGE = os.getenv('DEFAULT_TARGET_LANGUAGE', '')  # Empty = use browser language

# Server configuration
HOST = os.getenv('HOST', '127.0.0.1')
# DNS-rebinding protection (src/api/host_guard.py): extra Host header values the
# server accepts, comma-separated, optional port (e.g. "translate.example.com,nas.lan:5000").
# Loopback names are always accepted. Enforced whenever HOST is a loopback address,
# and also on a non-loopback bind (0.0.0.0) as soon as it is set; left unset there,
# only local-network names and private addresses are accepted.
ALLOWED_HOSTS = os.getenv('ALLOWED_HOSTS', '')
# Resolve OUTPUT_DIR to an absolute path so downstream code (file listing, writes,
# checkpoints) is independent of any later cwd change. A relative value still
# anchors to the cwd at config-load time, which matches the previous behavior
# (os.makedirs was already cwd-relative). The PyInstaller launcher chdir's to its
# data folder before this module is imported, so .exe behavior is preserved.
OUTPUT_DIR = str(Path(os.getenv('OUTPUT_DIR', 'translated_files')).expanduser().resolve())

# Output filename pattern
# Placeholders: {originalName}, {targetLang}, {sourceLang}, {model}, {date}, {datetime}, {ext}
# OUTPUT_FILENAME_PATTERN is loaded via _apply_reloadable_env_settings()

# =============================================================================
# WEBHOOK NOTIFICATIONS
# =============================================================================
# Send an HTTP request to an arbitrary webhook (gotify, ntfy, Discord, Slack,
# Healthchecks, custom curl-like endpoint) when a translation reaches a
# terminal state. Disabled by default; set NOTIFY_WEBHOOK_URL to enable.
#
# Loaded via _apply_reloadable_env_settings() so the web UI can edit them at
# runtime via /api/settings (reload_config() refreshes them without restart).
# notifier.py reads them with `import src.config as cfg; cfg.NOTIFY_*`.

# Debug mode (reload after .env is loaded)
DEBUG_MODE = os.getenv('DEBUG_MODE', 'false').lower() == 'true'


def reload_config():
    """Re-read .env and refresh runtime-mutable settings.

    Call this after the web UI saves to .env so subsequent reads of
    src.config.X (e.g. from config_routes.py) reflect the new values
    without restarting the server.

    Only settings listed in _RELOADABLE_ENV_SETTINGS are refreshed.
    Static settings (chunk sizes, namespaces, prompts) and modules that
    did `from src.config import X` snapshot at import time and are not
    affected — read via `import src.config as cfg; cfg.X` for live values.
    """
    load_dotenv(_env_file, override=True)
    _apply_reloadable_env_settings(env_file_wins=True)
    if _debug_mode or os.getenv('DEBUG_MODE', 'false').lower() == 'true':
        _config_logger.debug("📋 Configuration reloaded from .env")

# Log loaded configuration in debug mode
if DEBUG_MODE or _debug_mode:
    _config_logger.setLevel(logging.DEBUG)
    _config_logger.debug("="*60)
    _config_logger.debug("📋 LOADED CONFIGURATION VALUES:")
    _config_logger.debug("="*60)
    _config_logger.debug(f"   API_ENDPOINT: {API_ENDPOINT}")
    _config_logger.debug(f"   DEFAULT_MODEL: {DEFAULT_MODEL}")
    _config_logger.debug(f"   LLM_PROVIDER: {LLM_PROVIDER}")
    _config_logger.debug(f"   PORT: {PORT}")
    _config_logger.debug(f"   HOST: {HOST}")
    _config_logger.debug(f"   DEFAULT_SOURCE_LANGUAGE: {DEFAULT_SOURCE_LANGUAGE}")
    _config_logger.debug(f"   DEFAULT_TARGET_LANGUAGE: {DEFAULT_TARGET_LANGUAGE}")
    _config_logger.debug(f"   OLLAMA_NUM_CTX: {OLLAMA_NUM_CTX}")
    _config_logger.debug(f"   REQUEST_TIMEOUT: {REQUEST_TIMEOUT}")
    _config_logger.debug(f"   GEMINI_API_KEY: {'***' + GEMINI_API_KEY[-4:] if GEMINI_API_KEY else '(not set)'}")
    _config_logger.debug(f"   OPENAI_API_KEY: {'***' + OPENAI_API_KEY[-4:] if OPENAI_API_KEY else '(not set)'}")
    _config_logger.debug(f"   OPENROUTER_API_KEY: {'***' + OPENROUTER_API_KEY[-4:] if OPENROUTER_API_KEY else '(not set)'}")
    _config_logger.debug(f"   OPENROUTER_MODEL: {OPENROUTER_MODEL}")
    _config_logger.debug(f"   MISTRAL_API_KEY: {'***' + MISTRAL_API_KEY[-4:] if MISTRAL_API_KEY else '(not set)'}")
    _config_logger.debug(f"   MISTRAL_MODEL: {MISTRAL_MODEL}")
    _config_logger.debug(f"   DEEPSEEK_API_KEY: {'***' + DEEPSEEK_API_KEY[-4:] if DEEPSEEK_API_KEY else '(not set)'}")
    _config_logger.debug(f"   DEEPSEEK_MODEL: {DEEPSEEK_MODEL}")
    _config_logger.debug(f"   POE_API_KEY: {'***' + POE_API_KEY[-4:] if POE_API_KEY else '(not set)'}")
    _config_logger.debug(f"   POE_MODEL: {POE_MODEL}")
    _config_logger.debug("="*60)

# Translation tags - Improved for LLM clarity and reliability
TRANSLATE_TAG_IN = "<TRANSLATION>"
TRANSLATE_TAG_OUT = "</TRANSLATION>"
INPUT_TAG_IN = "<SOURCE_TEXT>"
INPUT_TAG_OUT = "</SOURCE_TEXT>"

# ============================================================================
# TAG PLACEHOLDER CONFIGURATION
# ============================================================================
# These placeholders are used to temporarily replace HTML/XML tags during
# translation. The LLM must preserve them exactly in its output.
#
# Unified format: [id0], [id1], [id2], ...
# - Semantic naming helps LLM understand these are identifiers
# - Compact format reduces token usage
# - Adjacent tags are grouped into single placeholders
# - Strict validation ensures placeholder integrity

# Single unified format
PLACEHOLDER_PREFIX = "[id"
"""Prefix for tag placeholders (e.g., [id in [id0])"""

PLACEHOLDER_SUFFIX = "]"
"""Suffix for tag placeholders (e.g., ] in [id0])"""

PLACEHOLDER_PATTERN = r'\[id(\d+)\]'
"""Regex pattern for placeholders (e.g., [id0])"""

# =============================================================================
# TOKEN ALIGNMENT FALLBACK CONFIGURATION (Phase 2)
# =============================================================================
# When LLM fails to preserve placeholders correctly, use word-level alignment
# to reinsert them at semantically correct positions.

EPUB_TOKEN_ALIGNMENT_ENABLED = os.getenv('EPUB_TOKEN_ALIGNMENT_ENABLED', 'true').lower() == 'true'
"""Enable token alignment fallback for EPUB translation (Phase 2)"""

SOURCE_RESIDUE_CHECK_ENABLED = os.getenv('SOURCE_RESIDUE_CHECK_ENABLED', 'true').lower() == 'true'
"""Check every translated chunk for text left in the source language (issue #270).

A chunk that still holds a long run of a script only the source language uses,
or that comes back identical to its source, is retried once with a stricter
prompt. If a non-Latin source script is still left after that retry, the chunk
is recorded as untranslated so a resume or a repair pass retries it; an echo or
leftover Latin text is accepted after the retry, since it is often legitimate
(bibliographies, names, code, quotations). Set to false to accept every answer
as before."""

EPUB_SCRIPT_NORMALIZATION_ENABLED = os.getenv(
    'EPUB_SCRIPT_NORMALIZATION_ENABLED', 'true').lower() == 'true'
"""Enable source-script (CJK) typography normalization for translated EPUBs:
rewrites CJK font stacks/indent/leading/writing-mode in stylesheets and inline
styles, and drops reader-specific font-override OPF metas, when translating a
CJK-authored EPUB to a non-CJK target (src/core/epub/cjk_typography.py)."""

EPUB_TRANSLATE_METADATA_ENABLED = os.getenv(
    'EPUB_TRANSLATE_METADATA_ENABLED', 'true').lower() == 'true'
"""Enable packaging-metadata localization for translated EPUBs: one extra LLM
call per book translates dc:title and dc:description, and the translated title
is propagated to every NCX docTitle (src/core/epub/metadata_translator.py).
dc:creator is never touched."""

EPUB_TOKEN_ALIGNMENT_METHOD = os.getenv('EPUB_TOKEN_ALIGNMENT_METHOD', 'proportional')
"""
Alignment method to use:
- 'proportional': Simple position-based alignment (fast, no dependencies)
- 'advanced': Future - could add ML-based alignment
"""


def detect_placeholder_mode(text: str) -> tuple:
    """
    Returns the unified placeholder format [idN].

    Args:
        text: Text (parameter kept for backward compatibility but unused)

    Returns:
        Tuple of (prefix, suffix, pattern) for the [idN] format
    """
    return (PLACEHOLDER_PREFIX, PLACEHOLDER_SUFFIX, PLACEHOLDER_PATTERN)


def create_placeholder(tag_num: int, prefix: str = None, suffix: str = None) -> str:
    """
    Create a placeholder string for a given tag number.

    Args:
        tag_num: Tag number
        prefix: Optional custom prefix (defaults to PLACEHOLDER_PREFIX)
        suffix: Optional custom suffix (defaults to PLACEHOLDER_SUFFIX)

    Returns:
        Placeholder string like [id0]
    """
    if prefix is None:
        prefix = PLACEHOLDER_PREFIX
    if suffix is None:
        suffix = PLACEHOLDER_SUFFIX
    return f"{prefix}{tag_num}{suffix}"


def create_example_placeholder(prefix: str = None, suffix: str = None) -> str:
    """
    Create an example placeholder for documentation/prompts.

    Args:
        prefix: Optional custom prefix
        suffix: Optional custom suffix

    Returns:
        Example placeholder like [id0]
    """
    return create_placeholder(0, prefix, suffix)


def detect_format_from_placeholder(sample_placeholder: str) -> str:
    """
    Returns the unified format name.

    Args:
        sample_placeholder: A sample placeholder (parameter kept for backward compatibility)

    Returns:
        Format name (always "id" for [idN] format)
    """
    return "id"


# Sentence terminators
SENTENCE_TERMINATORS = tuple(list(".!?") + ['."', '?"', '!"', '."', ".'", "?'", "!'", ":", ".)"])
# Full-width CJK terminators (Chinese, Japanese), with the closing quotes that
# commonly follow them. Without these a CJK paragraph never splits at sentence
# level and an oversized paragraph is sent to the LLM as one huge chunk.
SENTENCE_TERMINATORS = SENTENCE_TERMINATORS + (
    "。", "！", "？",                      # 。 ！ ？
    "。”", "！”", "？”",  # 。” ！” ？”
    "。」", "！」", "？」",  # 。」 ！」 ？」
    "。』", "！』", "？』",  # 。』 ！』 ？』
)

# EPUB-specific configuration
NAMESPACES = {
    'opf': 'http://www.idpf.org/2007/opf',
    'dc': 'http://purl.org/dc/elements/1.1/',
    'xhtml': 'http://www.w3.org/1999/xhtml',
    'epub': 'http://www.idpf.org/2007/ops'
}

IGNORED_TAGS_EPUB = [
    '{http://www.w3.org/1999/xhtml}script',
    '{http://www.w3.org/1999/xhtml}style',
    '{http://www.w3.org/1999/xhtml}meta',
    '{http://www.w3.org/1999/xhtml}link'
]

CONTENT_BLOCK_TAGS_EPUB = [
    '{http://www.w3.org/1999/xhtml}p', '{http://www.w3.org/1999/xhtml}div',
    '{http://www.w3.org/1999/xhtml}li', '{http://www.w3.org/1999/xhtml}h1',
    '{http://www.w3.org/1999/xhtml}h2', '{http://www.w3.org/1999/xhtml}h3',
    '{http://www.w3.org/1999/xhtml}h4', '{http://www.w3.org/1999/xhtml}h5',
    '{http://www.w3.org/1999/xhtml}h6', '{http://www.w3.org/1999/xhtml}blockquote',
    '{http://www.w3.org/1999/xhtml}td', '{http://www.w3.org/1999/xhtml}th',
    '{http://www.w3.org/1999/xhtml}caption',
    '{http://www.w3.org/1999/xhtml}dt', '{http://www.w3.org/1999/xhtml}dd'
]

# Model family context size defaults (shared across providers)
# Used as fallback when context size cannot be detected from the server
# NOTE: Order matters! More specific patterns (gpt-4) must come before generic ones (gpt)
MODEL_FAMILY_CONTEXT_DEFAULTS = {
    "gpt-4": 128000,  # Must come before "gpt"
    "gpt": 8192,
    "claude": 100000,
    "deepseek": 64000,  # DeepSeek V3 models have 64K context
    "mistral": 32000,  # Mistral small has 32K, large/medium have 128K
    "gemma": 8192,
    "qwen": 8192,
    "llama": 4096,
    "phi": 2048,
}
DEFAULT_CONTEXT_FALLBACK = 2048


def _live(name: str):
    """Dataclass default resolved at instantiation from this module's globals."""
    return field(default_factory=lambda: globals()[name])


@dataclass
class TranslationConfig:
    """Unified configuration for both CLI and web interfaces.

    Defaults that come from settings are resolved when an instance is
    created, from the current module globals, so values refreshed by
    reload_config() (or patched in tests) reach new instances.
    """

    # Core settings
    source_language: str = _live('DEFAULT_SOURCE_LANGUAGE')
    target_language: str = _live('DEFAULT_TARGET_LANGUAGE')
    model: str = _live('DEFAULT_MODEL')
    api_endpoint: str = _live('API_ENDPOINT')

    # LLM Provider settings (credentials live in ProviderConfig)
    llm_provider: str = _live('LLM_PROVIDER')

    # LLM parameters
    timeout: int = _live('REQUEST_TIMEOUT')
    max_attempts: int = _live('MAX_TRANSLATION_ATTEMPTS')
    retry_delay: int = 2  # Fixed retry delay in seconds
    context_window: int = _live('OLLAMA_NUM_CTX')

    # Context optimization
    auto_adjust_context: bool = _live('AUTO_ADJUST_CONTEXT')
    min_chunk_size: int = _live('MIN_CHUNK_SIZE')
    max_chunk_size: int = _live('MAX_CHUNK_SIZE')

    # Token-based chunking
    max_tokens_per_chunk: int = _live('MAX_TOKENS_PER_CHUNK')
    soft_limit_ratio: float = _live('SOFT_LIMIT_RATIO')

    # Parallel translation (concurrent chunks). Effective value is resolved at
    # run time via resolve_parallel_workers() so local providers stay at 1.
    parallel_workers: int = _live('PARALLEL_TRANSLATIONS')

    # Interface-specific
    interface_type: str = "cli"  # or "web"
    enable_colors: bool = True
    enable_interruption: bool = False

    @classmethod
    def from_cli_args(cls, args) -> 'TranslationConfig':
        """Create config from CLI arguments"""
        return cls(
            source_language=args.source_lang,
            target_language=args.target_lang,
            model=args.model,
            api_endpoint=getattr(args, "api_endpoint", None) or API_ENDPOINT,
            interface_type="cli",
            enable_colors=not args.no_color,
            llm_provider=getattr(args, 'provider', LLM_PROVIDER),
            max_tokens_per_chunk=getattr(args, 'max_tokens_per_chunk', MAX_TOKENS_PER_CHUNK),
            soft_limit_ratio=getattr(args, 'soft_limit_ratio', SOFT_LIMIT_RATIO),
            parallel_workers=getattr(args, 'parallel', PARALLEL_TRANSLATIONS)
        )

    @classmethod
    def from_web_request(cls, request_data: dict) -> 'TranslationConfig':
        """Create config from web request data"""
        # Floor the chunker budget at MIN_CHUNK_SIZE_TOKENS to avoid
        # over-fragmentation. There is no upper bound: the usable ceiling depends
        # on the provider's context window and on how well the model holds a long
        # passage together, so it is the user's call. Falls back to the .env
        # default if the field is absent or malformed.
        try:
            requested_max_tokens = int(request_data.get('max_tokens_per_chunk', MAX_TOKENS_PER_CHUNK))
            clamped_max_tokens = max(MIN_CHUNK_SIZE_TOKENS, requested_max_tokens)
        except (TypeError, ValueError):
            clamped_max_tokens = MAX_TOKENS_PER_CHUNK

        # Clamp parallel workers to [1, MAX_PARALLEL_TRANSLATIONS], falling back
        # to the .env default when absent or malformed.
        try:
            requested_workers = int(request_data.get('parallel_workers', PARALLEL_TRANSLATIONS))
            clamped_workers = max(1, min(MAX_PARALLEL_TRANSLATIONS, requested_workers))
        except (TypeError, ValueError):
            clamped_workers = PARALLEL_TRANSLATIONS

        return cls(
            source_language=request_data.get('source_language', DEFAULT_SOURCE_LANGUAGE),
            target_language=request_data.get('target_language', DEFAULT_TARGET_LANGUAGE),
            model=request_data.get('model', DEFAULT_MODEL),
            api_endpoint=request_data.get('llm_api_endpoint', API_ENDPOINT),
            timeout=request_data.get('timeout', REQUEST_TIMEOUT),
            max_attempts=request_data.get('max_attempts', MAX_TRANSLATION_ATTEMPTS),
            retry_delay=request_data.get('retry_delay', 2),
            context_window=request_data.get('context_window', OLLAMA_NUM_CTX),
            auto_adjust_context=request_data.get('auto_adjust_context', AUTO_ADJUST_CONTEXT),
            min_chunk_size=request_data.get('min_chunk_size', MIN_CHUNK_SIZE),
            max_chunk_size=request_data.get('max_chunk_size', MAX_CHUNK_SIZE),
            interface_type="web",
            enable_interruption=True,
            llm_provider=request_data.get('llm_provider', LLM_PROVIDER),
            max_tokens_per_chunk=clamped_max_tokens,
            soft_limit_ratio=request_data.get('soft_limit_ratio', SOFT_LIMIT_RATIO),
            parallel_workers=clamped_workers
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            'source_language': self.source_language,
            'target_language': self.target_language,
            'model': self.model,
            'api_endpoint': self.api_endpoint,
            'timeout': self.timeout,
            'max_attempts': self.max_attempts,
            'retry_delay': self.retry_delay,
            'context_window': self.context_window,
            'llm_provider': self.llm_provider,
            'max_tokens_per_chunk': self.max_tokens_per_chunk,
            'soft_limit_ratio': self.soft_limit_ratio,
            'parallel_workers': self.parallel_workers
        }


def detect_placeholder_format_in_text(text: str) -> tuple:
    """
    Returns the unified placeholder format [idN].

    Args:
        text: Text (parameter kept for backward compatibility but unused)

    Returns:
        (prefix, suffix) tuple for [idN] format

    Example:
        >>> detect_placeholder_format_in_text("Hello [id0] world [id1]")
        ("[id", "]")
    """
    return PLACEHOLDER_PREFIX, PLACEHOLDER_SUFFIX


def detect_existing_placeholder_format(text: str) -> tuple:
    """
    Returns the unified placeholder format [idN].

    Args:
        text: Text (parameter kept for backward compatibility but unused)

    Returns:
        Tuple of (prefix, suffix, pattern) for the [idN] format

    Example:
        >>> detect_existing_placeholder_format("Hello [id0] world [id1]")
        ("[id", "]", r'\\[id(\\d+)\\]')
    """
    return (PLACEHOLDER_PREFIX, PLACEHOLDER_SUFFIX, PLACEHOLDER_PATTERN)
