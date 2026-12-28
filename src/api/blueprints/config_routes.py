"""
Configuration and health check routes
"""
import errno
import os
import sys
import asyncio
import json
import logging
import requests
import re
import tempfile
import threading
import time
from urllib.parse import urlparse
from flask import Blueprint, request, jsonify, render_template, make_response
from pathlib import Path

from src.core.adapters.translate_file import FILE_TYPE_BY_EXTENSION
from src.utils.env_values import UnsafeEnvValueError, format_env_value, has_env_reference
from src.utils.webhook_secrets import (
    mask_webhook_url,
    mask_webhook_headers,
    mask_webhook_payload,
    unmask_webhook_url,
    unmask_webhook_headers,
    unmask_webhook_payload,
    same_origin,
    has_mask,
)

# UI locales served by /static/locales/<code>/*.json. Keep in sync with the
# SUPPORTED_LOCALES constant in src/web/static/js/i18n/i18n.js. The list is
# small enough that duplication beats a separate config file for now.
SUPPORTED_UI_LOCALES = ['en', 'fr', 'es', 'de', 'zh-CN', 'ja', 'ko']
UI_LOCALE_COOKIE = 'ui_locale'
UI_LOCALE_COOKIE_MAX_AGE = 60 * 60 * 24 * 365  # 1 year


# Announced by /api/health and /api/config.
SUPPORTED_FORMATS = list(dict.fromkeys(FILE_TYPE_BY_EXTENSION.values()))


def resolve_ui_locale(req):
    """Pick the UI locale to render the page with.

    Order: explicit cookie (user's last choice) → Accept-Language best match
    → 'en'. Returning the code is enough; i18next-http-backend loads the
    JSON files asynchronously from /static/locales/<code>/.
    """
    cookie_locale = req.cookies.get(UI_LOCALE_COOKIE)
    if cookie_locale in SUPPORTED_UI_LOCALES:
        return cookie_locale
    best = req.accept_languages.best_match(SUPPORTED_UI_LOCALES)
    return best or 'en'


def get_base_path():
    """Get base path for resources (templates, static files)"""
    # In PyInstaller bundle, use the temporary extraction directory
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.getcwd()


def get_config_path():
    """Get base path for configuration files (.env)"""
    return os.getcwd()

import src.config as _config
from src.config import reload_config
from src import __version__
from src.core.llm.base import normalize_api_keys
from src.utils.openai_models import OPENAI_DEFAULT_MODEL, OPENAI_STATIC_MODELS
from src.api.api_keys import resolve_api_key as _resolve_api_key
from src.core.llm.credentials import PROVIDER_KEY_SETTINGS
from src.core.llm.upstream_detail import may_show_upstream_text
from src.api.services.endpoint_validator import DEFAULT_ALLOWED_HOSTS, EndpointValidator
from src.api.services.credential_guard import (
    DROP as GUARD_DROP,
    guard_request_credentials,
)

# Setup logger for this module
logger = logging.getLogger('config_routes')
if _config.DEBUG_MODE:
    logger.setLevel(logging.DEBUG)


# --- Model-listing probes against a request-chosen endpoint -----------------
# /api/models may fetch an address the client picked (LM Studio, Ollama on the
# LAN), and the endpoint allowlist deliberately admits private hosts. These
# helpers keep that probe from becoming a read primitive: the upstream body is
# logged, never echoed back, and only well-formed model names are returned.
_MODEL_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:/@+\-]{0,199}$')


def _strip_query_and_fragment(url):
    """Drop ``?query`` and ``#fragment`` so a fixed path suffix stays a suffix."""
    return url.split('#', 1)[0].split('?', 1)[0]


def _is_model_name(value):
    return isinstance(value, str) and bool(_MODEL_NAME_RE.match(value))


# llama.cpp and similar servers name a model after its weights file, path and
# blanks included. Only the extension makes such a string a model name.
_MODEL_FILE_RE = re.compile(r'^[^\x00-\x1f<>"]{1,300}\.(?:gguf|ggml|bin|safetensors)$', re.IGNORECASE)


def _is_local_model_id(value):
    return _is_model_name(value) or (
        isinstance(value, str) and bool(_MODEL_FILE_RE.match(value)))


def _is_displayable_model_id(value):
    """Any one-line name: "Mistral Small 24B", "GPT 4o (Azure)", non-Latin names."""
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 300 and value.isprintable()


# --- UI preferences shared across devices ------------------------------------
# A small JSON document holding the browser-side preferences the user wants to
# follow them from one device to the next. It lives under `data/` because that
# is the only directory (with translated_files/) mounted as a Docker volume, so
# it survives a container restart.
_PREFERENCES_LOCK = threading.Lock()

# Serialises read-modify-write cycles on .env (POST /api/settings): two
# concurrent saves must not interleave and drop each other's keys.
_ENV_FILE_LOCK = threading.Lock()

# Write-path caps. They keep the document small enough to stay a preference
# store and not become an arbitrary key/value service.
_MAX_PREFERENCE_KEYS = 100
_MAX_PREFERENCE_KEY_CHARS = 64
_MAX_PREFERENCE_VALUE_CHARS = 2048


def _preferences_path() -> Path:
    """Resolve the preferences file at call time (not import time).

    Tests monkeypatch `get_config_path`, so this must never be cached at
    module load.
    """
    return Path(get_config_path()) / 'data' / 'preferences.json'


def _read_preferences() -> dict:
    """Return the stored preferences, or `{}` when unavailable.

    Missing file, unreadable file, invalid JSON and a valid JSON document that
    is not an object all degrade to an empty dict — a corrupt file must never
    keep the UI from loading.
    """
    path = _preferences_path()
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read preferences from {path}: {e}")
        return {}

    if not isinstance(data, dict):
        logger.warning(f"Ignoring preferences at {path}: not a JSON object")
        return {}
    return data


def _validate_preferences(body):
    """Validate a preferences document.

    Returns an error message describing the first problem found, or None when
    the document is acceptable. Values are restricted to scalars: no None and
    no nested containers, which keeps the document flat, bounded, and unusable
    as a hiding place for structured payloads.
    """
    if not isinstance(body, dict):
        return "Preferences must be a JSON object"

    if len(body) > _MAX_PREFERENCE_KEYS:
        return f"Too many preference keys (max {_MAX_PREFERENCE_KEYS})"

    for key, value in body.items():
        if not isinstance(key, str):
            return "Preference keys must be strings"
        if not 1 <= len(key) <= _MAX_PREFERENCE_KEY_CHARS:
            return f"Preference key length must be 1-{_MAX_PREFERENCE_KEY_CHARS} characters"
        if isinstance(value, str):
            if len(value) > _MAX_PREFERENCE_VALUE_CHARS:
                return (
                    f"Preference '{key}' exceeds the "
                    f"{_MAX_PREFERENCE_VALUE_CHARS}-character limit"
                )
        elif not isinstance(value, (bool, int, float)):
            return f"Preference '{key}' must be a string, number, or boolean"

    return None


def _write_preferences(prefs: dict) -> None:
    """Persist the preferences document atomically.

    Writes a temporary file next to the target and os.replace()s it in, so a
    concurrent reader never observes a half-written document.
    """
    path = _preferences_path()
    parent = path.parent
    with _PREFERENCES_LOCK:
        parent.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w',
                encoding='utf-8',
                dir=parent,
                prefix='preferences-',
                suffix='.tmp',
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                json.dump(prefs, tmp, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def create_config_blueprint(server_session_id=None):
    """Create and configure the config blueprint

    Args:
        server_session_id: Server session ID from state manager (optional, generates new if not provided)
    """
    bp = Blueprint('config', __name__)

    # Store server startup time/session ID to detect restarts
    # Use provided session_id from state_manager if available, otherwise generate new
    # Ensure it's an integer for consistency with health check response
    startup_time = int(server_session_id) if server_session_id else int(time.time())

    @bp.route('/')
    def serve_interface():
        """Serve the main translation interface.

        Switched from send_from_directory to render_template so Jinja can
        inject the initial UI locale into the HTML — that avoids the
        English flash on first paint when the user prefers another locale.
        """
        base_path = get_base_path()
        templates_dir = os.path.join(base_path, 'src', 'web', 'templates')
        interface_path = os.path.join(templates_dir, 'translation_interface.html')
        if not os.path.exists(interface_path):
            return f"<h1>Error: Interface not found</h1><p>Looked in: {interface_path}</p>", 404

        from src.api.auth import API_TOKEN
        return render_template(
            'translation_interface.html',
            initial_locale=resolve_ui_locale(request),
            supported_locales=SUPPORTED_UI_LOCALES,
            app_version=__version__,
            # Per-session token handed to the SPA so it can authenticate every
            # /api/ call and the Socket.IO handshake (issue #210). Same-origin
            # delivery means a foreign page cannot read it.
            api_token=API_TOKEN,
        )

    @bp.route('/api/ui-locale', methods=['POST'])
    def set_ui_locale():
        """Persist the user's UI locale choice in a long-lived cookie.

        The client also calls i18next.changeLanguage() to swap the running
        UI; this route exists so the next full page load renders the right
        locale server-side (no English flash).
        """
        data = request.get_json(silent=True) or {}
        locale = data.get('locale')
        if locale not in SUPPORTED_UI_LOCALES:
            return jsonify({"success": False, "error": f"Unsupported locale: {locale}"}), 400

        response = make_response(jsonify({"success": True, "locale": locale}))
        response.set_cookie(
            UI_LOCALE_COOKIE,
            locale,
            max_age=UI_LOCALE_COOKIE_MAX_AGE,
            samesite='Lax',
            httponly=True,
        )
        return response

    @bp.route('/api/ui-locale', methods=['GET'])
    def get_ui_locale():
        """Return the locale the server would pick for this request."""
        return jsonify({
            "locale": resolve_ui_locale(request),
            "supported": SUPPORTED_UI_LOCALES,
        })

    @bp.route('/api/health', methods=['GET'])
    def health_check():
        """API health check endpoint"""
        return jsonify({
            "status": "ok",
            "message": "Translation API is running",
            "translate_module": "loaded",
            "ollama_default_endpoint": _config.API_ENDPOINT,
            "supported_formats": SUPPORTED_FORMATS,
            "version": __version__,
            "startup_time": startup_time,  # Used to detect server restarts
            "session_id": startup_time  # Alias for compatibility with LifecycleManager
        })

    @bp.route('/api/models', methods=['GET', 'POST'])
    def get_available_models():
        """Get available models from Ollama, Gemini, or OpenRouter

        Supports both GET and POST methods:
        - GET: For Ollama (no API key needed) or legacy calls
        - POST: For providers requiring API keys (Gemini, OpenRouter) - more secure
        """
        if request.method == 'POST':
            data = request.get_json() or {}
            provider = data.get('provider', 'ollama')
            api_key = data.get('api_key')
        else:
            # GET method - for Ollama or legacy compatibility
            provider = request.args.get('provider', 'ollama')
            api_key = request.args.get('api_key')

        if provider == 'gemini':
            return _get_gemini_models(api_key)
        elif provider == 'openrouter':
            return _get_openrouter_models(api_key)
        elif provider == 'mistral':
            return _get_mistral_models(api_key)
        elif provider == 'deepseek':
            return _get_deepseek_models(api_key)
        elif provider == 'poe':
            return _get_poe_models(api_key)
        elif provider == 'nim':
            return _get_nim_models(api_key)
        elif provider == 'openai':
            # Get endpoint from request for LM Studio support
            if request.method == 'POST':
                api_endpoint = data.get('api_endpoint', 'https://api.openai.com/v1/chat/completions')
            else:
                api_endpoint = request.args.get('api_endpoint', 'https://api.openai.com/v1/chat/completions')
            return _get_openai_models(api_key, api_endpoint)
        else:
            return _get_ollama_models()

    @bp.route('/api/config', methods=['GET'])
    def get_default_config():
        """Get default configuration values"""
        # For API keys, send a masked indicator if configured, empty string if not.
        # Also expose the pool size so the UI can signal active multi-key rotation.
        def mask_api_key(raw):
            """Return (masked_last_key, key_count). Empty/0 means not configured."""
            keys = normalize_api_keys(raw)
            if not keys:
                return "", 0
            last = keys[-1]
            masked = "***" + last[-4:] if len(last) > 4 else "***"
            return masked, len(keys)

        key_status = {
            provider: mask_api_key(getattr(_config, setting, ''))
            for provider, setting in PROVIDER_KEY_SETTINGS.items()
        }
        key_fields = {}
        for provider, (masked, _count) in key_status.items():
            key_fields[f"{provider}_api_key"] = masked
        for provider, (_masked, count) in key_status.items():
            key_fields[f"{provider}_api_key_count"] = count
        for provider, (_masked, count) in key_status.items():
            key_fields[f"{provider}_api_key_configured"] = count > 0

        config_response = {
            "api_endpoint": _config.API_ENDPOINT,
            "ollama_api_endpoint": _config.OLLAMA_API_ENDPOINT,
            "openai_api_endpoint": _config.OPENAI_API_ENDPOINT,
            "llm_provider": _config.LLM_PROVIDER,
            "default_model": _config.DEFAULT_MODEL,
            "default_source_language": _config.DEFAULT_SOURCE_LANGUAGE,
            "default_target_language": _config.DEFAULT_TARGET_LANGUAGE,
            "timeout": _config.REQUEST_TIMEOUT,
            "context_window": _config.OLLAMA_NUM_CTX,
            "max_attempts": _config.MAX_TRANSLATION_ATTEMPTS,
            "retry_delay": _config.RETRY_BASE_DELAY,
            "supported_formats": SUPPORTED_FORMATS,
            **key_fields,
            "output_filename_pattern": _config.OUTPUT_FILENAME_PATTERN,
            "max_tokens_per_chunk": int(_config.MAX_TOKENS_PER_CHUNK),
            "parallel_translations": int(_config.PARALLEL_TRANSLATIONS),
            "max_parallel_translations": int(_config.MAX_PARALLEL_TRANSLATIONS),
            "disable_auto_pause": str(_config.DISABLE_AUTO_PAUSE).strip().lower() == 'true',
            "write_failure_report": str(_config.WRITE_FAILURE_REPORT).strip().lower() == 'true',
            "reasoning_effort": _config.REASONING_EFFORT or "",
            # Webhook notifications: secrets in the URL and header values are
            # masked (see webhook_secrets). save_settings() restores the stored
            # value when the masked text comes back unchanged.
            "notify_webhook_url": mask_webhook_url(_config.NOTIFY_WEBHOOK_URL),
            "notify_webhook_method": _config.NOTIFY_WEBHOOK_METHOD,
            "notify_webhook_headers": mask_webhook_headers(_config.NOTIFY_WEBHOOK_HEADERS),
            "notify_webhook_payload": mask_webhook_payload(_config.NOTIFY_WEBHOOK_PAYLOAD),
            "notify_on_success": bool(_config.NOTIFY_ON_SUCCESS),
            "notify_on_failure": bool(_config.NOTIFY_ON_FAILURE),
            "notify_on_interruption": bool(_config.NOTIFY_ON_INTERRUPTION),
            "notify_timeout_seconds": int(_config.NOTIFY_TIMEOUT_SECONDS),
            "notify_configured": bool(_config.NOTIFY_WEBHOOK_URL)
        }

        return jsonify(config_response)

    @bp.route('/api/config/max-tokens', methods=['GET'])
    def get_max_tokens():
        """Get MAX_TOKENS_PER_CHUNK configuration value for UI preview height adjustment"""
        return jsonify({
            "max_tokens_per_chunk": _config.MAX_TOKENS_PER_CHUNK
        })

    def _first_key(raw):
        """Pick the first usable key from a (possibly comma-separated) value.

        Use for HTTP endpoints called directly (model listings) where only a
        single valid key is needed for the read — rotation only matters for the
        translation path.
        """
        keys = normalize_api_keys(raw)
        return keys[0] if keys else None

    def _fetch_provider_models(
        *,
        provided_api_key,
        env_var,
        config_api_key,
        config_default_model,
        provider_class,
        fallback_model,
        status_prefix,
        display_name,
        api_key_missing_message,
        get_models_kwargs=None,
        model_name_field='id',
        include_model_names_on_error=True,
    ):
        """Shared listing for cloud providers exposing `get_available_models()`.

        Factors out the 5 nearly-identical model-listing flows (openrouter,
        mistral, deepseek, poe, gemini). Each wrapper supplies its provider
        class, config values, and a few small quirks (Gemini reads model 'name'
        instead of 'id' and historically omits model_names from error bodies;
        OpenRouter passes text_only=True).

        Behavior is identical to the previous per-provider functions — kwargs
        let each caller preserve its exact response shape and messages.
        """
        api_key = _resolve_api_key(provided_api_key, env_var, config_api_key)
        default_model = config_default_model if config_default_model else fallback_model

        def _error_body(status, message):
            body = {
                "models": [],
                "default": default_model,
                "status": status,
                "count": 0,
                "error": message,
            }
            if include_model_names_on_error:
                body["model_names"] = []
            return body

        if not api_key:
            return jsonify(_error_body("api_key_missing", api_key_missing_message))

        try:
            provider = provider_class(api_key=api_key)
            models = asyncio.run(provider.get_available_models(**(get_models_kwargs or {})))

            if not models:
                return jsonify(_error_body(
                    f"{status_prefix}_error",
                    f"Failed to retrieve {display_name} models"
                ))

            model_names = [m[model_name_field] for m in models]
            resolved_default = default_model
            if resolved_default not in model_names and model_names:
                resolved_default = model_names[0]

            return jsonify({
                "models": models,
                "model_names": model_names,
                "default": resolved_default,
                "status": f"{status_prefix}_connected",
                "count": len(models)
            })

        except Exception as e:
            return jsonify(_error_body(
                f"{status_prefix}_error",
                f"Error connecting to {display_name} API: {str(e)}"
            ))

    def _get_openrouter_models(provided_api_key=None):
        """Get available text-only models from OpenRouter API"""
        from src.core.llm import OpenRouterProvider
        return _fetch_provider_models(
            provided_api_key=provided_api_key,
            env_var='OPENROUTER_API_KEY',
            config_api_key=_config.OPENROUTER_API_KEY,
            config_default_model=_config.OPENROUTER_MODEL,
            provider_class=OpenRouterProvider,
            fallback_model="anthropic/claude-sonnet-5.5",
            status_prefix="openrouter",
            display_name="OpenRouter",
            api_key_missing_message=(
                "OpenRouter API key is required. Set OPENROUTER_API_KEY "
                "environment variable or pass api_key parameter."
            ),
            get_models_kwargs={"text_only": True},
        )

    def _get_mistral_models(provided_api_key=None):
        """Get available models from Mistral API"""
        from src.core.llm import MistralProvider
        return _fetch_provider_models(
            provided_api_key=provided_api_key,
            env_var='MISTRAL_API_KEY',
            config_api_key=_config.MISTRAL_API_KEY,
            config_default_model=_config.MISTRAL_MODEL,
            provider_class=MistralProvider,
            fallback_model="mistral-large-latest",
            status_prefix="mistral",
            display_name="Mistral",
            api_key_missing_message=(
                "Mistral API key is required. Set MISTRAL_API_KEY "
                "environment variable or pass api_key parameter."
            ),
        )

    def _get_deepseek_models(provided_api_key=None):
        """Get available models from DeepSeek API"""
        from src.core.llm import DeepSeekProvider
        return _fetch_provider_models(
            provided_api_key=provided_api_key,
            env_var='DEEPSEEK_API_KEY',
            config_api_key=_config.DEEPSEEK_API_KEY,
            config_default_model=_config.DEEPSEEK_MODEL,
            provider_class=DeepSeekProvider,
            fallback_model="deepseek-v4-pro",
            status_prefix="deepseek",
            display_name="DeepSeek",
            api_key_missing_message=(
                "DeepSeek API key is required. Set DEEPSEEK_API_KEY "
                "environment variable or pass api_key parameter."
            ),
        )

    def _get_poe_models(provided_api_key=None):
        """Get available models from Poe API"""
        from src.core.llm.providers.poe import PoeProvider
        return _fetch_provider_models(
            provided_api_key=provided_api_key,
            env_var='POE_API_KEY',
            config_api_key=_config.POE_API_KEY,
            config_default_model=_config.POE_MODEL,
            provider_class=PoeProvider,
            fallback_model="claude-sonnet-5.5",
            status_prefix="poe",
            display_name="Poe",
            api_key_missing_message="Poe API key is required. Get your key at https://poe.com/api_key",
        )

    def _get_nim_models(provided_api_key=None):
        """Get available models from NVIDIA NIM API"""
        api_key = _first_key(_resolve_api_key(provided_api_key, 'NIM_API_KEY', _config.NIM_API_KEY))

        # Use NIM_MODEL from .env, fallback to meta/llama-3.1-8b-instruct
        default_model = _config.NIM_MODEL if _config.NIM_MODEL else "meta/llama-3.1-8b-instruct"

        if not api_key:
            return jsonify({
                "models": [],
                "model_names": [],
                "default": default_model,
                "status": "api_key_missing",
                "count": 0,
                "error": "NVIDIA NIM API key is required. Get your key at https://build.nvidia.com/"
            })

        try:
            # Determine base URL from endpoint
            base_url = _config.NIM_API_ENDPOINT.replace('/chat/completions', '').rstrip('/')
            models_url = f"{base_url}/models"
            headers = {'Authorization': f'Bearer {api_key}'}

            response = requests.get(models_url, headers=headers, timeout=10)

            if response.status_code == 200:
                data = response.json()
                models_data = data.get('data', [])

                if models_data:
                    # Keywords indicating non-chat models
                    non_chat_keywords = [
                        # Embeddings & retrieval
                        'embed', 'rerank', 'bge', 'arctic-embed',
                        # Vision & multimodal
                        'vision', 'vlm', '-vl-', '-vl', 'clip', 'neva', 'vila', 'fuyu',
                        'deplot', 'paligemma', 'kosmos', 'multimodal',
                        'cosmos', 'streampetr',
                        # Code-specific
                        'starcoder', 'codellama', 'codegemma', 'usdcode',
                        'coder', 'codestral', 'code-instruct',
                        # Safety & moderation
                        'guard', 'safety', 'shield',
                        # Audio/speech
                        'whisper', 'parakeet', 'canary', 'fastpitch',
                        # Other non-chat
                        'gliner', 'parse', 'reward', 'mathstral',
                    ]
                    # Known base models (not instruct/chat)
                    base_models = {
                        'google/gemma-2b', 'google/gemma-7b', 'google/recurrentgemma-2b',
                        'nvidia/mistral-nemo-minitron-8b-base', 'mistralai/mixtral-8x22b-v0.1',
                    }

                    models = []
                    for m in models_data:
                        model_id = m.get('id', '')
                        model_lower = model_id.lower()
                        if any(kw in model_lower for kw in non_chat_keywords):
                            continue
                        if model_id in base_models:
                            continue
                        models.append({
                            'id': model_id,
                            'name': model_id,
                            'owned_by': m.get('owned_by', 'nvidia')
                        })

                    # Sort models by name
                    models.sort(key=lambda x: x['name'].lower())

                    if models:
                        model_ids = [m['id'] for m in models]
                        if default_model not in model_ids and model_ids:
                            default_model = model_ids[0]
                        return jsonify({
                            "models": models,
                            "model_names": model_ids,
                            "default": default_model,
                            "status": "nim_connected",
                            "count": len(models)
                        })

            # If API call failed, return empty with error
            return jsonify({
                "models": [],
                "model_names": [],
                "default": default_model,
                "status": "nim_error",
                "count": 0,
                "error": f"Failed to retrieve NVIDIA NIM models (HTTP {response.status_code})"
            })

        except requests.exceptions.ConnectionError:
            return jsonify({
                "models": [],
                "model_names": [],
                "default": default_model,
                "status": "nim_error",
                "count": 0,
                "error": "Could not connect to NVIDIA NIM API. Check your internet connection."
            })
        except Exception as e:
            return jsonify({
                "models": [],
                "model_names": [],
                "default": default_model,
                "status": "nim_error",
                "count": 0,
                "error": f"Error connecting to NVIDIA NIM API: {str(e)}"
            })

    def _get_openai_models(provided_api_key=None, api_endpoint=None):
        """Get available models from OpenAI-compatible API.

        - For api.openai.com: fall back to a static OpenAI cloud list if the live
          fetch fails (keyless/offline scenarios).
        - For any other endpoint (llama.cpp, LM Studio, vLLM, etc.): never fall
          back to the OpenAI cloud list — selecting a non-existent model name
          would cause HTTP 400 at translation time. Return an explicit error so
          the UI can surface it.
        """
        # Shared guard (src/api/services/credential_guard.py). DROP rather
        # than REJECT: listing models of a local OpenAI-compatible server
        # must keep working while a cloud key sits in .env, and this path
        # hands the key straight to requests (no provider-factory fallback),
        # so an overridden endpoint simply gets no stored key.
        api_key, rejection = guard_request_credentials(
            'openai', api_endpoint, provided_api_key, on_missing_own_key=GUARD_DROP)
        if rejection is not None:
            logger.warning("Rejected client-supplied OpenAI endpoint: %s", rejection.message)
            return jsonify({"error": rejection.message}), 400
        api_key = _first_key(api_key)

        if api_endpoint:
            base_url = _strip_query_and_fragment(api_endpoint.strip())
            base_url = base_url.replace('/chat/completions', '').rstrip('/')
        else:
            base_url = 'https://api.openai.com/v1'

        parsed_base = urlparse(base_url)
        is_official_openai = parsed_base.hostname == 'api.openai.com'

        openai_static_models = [dict(m) for m in OPENAI_STATIC_MODELS]

        fetch_error = None
        try:
            models_url = f"{base_url}/models"
            headers = {}
            if api_key:
                headers['Authorization'] = f'Bearer {api_key}'
            # Anthropic's OpenAI compatibility layer serves chat completions
            # without extra headers, but its /v1/models endpoint answers
            # HTTP 400 unless the anthropic-version header is present.
            if parsed_base.hostname == 'api.anthropic.com':
                headers['anthropic-version'] = '2023-06-01'

            response = requests.get(models_url, headers=headers, timeout=10)

            if response.status_code == 200:
                data = response.json()
                models_data = data.get('data', []) if isinstance(data, dict) else []
                if not isinstance(models_data, list):
                    models_data = []

                if models_data:
                    # A public provider is trusted for its own ids. So is any
                    # server when only this machine can ask, or when the
                    # operator chose it. Otherwise the host may be an internal
                    # service: keep strict model names only.
                    known_host = parsed_base.hostname in DEFAULT_ALLOWED_HOSTS
                    is_allowed_id = (_is_displayable_model_id if may_show_upstream_text(base_url)
                                     else _is_local_model_id)
                    hidden = 0
                    models = []
                    for m in models_data:
                        model_id = m.get('id') if isinstance(m, dict) else None
                        if not isinstance(model_id, str):
                            continue
                        if not known_host and not is_allowed_id(model_id):
                            hidden += 1
                            continue
                        owner = m.get('owned_by')
                        if 'embedding' in model_id.lower() or 'whisper' in model_id.lower():
                            continue
                        models.append({
                            'id': model_id,
                            'name': model_id,
                            'owned_by': owner if _is_model_name(owner) else 'unknown'
                        })

                    if hidden:
                        logger.warning(
                            "%d model name(s) from %s are not listed because of unusual "
                            "characters. To list them, add this server to "
                            "LLM_ENDPOINT_ALLOWLIST in .env.", hidden, base_url)

                    models.sort(key=lambda x: x['name'].lower())

                    if models:
                        model_ids = [m['id'] for m in models]
                        if _config.DEFAULT_MODEL and _config.DEFAULT_MODEL in model_ids:
                            default_model = _config.DEFAULT_MODEL
                        else:
                            default_model = model_ids[0]

                        return jsonify({
                            "models": models,
                            "model_names": model_ids,
                            "default": default_model,
                            "status": "openai_connected",
                            "count": len(models)
                        })

                fetch_error = "Endpoint returned no models (HTTP 200, no usable model name)"
            else:
                # Status only: the body of a request-chosen host is never
                # returned to the client. It goes to the server log instead.
                fetch_error = f"HTTP {response.status_code} from {models_url}"
                if response.text:
                    logger.warning("Models fetch at %s returned HTTP %s: %s",
                                   models_url, response.status_code, response.text[:200])

        except requests.exceptions.SSLError as e:
            # Exception texts can quote the peer (status line, redirect target):
            # the client gets fixed wording, the server log keeps the details.
            fetch_error = "SSL error. If this is a local server, use http:// instead of https://"
            logger.warning(f"OpenAI-compatible models fetch SSL error at {base_url}: {e}")
        except requests.exceptions.ConnectionError as e:
            fetch_error = f"Could not connect to {base_url}"
            logger.warning(f"OpenAI-compatible models fetch connection error at {base_url}: {e}")
        except Exception as e:
            fetch_error = f"Unexpected answer from {base_url} ({type(e).__name__})"
            logger.warning(f"OpenAI-compatible models fetch failed at {base_url}: {e}")

        # Custom endpoints get an error rather than the cloud list, because
        # picking an OpenAI cloud id and sending it to llama.cpp would 400 at trad time.
        if not is_official_openai:
            return jsonify({
                "models": [],
                "model_names": [],
                "default": None,
                "status": "openai_error",
                "count": 0,
                "endpoint": base_url,
                "error": fetch_error or f"Could not list models at {base_url}/models"
            })

        model_ids = [m['id'] for m in openai_static_models]
        if _config.DEFAULT_MODEL and _config.DEFAULT_MODEL in model_ids:
            fallback_default = _config.DEFAULT_MODEL
        else:
            fallback_default = OPENAI_DEFAULT_MODEL
        return jsonify({
            "models": openai_static_models,
            "model_names": model_ids,
            "default": fallback_default,
            "status": "openai_static",
            "count": len(openai_static_models),
            "error": fetch_error
        })

    def _get_gemini_models(provided_api_key=None):
        """Get available models from Gemini API"""
        from src.core.llm import GeminiProvider
        # Gemini's model dicts use 'name', not 'id'; error bodies historically
        # omit model_names (preserved for response-shape compatibility).
        return _fetch_provider_models(
            provided_api_key=provided_api_key,
            env_var='GEMINI_API_KEY',
            config_api_key=_config.GEMINI_API_KEY,
            config_default_model=_config.GEMINI_MODEL,
            provider_class=GeminiProvider,
            fallback_model="gemini-3.6-flash",
            status_prefix="gemini",
            display_name="Gemini",
            api_key_missing_message=(
                "Gemini API key is required. Set GEMINI_API_KEY "
                "environment variable or pass api_key parameter."
            ),
            model_name_field='name',
            include_model_names_on_error=False,
        )

    def _get_ollama_models():
        """Get available models from Ollama API"""
        ollama_base_from_ui = request.args.get('api_endpoint', _config.API_ENDPOINT)

        # No key is involved here, so only the allowlist applies.
        ok, err = EndpointValidator.validate(ollama_base_from_ui)
        if not ok:
            logger.warning("Rejected client-supplied Ollama endpoint: %s", err)
            return jsonify({"error": err}), 400

        try:
            parsed = urlparse(ollama_base_from_ui)
            path = parsed.path or '/'
            if '/api/' in path:
                base_path = path.split('/api/')[0]
                base_url = f"{parsed.scheme}://{parsed.netloc}{base_path}"
            else:
                base_url = f"{parsed.scheme}://{parsed.netloc}"
            tags_url = f"{base_url}/api/tags"

            response = requests.get(tags_url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                models_data = data.get('models', []) if isinstance(data, dict) else []
                if not isinstance(models_data, list):
                    models_data = []
                # Only well-formed model names: whatever answers at /api/tags
                # must not be able to echo arbitrary content to the client.
                model_names = [
                    m.get('name') for m in models_data
                    if isinstance(m, dict) and _is_model_name(m.get('name'))
                ]

                return jsonify({
                    "models": model_names,
                    "default": _config.DEFAULT_MODEL if _config.DEFAULT_MODEL in model_names else (model_names[0] if model_names else _config.DEFAULT_MODEL),
                    "status": "ollama_connected",
                    "count": len(model_names)
                })

        except requests.exceptions.ConnectionError:
            error_msg = f"Connection refused to {tags_url}. Is Ollama running?"
            print(f"❌ {error_msg}")
        except requests.exceptions.Timeout:
            error_msg = f"Timeout connecting to {tags_url} (10s)"
            print(f"❌ {error_msg}")
        except requests.exceptions.RequestException as e:
            print(f"❌ Could not connect to Ollama at {ollama_base_from_ui}: {e}")
        except Exception as e:
            print(f"❌ Error retrieving models from {ollama_base_from_ui}: {e}")

        return jsonify({
            "models": [],
            "default": _config.DEFAULT_MODEL,
            "status": "ollama_offline_or_error",
            "count": 0,
            "error": f"Ollama is not accessible at {ollama_base_from_ui} or an error occurred. Verify that Ollama is running ('ollama serve') and the endpoint is correct."
        })

    @bp.route('/api/model/warning', methods=['GET'])
    def get_model_warning():
        """
        Get thinking model warning for a specific model (instant lookup).

        This endpoint checks if a model is an uncontrollable thinking model
        and returns an appropriate warning message for the UI.

        Query params:
            model: Model name (e.g., "qwen3:30b")
            endpoint: Optional API endpoint (for cache differentiation)

        Returns:
            JSON with warning message if applicable, or null if no warning
        """
        model = request.args.get('model', '')
        endpoint = request.args.get('endpoint', '')

        if not model:
            return jsonify({"warning": None, "behavior": None})

        try:
            from src.core.llm import (
                get_model_warning_message,
                get_thinking_behavior_sync,
                ThinkingBehavior
            )

            warning = get_model_warning_message(model, endpoint)
            behavior = get_thinking_behavior_sync(model, endpoint)

            return jsonify({
                "warning": warning,
                "behavior": behavior.value if behavior else None,
                "is_uncontrollable": behavior == ThinkingBehavior.UNCONTROLLABLE if behavior else False,
                "is_thinking_model": behavior in [ThinkingBehavior.CONTROLLABLE, ThinkingBehavior.UNCONTROLLABLE] if behavior else False
            })

        except Exception as e:
            logger.warning(f"Model warning lookup failed for {model!r}: {e}")
            return jsonify({"warning": None, "behavior": None, "error": str(e)}), 500

    def _get_env_file_path():
        """Get the path to the .env file"""
        config_path = get_config_path()
        return Path(config_path) / '.env'

    # Keys whose values routinely contain spaces, '#', or JSON braces: always
    # quoted, for readability. Any other value is quoted only when it needs it.
    _QUOTED_ENV_KEYS = {
        'NOTIFY_WEBHOOK_URL',
        'NOTIFY_WEBHOOK_HEADERS',
        'NOTIFY_WEBHOOK_PAYLOAD',
        'OUTPUT_FILENAME_PATTERN',
    }

    def _format_env_value(key: str, value: str) -> str:
        return format_env_value(value, quoted=key in _QUOTED_ENV_KEYS)

    def _update_env_file(updates: dict) -> bool:
        """
        Update specific keys in the .env file.
        Creates the file if it doesn't exist.

        Args:
            updates: Dictionary of key-value pairs to update

        Returns:
            True if successful, False otherwise
        """
        env_path = _get_env_file_path()
        with _ENV_FILE_LOCK:
            new_lines = _render_env_lines(env_path, updates)
            _atomic_write_lines(env_path, new_lines)
        return True

    def _atomic_write_lines(env_path: Path, lines) -> None:
        """Replace ``env_path`` with ``lines`` atomically.

        Writes a temporary file in the same directory, then os.replace()s it
        in, so a crash or a full disk mid-write can never leave a truncated
        .env behind (it holds every API key). The original file mode is kept.
        """
        parent = env_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=parent, prefix='.env-',
                suffix='.tmp', delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.writelines(lines)
                tmp.flush()
                os.fsync(tmp.fileno())
            if env_path.exists():
                try:
                    os.chmod(tmp_path, env_path.stat().st_mode & 0o777)
                except OSError:
                    pass
            try:
                os.replace(tmp_path, env_path)
            except OSError as exc:
                # A .env bind-mounted as a single file (Docker) cannot be
                # replaced by rename. Fall back to rewriting it in place: the
                # content is complete in memory and the lock still serialises
                # writers, only the crash-atomicity is lost.
                if exc.errno not in (errno.EBUSY, errno.EXDEV):
                    raise
                with open(env_path, 'w', encoding='utf-8') as f:
                    f.writelines(lines)
            else:
                tmp_path = None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def _render_env_lines(env_path: Path, updates: dict) -> list:
        """Return the .env lines with ``updates`` applied (no I/O beyond reading)."""
        # Read existing content or start fresh
        existing_lines = []

        if env_path.exists():
            with open(env_path, 'r', encoding='utf-8') as f:
                existing_lines = f.readlines()
            # A key appended after a last line with no newline would be glued
            # to that line's value and corrupt both.
            if existing_lines and not existing_lines[-1].endswith('\n'):
                existing_lines[-1] += '\n'
        else:
            # Create file with header if it doesn't exist
            existing_lines = [
                "# Translation API Configuration\n",
                "# This file was automatically created by the web interface\n",
                "# You can edit these values manually or via the web UI\n",
                "\n"
            ]

        # Track which keys we've updated
        updated_keys = set()
        new_lines = []

        for line in existing_lines:
            stripped = line.strip()

            # Skip empty lines and comments, keep them as-is
            if not stripped or stripped.startswith('#'):
                new_lines.append(line)
                continue

            # Check if this line has a key we want to update
            match = re.match(r'^([A-Z_][A-Z0-9_]*)=', stripped)
            if match:
                key = match.group(1)
                if key in updates:
                    formatted = _format_env_value(key, updates[key])
                    new_lines.append(f"{key}={formatted}\n")
                    updated_keys.add(key)
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        # Add any keys that weren't in the file
        for key, value in updates.items():
            if key not in updated_keys:
                formatted = _format_env_value(key, value)
                new_lines.append(f"{key}={formatted}\n")

        return new_lines

    @bp.route('/api/settings', methods=['POST'])
    def save_settings():
        """
        Save user settings to .env file.

        Accepts JSON with settings to save. Only specific keys are allowed
        for security reasons.
        """
        allowed_keys = {
            *PROVIDER_KEY_SETTINGS.values(),
            'GEMINI_MODEL',
            'OPENROUTER_MODEL',
            'MISTRAL_MODEL',
            'DEEPSEEK_MODEL',
            'POE_MODEL',
            'NIM_MODEL',
            'DEFAULT_MODEL',
            'LLM_PROVIDER',
            'OLLAMA_API_ENDPOINT',
            'OPENAI_API_ENDPOINT',
            'OUTPUT_FILENAME_PATTERN',
            'MAX_TOKENS_PER_CHUNK',
            'PARALLEL_TRANSLATIONS',
            'DISABLE_AUTO_PAUSE',
            'WRITE_FAILURE_REPORT',
            'REASONING_EFFORT',
            'NOTIFY_WEBHOOK_URL',
            'NOTIFY_WEBHOOK_METHOD',
            'NOTIFY_WEBHOOK_HEADERS',
            'NOTIFY_WEBHOOK_PAYLOAD',
            'NOTIFY_ON_SUCCESS',
            'NOTIFY_ON_FAILURE',
            'NOTIFY_ON_INTERRUPTION',
            'NOTIFY_TIMEOUT_SECONDS'
        }

        try:
            data = request.get_json()
            if not data:
                return jsonify({"error": "No data provided"}), 400

            # Filter to only allowed keys
            updates = {}
            for key, value in data.items():
                if key in allowed_keys:
                    # Sanitize value - remove newlines and dangerous characters
                    safe_value = str(value).replace('\n', '').replace('\r', '')
                    # Floor MAX_TOKENS_PER_CHUNK so a hand-crafted POST can't
                    # over-fragment the chunker. No upper bound: the usable
                    # ceiling depends on the provider's context window and on
                    # how well the model holds a long passage together.
                    if key == 'MAX_TOKENS_PER_CHUNK':
                        try:
                            n = int(safe_value)
                        except (TypeError, ValueError):
                            continue
                        safe_value = str(max(_config.MIN_CHUNK_SIZE_TOKENS, n))
                    # Clamp parallel workers to [1, MAX_PARALLEL_TRANSLATIONS].
                    elif key == 'PARALLEL_TRANSLATIONS':
                        try:
                            n = int(safe_value)
                        except (TypeError, ValueError):
                            continue
                        safe_value = str(max(1, min(_config.MAX_PARALLEL_TRANSLATIONS, n)))
                    # Opt-in reasoning effort: empty (off) or a known level.
                    elif key == 'REASONING_EFFORT':
                        safe_value = safe_value.strip().lower()
                        if safe_value and safe_value not in _config.REASONING_EFFORT_CHOICES:
                            continue
                    updates[key] = safe_value

            if not updates:
                return jsonify({"error": "No valid settings to save"}), 400

            # ${NAME} in .env is replaced by another variable when the file is
            # loaded. That is for the operator editing the file, not for a
            # request: these settings are readable through the API.
            referencing = [k for k, v in updates.items() if has_env_reference(v)]
            if referencing:
                return jsonify({
                    "error": "Settings saved here cannot contain '${'. To reference an "
                             "environment variable, edit the .env file on the server.",
                    "error_code": "env_reference_rejected",
                    "fields": referencing,
                }), 400

            # A saved endpoint becomes the server default, which the stored
            # key then follows on every later request. Apply the same guard
            # as a per-request endpoint: it must be allowed, and moving the
            # default to another host needs the key for that host in the same
            # save (unless no key is stored).
            for setting, provider in (('OLLAMA_API_ENDPOINT', 'ollama'),
                                      ('OPENAI_API_ENDPOINT', 'openai')):
                new_endpoint = updates.get(setting)
                if not new_endpoint:
                    continue
                _key, rejection = guard_request_credentials(
                    provider, new_endpoint,
                    updates.get(f'{provider.upper()}_API_KEY'),
                    default_endpoint=getattr(_config, setting, '') or '',
                )
                if rejection is not None:
                    logger.warning("Rejected %s in settings: %s", setting, rejection.message)
                    return jsonify({
                        "error": rejection.message,
                        "error_code": "endpoint_rejected",
                        "fields": [setting],
                    }), 400

            # The UI shows masked webhook secrets. Restore the stored value for
            # parts left masked, but only while the destination is unchanged:
            # a new host must never receive the stored token, headers or body.
            if 'NOTIFY_WEBHOOK_URL' in updates:
                updates['NOTIFY_WEBHOOK_URL'] = unmask_webhook_url(
                    updates['NOTIFY_WEBHOOK_URL'], _config.NOTIFY_WEBHOOK_URL)
            effective_url = updates.get('NOTIFY_WEBHOOK_URL', _config.NOTIFY_WEBHOOK_URL)
            carried_over = []
            if (effective_url == _config.NOTIFY_WEBHOOK_URL
                    or same_origin(effective_url, _config.NOTIFY_WEBHOOK_URL)):
                if 'NOTIFY_WEBHOOK_HEADERS' in updates:
                    updates['NOTIFY_WEBHOOK_HEADERS'] = unmask_webhook_headers(
                        updates['NOTIFY_WEBHOOK_HEADERS'], _config.NOTIFY_WEBHOOK_HEADERS)
                if 'NOTIFY_WEBHOOK_PAYLOAD' in updates:
                    updates['NOTIFY_WEBHOOK_PAYLOAD'] = unmask_webhook_payload(
                        updates['NOTIFY_WEBHOOK_PAYLOAD'], _config.NOTIFY_WEBHOOK_PAYLOAD)
            else:
                # Fields the request leaves out keep their stored value, which
                # belongs to the previous destination.
                carried_over = [
                    key for key, mask in (('NOTIFY_WEBHOOK_HEADERS', mask_webhook_headers),
                                          ('NOTIFY_WEBHOOK_PAYLOAD', mask_webhook_payload))
                    if effective_url and key not in updates
                    and has_mask(mask(getattr(_config, key, '')))
                ]

            # Never write a mask marker to .env: reject and ask for the secret again.
            unresolved = [
                k for k in ('NOTIFY_WEBHOOK_URL', 'NOTIFY_WEBHOOK_HEADERS', 'NOTIFY_WEBHOOK_PAYLOAD')
                if has_mask(updates.get(k)) or k in carried_over
            ]
            if unresolved:
                return jsonify({
                    "error": "A masked webhook secret could not be restored. "
                             "Re-enter the secret value in full and save again.",
                    "error_code": "webhook_secret_unresolved",
                    "fields": unresolved,
                }), 400

            # Update the .env file
            _update_env_file(updates)

            # Refresh module-level config so subsequent reads see the new values
            # without requiring a server restart.
            reload_config()

            logger.info(f"Settings saved and reloaded: {list(updates.keys())}")

            return jsonify({
                "success": True,
                "message": f"Saved {len(updates)} setting(s)",
                "saved_keys": list(updates.keys())
            })

        except UnsafeEnvValueError as e:
            return jsonify({"error": f"Invalid setting value: {e}"}), 400
        except Exception as e:
            logger.error(f"Error saving settings: {e}")
            return jsonify({"error": f"Failed to save settings: {str(e)}"}), 500

    @bp.route('/api/notifications/test', methods=['POST'])
    def test_notification():
        """Send a test webhook using the current saved configuration.

        The notifier reads from src.config (post-reload), so the test always
        reflects what's actually on disk. Returns success/failure with a hint
        when the URL is empty or the event flag is off.
        """
        from src.utils import notifier

        if not _config.NOTIFY_WEBHOOK_URL:
            return jsonify({
                "success": False,
                "error": "NOTIFY_WEBHOOK_URL is empty. Set a URL and save before testing."
            }), 400

        data = request.get_json(silent=True) or {}
        event = data.get('event', notifier.EVENT_SUCCESS)
        if event not in notifier.known_events():
            return jsonify({
                "success": False,
                "error": f"Unknown event '{event}'. Use one of: {', '.join(notifier.known_events())}"
            }), 400

        flag_map = {
            notifier.EVENT_SUCCESS: 'NOTIFY_ON_SUCCESS',
            notifier.EVENT_FAILURE: 'NOTIFY_ON_FAILURE',
            notifier.EVENT_INTERRUPTION: 'NOTIFY_ON_INTERRUPTION',
        }
        if not bool(getattr(_config, flag_map[event], False)):
            return jsonify({
                "success": False,
                "error": f"Event '{event}' is disabled. Enable it and save before testing."
            }), 400

        ctx = {
            "file": "test-file.epub",
            "output": "test-file (French).epub",
            "duration_seconds": 12.3,
            "provider": _config.LLM_PROVIDER,
            "model": _config.DEFAULT_MODEL or "test-model",
            "source_lang": "English",
            "target_lang": "French",
            "error": "Sample error for failure event" if event == notifier.EVENT_FAILURE else None,
            "translation_id": "test-job-id",
        }

        try:
            sent = notifier.notify(event, ctx)
        except Exception as exc:
            logger.exception("Test webhook raised unexpectedly")
            return jsonify({
                "success": False,
                "error": f"Unexpected error: {exc}"
            }), 500

        if sent:
            return jsonify({
                "success": True,
                "message": f"Test {event} notification sent successfully."
            })
        return jsonify({
            "success": False,
            "error": "Webhook call failed. Check the server logs (enable DEBUG_MODE for details), the URL, headers and payload format."
        }), 502

    @bp.route('/api/settings', methods=['GET'])
    def get_settings():
        """
        Get current settings that can be modified via the UI.
        Returns only the keys that are user-configurable.
        API keys are masked for security - only indicates if configured.
        """
        return jsonify({
            **{
                f"{provider}_api_key_configured": bool(getattr(_config, setting, ''))
                for provider, setting in PROVIDER_KEY_SETTINGS.items()
            },
            "default_model": _config.DEFAULT_MODEL or "",
            "llm_provider": _config.LLM_PROVIDER,
            "api_endpoint": _config.API_ENDPOINT or "",
            "ollama_api_endpoint": _config.OLLAMA_API_ENDPOINT or "",
            "openai_api_endpoint": _config.OPENAI_API_ENDPOINT or ""
        })

    @bp.route('/api/preferences', methods=['GET'])
    def get_preferences():
        """Return the shared UI preferences document (empty when unset)."""
        return jsonify({"preferences": _read_preferences()})

    @bp.route('/api/preferences', methods=['PUT'])
    def put_preferences():
        """Replace the shared UI preferences document.

        The body is a full replacement, not a merge: the client owns the whole
        synced subset, so a key it drops must disappear on every other device
        too.
        """
        body = request.get_json(silent=True)
        error = _validate_preferences(body)
        if error:
            return jsonify({"error": "Invalid preferences", "message": error}), 400

        try:
            _write_preferences(body)
        except OSError as e:
            logger.error(f"Error saving preferences: {e}")
            return jsonify({"error": f"Failed to save preferences: {str(e)}"}), 500

        return jsonify({"success": True, "preferences": body})

    return bp
