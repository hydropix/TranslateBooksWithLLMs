"""Built-in catalog of official OpenAI models.

Single source of truth for the model ids offered when the live
``/v1/models`` list of api.openai.com cannot be loaded (no key, bad key,
offline), and for the OpenAI default model used by the setup prompt and the
benchmark. When OpenAI retires a model, edit this list only: the first entry
is the default everywhere.

Kept dependency-free so lightweight entry points can import it.
"""

OPENAI_STATIC_MODELS: tuple[dict[str, str], ...] = (
    {'id': 'gpt-6-luna', 'name': 'GPT-6 Luna'},
    {'id': 'gpt-6.1-terra', 'name': 'GPT-6.1 Terra'},
)

OPENAI_DEFAULT_MODEL: str = OPENAI_STATIC_MODELS[0]['id']
