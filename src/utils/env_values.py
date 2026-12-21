"""
Serialisation of single settings into ``.env``.

The web UI writes request-supplied text into a file that python-dotenv later
parses. The two helpers here keep a value a plain value on the way back:

* :func:`has_env_reference` spots ``${NAME}``, which python-dotenv replaces
  with the content of another variable when the file is loaded. An operator may
  use it in a hand-written ``.env``; a value coming from a request may not.
* :func:`format_env_value` picks a spelling that is proven, with the real
  parser, to read back as exactly the same text and to leave the following
  lines alone. An unbalanced quote would otherwise absorb them.
"""
import io

from dotenv import dotenv_values


class UnsafeEnvValueError(ValueError):
    """The value cannot be stored in ``.env`` without changing meaning."""


def has_env_reference(value: str) -> bool:
    """True when python-dotenv could expand ``value`` from the environment."""
    return '${' in (value or '')


# Lines written after the candidate. They hold both quote characters, so a
# candidate that leaves a quote open swallows them and fails the comparison.
_FOLLOWING = {'NEXT_A': 'a', 'NEXT_B': 'b', 'NEXT_C': 'c'}
_FOLLOWING_TEXT = "NEXT_A='a'\nNEXT_B=\"b\"\nNEXT_C=c\n"


def _reads_back(spelling: str, value: str) -> bool:
    text = f"VALUE={spelling}\n{_FOLLOWING_TEXT}"
    parsed = dotenv_values(stream=io.StringIO(text), interpolate=False)
    return dict(parsed) == {'VALUE': value, **_FOLLOWING}


def format_env_value(value: str, quoted: bool = False) -> str:
    """Return the text to write after ``KEY=`` so that it reads back as ``value``.

    Args:
        value: The setting, on a single line.
        quoted: Prefer quotes even when the bare text would do.

    Raises:
        UnsafeEnvValueError: No spelling preserves the value.
    """
    if not value:
        return ''
    if any(ord(c) < 32 and c != '\t' for c in value):
        raise UnsafeEnvValueError("control characters are not allowed")

    escaped = value.replace('\\', '\\\\')
    spellings = [f"'{value}'", f"'{escaped}'", '"' + escaped.replace('"', '\\"') + '"']
    if not quoted:
        spellings.insert(0, value)
    for spelling in spellings:
        if _reads_back(spelling, value):
            return spelling
    raise UnsafeEnvValueError("the value cannot be represented in .env")
