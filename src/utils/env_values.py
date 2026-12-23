"""
Serialisation of single settings into ``.env``.

The web UI writes request-supplied text into a file that python-dotenv later
parses. The helpers here keep a value a plain value on the way back:

* :func:`has_env_reference` spots ``${NAME}``, which python-dotenv replaces
  with the content of another variable when the file is loaded. An operator may
  use it in a hand-written ``.env``; a value coming from a request may not.
* :func:`format_env_value` picks a spelling that is proven, with the real
  parser, to read back as exactly the same text and to leave the following
  lines alone. An unbalanced quote would otherwise absorb them.
* :func:`names_referenced_by_settings` tells which variables a loaded ``.env``
  copies into each setting, for the values already present in the file.
"""
import io
import re
from typing import Dict, Set

from dotenv import dotenv_values
from dotenv.main import DotEnv


class UnsafeEnvValueError(ValueError):
    """The value cannot be stored in ``.env`` without changing meaning."""


def has_env_reference(value: str) -> bool:
    """True when python-dotenv could expand ``value`` from the environment."""
    return '${' in (value or '')


_REFERENCE = re.compile(r'\$\{([^}:]*)')

# Names that usually hold a credential, in any position: MY_API_KEY, authToken.
_SECRET_NAME = re.compile(
    r'KEY|TOKEN|SECRET|PASS|PWD|AUTH|CRED|COOKIE|HEADER|PAYLOAD|WEBHOOK|PRIVATE|BEARER|JWT|DSN'
    r'|SESSION|SIGNATURE|DATABASE|CONNECTION|(?:^|_)(?:PW|PAT|DB|MONGO|REDIS|POSTGRES|MYSQL)(?:_|$)',
    re.IGNORECASE)
_URL_WITH_CREDENTIALS = re.compile(r'://[^/\s]*@')


def names_referenced_by_settings(env_file) -> Dict[str, Set[str]]:
    """Map each variable of ``env_file`` to the ones it copies, directly or not."""
    direct: Dict[str, Set[str]] = {}
    # Every line counts, not only the last one of a name: a line in between
    # expands to the value the name had at that point.
    for name, value in DotEnv(env_file, interpolate=False, encoding='utf-8').parse():
        direct.setdefault(name, set()).update(_REFERENCE.findall(value or ''))
    resolved = {}
    for name in direct:
        seen: Set[str] = set()
        pending = list(direct[name])
        while pending:
            reference = pending.pop()
            if reference not in seen:
                seen.add(reference)
                pending.extend(direct.get(reference, ()))
        resolved[name] = seen
    return resolved


def is_secret_variable(name: str, value: str) -> bool:
    """True when the variable's name or content says it holds a credential."""
    return bool(_SECRET_NAME.search(name) or _URL_WITH_CREDENTIALS.search(value or ''))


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
