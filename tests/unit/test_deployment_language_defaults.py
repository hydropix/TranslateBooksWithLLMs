"""The deployment/ Docker files must not force a language pair."""
import re
from pathlib import Path

import pytest

DEPLOYMENT = Path(__file__).resolve().parents[2] / "deployment"


@pytest.mark.parametrize("name", ["DEFAULT_SOURCE_LANGUAGE", "DEFAULT_TARGET_LANGUAGE"])
def test_compose_and_env_example_default_to_empty(name):
    compose = (DEPLOYMENT / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"- {name}=${{{name}:-}}" in compose
    example = (DEPLOYMENT / ".env.docker.example").read_text(encoding="utf-8")
    assert re.search(rf"^{name}=[ \t]*$", example, re.MULTILINE)
