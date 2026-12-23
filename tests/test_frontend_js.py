"""Run the frontend unit tests (tests/js) with Node's own test runner.

No browser and no npm package: the modules are imported directly over a small
DOM stub. Skipped when Node is missing or too old to load the static .js files
as ES modules.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def _node_version():
    out = subprocess.run([NODE, "--version"], capture_output=True, text=True, timeout=30).stdout
    match = re.match(r"v(\d+)\.(\d+)", out)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "tests" / "js").glob("*.test.mjs")))
def test_frontend_module(name):
    version = _node_version()
    if version < (20, 19) or version[0] == 21 or (22, 0) <= version < (22, 7):
        pytest.skip(f"Node {version} does not detect ES modules in .js files")
    result = subprocess.run([NODE, "--test", f"tests/js/{name}"], cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
