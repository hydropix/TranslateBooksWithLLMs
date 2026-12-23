"""The web page must load without Internet access (no CDN, no web fonts)."""

import re
from pathlib import Path

import pytest
from flask import Flask

WEB = Path(__file__).resolve().parents[2] / "src" / "web"
STATIC = WEB / "static"
TEMPLATES = sorted((WEB / "templates").rglob("*.html"))
STYLESHEETS = sorted(STATIC.rglob("*.css"))

# What the browser fetches by itself; <a href> links are not loads.
LOADING_ATTRIBUTE = re.compile(
    r"""<(?:script|link|img|iframe|source|audio|video)\b[^>]*?\s(?:src|href)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
CSS_REFERENCE = re.compile(r"""(?:url\(\s*|@import\s+)["']?(?!url\()([^"')\s;]+)""")
EXTERNAL = re.compile(r"^\s*(?:https?:)?//", re.IGNORECASE)


def references(path):
    text = path.read_text(encoding="utf-8")
    found = CSS_REFERENCE.findall(text) if path.suffix == ".css" else (
        LOADING_ATTRIBUTE.findall(text)
        + [ref for block in re.findall(r"<style\b.*?</style>", text, re.DOTALL)
           for ref in CSS_REFERENCE.findall(block)]
    )
    return [ref for ref in found if not ref.startswith(("data:", "#"))]


def local_assets():
    """Every file under static/ that the templates and stylesheets load."""
    assets = set()
    for source in TEMPLATES + STYLESHEETS:
        for ref in references(source):
            if EXTERNAL.match(ref) or "{{" in ref:
                continue
            ref = ref.split("?")[0].split("#")[0]
            path = STATIC / ref[len("/static/"):] if ref.startswith("/static/") else source.parent / ref
            assets.add(path.resolve())
    return sorted(assets)


@pytest.mark.parametrize("source", TEMPLATES + STYLESHEETS, ids=lambda p: p.name)
def test_no_external_resource(source):
    assert [ref for ref in references(source) if EXTERNAL.match(ref)] == []


def test_referenced_static_files_exist():
    assert [str(path) for path in local_assets() if not path.is_file()] == []


def test_runtime_libraries_and_fonts_are_loaded_locally():
    names = {path.name for path in local_assets()}
    assert {
        "i18next.min.js",
        "i18nextHttpBackend.min.js",
        "fonts.css",
        "material-symbols-outlined.woff2",
    } <= names


def test_referenced_static_files_are_served():
    client = Flask(__name__, static_folder=str(STATIC), static_url_path="/static").test_client()
    expected = {
        ".js": ("text/javascript", "application/javascript"),
        ".css": ("text/css",),
        # Python < 3.13 may not know the woff2 type; browsers accept either.
        ".woff2": ("font/woff2", "application/font-woff2", "application/octet-stream"),
    }
    for path in local_assets():
        response = client.get("/static/" + path.relative_to(STATIC.resolve()).as_posix())
        assert response.status_code == 200, path.name
        if path.suffix in expected:
            assert response.mimetype in expected[path.suffix], path.name
        response.close()
