"""Static guards for web UI feedback that must stay visible and localized.

These pin three browser-verified defects:

* the LLM status pill carries a static data-i18n marker, so applyToDOM resets
  the live "LLM: Ollama (N models)" text to "Checking..." on every UI language
  switch unless the status manager drops the marker and re-renders itself;
* FileActions reports open/reveal/delete results through #messages, which
  lives in the Translate tab and is hidden while the Files tab is shown, and
  the delete success message is the server's English text;
* a batch whose file failed to start ends with the green "batch completed"
  banner, which replaces the (localized) start error.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "src" / "web" / "static" / "js"


def _read(rel):
    return (JS / rel).read_text(encoding="utf-8")


def test_status_pill_is_reactive_to_locale_switch():
    src = _read("utils/status-manager.js")
    assert "localeChanged" in src, "status pill must re-render on localeChanged"
    assert "removeAttribute('data-i18n')" in src, (
        "status pill must drop the template's data-i18n marker, otherwise "
        "applyToDOM overwrites the live status with 'Checking...'"
    )


def test_file_actions_do_not_report_through_hidden_message_area():
    src = _read("files/file-actions.js")
    body = src.split("export const FileActions", 1)[1]
    for method in ("async open(", "async reveal(", "async delete("):
        start = body.index(method)
        end = body.find("\n    },", start)
        assert "MessageLogger.showMessage" not in body[start:end], (
            f"FileActions.{method.split('(')[0].split()[-1]} reports through "
            "#messages, which is invisible from the Files tab"
        )
    assert "data.message ||" not in body, "delete must not show the server's English message"


def test_batch_end_does_not_hide_start_errors():
    src = _read("translation/batch-controller.js")
    match = re.search(
        r"(.{0,200})MessageLogger\.showMessage\(t\('translation:batch_completed'\), 'success'\)",
        src,
        re.S,
    )
    assert match, "batch_completed banner not found"
    assert "if (" in match.group(1), (
        "the success banner is shown unconditionally and replaces the error "
        "of a file that failed"
    )


def test_a_long_file_name_cannot_widen_the_page():
    """Without a space to break at, it pushed a 390 px page to 496 px."""
    css = (JS.parent / "style.css").read_text(encoding="utf-8")
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.S))
    for selector in ("#currentFileProgressTitle", ".active-translation-warning", ".message"):
        assert any(
            selector in [part.strip() for part in selectors.split(",")]
            and "overflow-wrap: anywhere" in body
            for selectors, body in rules
        ), f"{selector} does not break a long word"


def test_paused_card_shows_the_file_name_on_a_phone():
    """The buttons shared its row and left the name one letter wide at 390 px."""
    css = re.sub(r"/\*.*?\*/", "", (JS.parent / "style.css").read_text(encoding="utf-8"), flags=re.S)
    phone = css.split("@media (max-width: 768px) {", 1)[1].split("\n}", 1)[0]
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", phone)
    card = (JS / "translation" / "resume-manager.js").read_text(encoding="utf-8")
    for name, declaration in (
        ("resumable-job-head", "flex-wrap: wrap"),
        ("resumable-job-info", "flex: 1 0 100% !important"),
        ("resumable-job-actions", "flex: 1 0 100% !important"),
        ("resumable-job-name", "white-space: normal !important"),
        ("resumable-job-name", "overflow-wrap: anywhere"),
    ):
        assert f'class="{name}"' in card, f"{name} is not on the card"
        assert any(
            f".{name}" in [part.strip() for part in selectors.split(",")]
            and declaration in body
            for selectors, body in rules
        ), f".{name} misses '{declaration}' on a narrow screen"


def test_change_model_panel_fits_a_phone():
    """Its two columns grew with the model name and left the card at 390 px."""
    css = re.sub(r"/\*.*?\*/", "", (JS.parent / "style.css").read_text(encoding="utf-8"), flags=re.S)
    phone = css.split("@media (max-width: 768px) {", 1)[1].split("\n}", 1)[0]
    rules = {
        selectors.strip(): body
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", phone)
    }
    picker = (JS / "providers" / "provider-model-picker.js").read_text(encoding="utf-8")
    panel = (JS / "translation" / "model-override-panel.js").read_text(encoding="utf-8")
    assert 'class="provider-model-picker"' in picker
    assert 'class="model-override-panel__original"' in panel
    assert (
        "grid-template-columns: minmax(0, 1fr) !important"
        in rules[".model-override-panel .provider-model-picker"]
    )
    assert "overflow-wrap: anywhere" in rules[".model-override-panel__original"]
