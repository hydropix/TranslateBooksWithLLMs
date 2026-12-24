"""Unit tests for the format check run on benchmark submissions."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmark" / "data"

_spec = importlib.util.spec_from_file_location(
    "validate_submission", ROOT / "scripts" / "validate_submission.py"
)
validate_submission = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_submission)

COMMITTED = sorted(
    path for folder in validate_submission.SCHEMA_BY_FOLDER for path in (DATA / folder).glob("*.json")
)
HASH = "sha256:" + "0" * 64
TRANSLATIONS = {
    "schema_version": "2.0",
    "model": {"provider": "openrouter", "id": "vendor/model"},
    "environment": {"tbl_version": "v1.2.4", "prompt_version": "v1"},
    "contributors": [{"by": "github:someone", "at": "2026-05-10T16:01:28Z"}],
    "translations": [
        {
            "text_id": "pride_prejudice",
            "source_lang": "en",
            "target_lang": "fr",
            "output": "Bonjour",
            "output_hash": HASH,
            "translation_latency_ms": 832,
            "produced_at": "2026-05-10T16:01:28Z",
        }
    ],
}
JUDGMENTS = {
    "schema_version": "2.0",
    "judge": {"id": "judge", "model": "Judge", "rubric_version": "v2", "provider": "poe"},
    "run": {"id": "run", "started_at": "2026-05-11T22:00:00Z", "completed_at": "2026-05-11T22:15:00Z"},
    "scores": [
        {
            "model_id": "vendor/model",
            "text_id": "pride_prejudice",
            "target_lang": "fr",
            "output_hash": HASH,
            "accuracy": 9.0,
            "fluency": 8.5,
            "style": 8.0,
            "overall": 8.3,
            "feedback": "Faithful.",
        }
    ],
}


def _write(tmp_path, folder, content, name="model.json"):
    path = tmp_path / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_committed_data_is_valid(path):
    assert validate_submission.validate(path) == []


@pytest.mark.parametrize("folder, doc", [("translations", TRANSLATIONS), ("judgments", JUDGMENTS)])
def test_valid_file_passes(tmp_path, folder, doc):
    assert validate_submission.run([_write(tmp_path, folder, doc)]) == 0


def _broken(doc, change):
    doc = copy.deepcopy(doc)
    change(doc)
    return doc


@pytest.mark.parametrize(
    "folder, content",
    [
        ("translations", _broken(TRANSLATIONS, lambda d: d.pop("model"))),
        ("translations", _broken(TRANSLATIONS, lambda d: d["translations"][0].update(output_hash="abc"))),
        ("translations", _broken(TRANSLATIONS, lambda d: d.update(schema_version="1.0"))),
        ("translations", JUDGMENTS),
        ("translations", "{not json"),
        ("judgments", _broken(JUDGMENTS, lambda d: d["scores"][0].update(overall=42))),
        ("judgments", _broken(JUDGMENTS, lambda d: d["scores"][0].pop("output_hash"))),
        ("judgments", TRANSLATIONS),
        ("translations/nested", TRANSLATIONS),
        ("submissions", TRANSLATIONS),
    ],
)
def test_invalid_file_is_refused(tmp_path, folder, content):
    assert validate_submission.run([_write(tmp_path, folder, content)]) == 1


def test_one_bad_file_fails_the_whole_check(tmp_path):
    good = _write(tmp_path, "translations", TRANSLATIONS, "good.json")
    bad = _write(tmp_path, "translations", {}, "bad.json")
    assert validate_submission.run([good, bad]) == 1


def test_wrong_extension_is_refused(tmp_path):
    assert validate_submission.run([_write(tmp_path, "translations", TRANSLATIONS, "model.txt")]) == 1
