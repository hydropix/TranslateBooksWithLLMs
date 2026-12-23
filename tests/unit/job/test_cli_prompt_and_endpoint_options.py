"""CLI parity options: provider endpoints, --glossary-id, --custom-instruction.

Goes through the real ``translate.build_parser()`` so a parser regression
(a renamed dest, a lost ``type=int``) fails here too. Fully offline.
"""
from types import SimpleNamespace

import pytest

import src.config as cfg
import translate
from src.core.job import JobConfig, JobConfigError
from src.core.job.prepare import CUSTOM_INSTRUCTIONS_SNAPSHOT_FLAG, snapshot_glossary

LOCAL = "http://localhost:1234/v1/chat/completions"
OFFICIAL = "https://api.openai.com/v1/chat/completions"
FAKE_KEY = "sk-test-not-a-real-key"


def _job(*extra, provider="ollama"):
    args = translate.build_parser().parse_args([
        "-i", "book.txt", "-sl", "English", "-tl", "French", "-m", "some-model",
        "--provider", provider, "--openai_api_key", "", "--nim_api_key", FAKE_KEY, *extra,
    ])
    return JobConfig.from_cli_args(args)


# --- endpoints -------------------------------------------------------------

def test_explicit_api_endpoint_beats_the_provider_endpoint():
    job = _job("--api_endpoint", LOCAL, "--openai_api_endpoint", OFFICIAL, provider="openai")
    assert job.endpoint == LOCAL


def test_openai_uses_its_own_endpoint_without_api_endpoint():
    job = _job("--openai_api_endpoint", LOCAL, provider="openai")
    assert job.endpoint == LOCAL


def test_openai_default_endpoint_comes_from_env_config():
    args = translate.build_parser().parse_args(["-i", "book.txt", "--provider", "openai"])
    assert args.api_endpoint is None
    assert args.openai_api_endpoint == cfg.OPENAI_API_ENDPOINT


def test_key_check_uses_the_resolved_endpoint():
    with pytest.raises(JobConfigError, match="openai_api_key"):
        _job("--openai_api_endpoint", OFFICIAL, provider="openai")
    # A local OpenAI-compatible server needs no key, even if the .env
    # endpoint points at the official API.
    _job("--api_endpoint", LOCAL, "--openai_api_endpoint", OFFICIAL, provider="openai")


def test_nim_uses_its_own_endpoint_without_api_endpoint():
    job = _job("--nim_api_endpoint", "https://nim.example.test/v1/chat/completions", provider="nim")
    assert job.endpoint == "https://nim.example.test/v1/chat/completions"


def test_ollama_falls_back_to_the_configured_endpoint():
    assert _job().endpoint == cfg.API_ENDPOINT


@pytest.mark.parametrize("flag", ["--mistral_api_endpoint", "--deepseek_api_endpoint",
                                  "--poe_api_endpoint", "--openrouter_api_endpoint"])
def test_no_endpoint_flag_for_providers_with_a_fixed_endpoint(flag):
    with pytest.raises(SystemExit):
        translate.build_parser().parse_args(["-i", "book.txt", flag, "http://x"])


# --- --glossary-id ---------------------------------------------------------

def test_glossary_id_reaches_prompt_options_as_int():
    assert _job("--glossary-id", "3").prompt_options["glossary_id"] == 3


def test_glossary_id_must_be_an_integer():
    with pytest.raises(SystemExit):
        translate.build_parser().parse_args(["-i", "book.txt", "--glossary-id", "abc"])


def test_glossary_id_and_glossary_file_are_exclusive():
    with pytest.raises(JobConfigError, match="cannot be combined"):
        _job("--glossary-id", "3", "--glossary", "g.json")


def test_glossary_id_disables_auto_glossary():
    job = _job("--glossary-id", "3", "--auto-glossary")
    assert "glossary_auto" not in job.prompt_options
    assert any("--glossary-id was provided" in n for n in job.notices)


class _Store:
    def get_glossary(self, glossary_id):
        return None


class _Glossary:
    name = "Terms"
    terms = [object()]
    terms_dict = {"hello": "bonjour"}
    terms_metadata = {}


class _EmptyGlossary:
    name = "Empty terms"
    terms = []
    terms_dict = {}
    terms_metadata = {}


class _ValidStore:
    def get_glossary(self, glossary_id):
        return _Glossary()


class _EmptyStore:
    def get_glossary(self, glossary_id):
        return _EmptyGlossary()


class _IntegerIdStore:
    def get_glossary(self, glossary_id):
        assert glossary_id == 7
        return _Glossary()


class _BrokenStore:
    def get_glossary(self, glossary_id):
        raise RuntimeError("database unavailable")


def test_unknown_glossary_id_is_reported():
    options = {"glossary_id": 42}
    snapshot_glossary(options, _Store)
    assert options["glossary_load_error"] == "glossary 42 not found"
    assert "glossary_terms" not in options


# --- --custom-instruction --------------------------------------------------

def test_custom_instruction_reaches_prompt_options():
    job = _job("--custom-instruction", "wuxia.yaml")
    assert job.prompt_options["custom_instruction_file"] == "wuxia.yaml"


def test_no_custom_instruction_by_default():
    assert "custom_instruction_file" not in _job().prompt_options


# --- --strict --------------------------------------------------------------

@pytest.fixture
def strict_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.config.ENV_FILE_MISSING", False)
    source = tmp_path / "book.txt"
    source.write_text("Hello.\n", encoding="utf-8")
    calls = []

    def run(job, logger, **kwargs):
        calls.append(job)
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(translate, "run_cli_job", run)
    argv = [
        "-i", str(source), "-sl", "English", "-tl", "French", "-m", "some-model",
        "--provider", "ollama", "--api_endpoint", LOCAL, "--no-color",
    ]
    return tmp_path, argv, calls


def _strict_error(argv, calls, *extra):
    with pytest.raises(SystemExit) as info:
        translate.main([*argv, "--strict", *extra])
    assert info.value.code == 2
    assert calls == []


def test_strict_missing_custom_instruction_stops_before_run(strict_cli, capsys):
    _tmp_path, argv, calls = strict_cli
    _strict_error(argv, calls, "--custom-instruction", "missing.txt")
    error = capsys.readouterr().err
    assert "selected but not found" in error
    assert "will proceed without it" not in error


def test_strict_invalid_custom_instruction_name_stops_before_run(strict_cli, capsys):
    _tmp_path, argv, calls = strict_cli
    _strict_error(argv, calls, "--custom-instruction", "../unsafe.txt")
    assert "file name '../unsafe.txt' is invalid" in capsys.readouterr().err


def test_strict_empty_custom_instruction_stops_before_run(strict_cli, capsys):
    tmp_path, argv, calls = strict_cli
    presets = tmp_path / "Custom_Instructions"
    presets.mkdir()
    (presets / "empty.txt").write_text("   \n", encoding="utf-8")
    _strict_error(argv, calls, "--custom-instruction", "empty.txt")
    assert "file 'empty.txt' is empty" in capsys.readouterr().err


def test_strict_custom_instruction_load_error_stops_before_run(strict_cli, capsys):
    tmp_path, argv, calls = strict_cli
    presets = tmp_path / "Custom_Instructions"
    presets.mkdir()
    (presets / "broken.txt").write_bytes(b"\xff\xfeinvalid")
    _strict_error(argv, calls, "--custom-instruction", "broken.txt")
    assert "Failed to load custom instructions 'broken.txt'" in capsys.readouterr().err


def test_strict_unknown_glossary_stops_before_run(strict_cli, monkeypatch, capsys):
    _tmp_path, argv, calls = strict_cli
    monkeypatch.setattr(translate, "_cli_glossary_store", _Store)
    _strict_error(argv, calls, "--glossary-id", "42")
    assert "glossary 42 not found" in capsys.readouterr().err


def test_strict_glossary_load_error_stops_before_run(strict_cli, monkeypatch, capsys):
    _tmp_path, argv, calls = strict_cli
    monkeypatch.setattr(translate, "_cli_glossary_store", _BrokenStore)
    _strict_error(argv, calls, "--glossary-id", "42")
    assert "database unavailable" in capsys.readouterr().err


def test_strict_empty_glossary_stops_before_run(strict_cli, monkeypatch, capsys):
    _tmp_path, argv, calls = strict_cli
    monkeypatch.setattr(translate, "_cli_glossary_store", _EmptyStore)
    _strict_error(argv, calls, "--glossary-id", "7")
    assert "glossary 7 has no terms" in capsys.readouterr().err


def test_strict_nonpositive_glossary_stops_before_run(strict_cli, capsys):
    _tmp_path, argv, calls = strict_cli
    _strict_error(argv, calls, "--glossary-id", "0")
    assert "glossary 0 not found" in capsys.readouterr().err


def test_strict_valid_selections_run_job(strict_cli, monkeypatch):
    tmp_path, argv, calls = strict_cli
    presets = tmp_path / "Custom_Instructions"
    presets.mkdir()
    (presets / "valid.txt").write_text("Keep names consistent.\n", encoding="utf-8")
    monkeypatch.setattr(translate, "_cli_glossary_store", _ValidStore)

    assert translate.main([
        *argv, "--strict", "--custom-instruction", "valid.txt", "--glossary-id", "7",
    ]) == 0
    assert len(calls) == 1
    assert "glossary_terms" not in calls[0].prompt_options
    assert "custom_instructions_snapshot" not in calls[0].prompt_options


def test_new_job_missing_custom_instruction_fails_without_strict(strict_cli, capsys):
    _tmp_path, argv, calls = strict_cli
    with pytest.raises(SystemExit) as info:
        translate.main([*argv, "--custom-instruction", "missing.txt"])
    assert info.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "selected but not found" in error
    assert "--strict" not in error.rsplit("error:", 1)[-1]


def test_new_job_unknown_glossary_fails_without_strict(
        strict_cli, monkeypatch, capsys):
    _tmp_path, argv, calls = strict_cli
    monkeypatch.setattr(translate, "_cli_glossary_store", _Store)
    with pytest.raises(SystemExit) as info:
        translate.main([*argv, "--glossary-id", "42"])
    assert info.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "glossary 42 not found" in error
    assert "--strict" not in error.rsplit("error:", 1)[-1]


def test_new_job_empty_glossary_file_fails_without_strict(strict_cli, capsys):
    tmp_path, argv, calls = strict_cli
    glossary = tmp_path / "empty.json"
    glossary.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as info:
        translate.main([*argv, "--glossary", str(glossary)])
    assert info.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "contained no usable entries" in error
    assert "--strict" not in error.rsplit("error:", 1)[-1]


def test_strict_resume_checks_unresolved_selections(strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job("--custom-instruction", "missing.txt")
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", "cli_saved", "--strict", "--no-color"])
    assert info.value.code == 2
    assert calls == []
    assert "selected but not found" in capsys.readouterr().err


def test_strict_resume_rejects_snapshot_flag_without_instructions(
        strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job("--custom-instruction", "missing.txt")
    job.prompt_options[CUSTOM_INSTRUCTIONS_SNAPSHOT_FLAG] = True
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", "cli_saved", "--strict", "--no-color"])
    assert info.value.code == 2
    assert calls == []
    assert "no instructions were stored with the job" in capsys.readouterr().err


def test_strict_resume_accepts_stored_custom_instructions(strict_cli, monkeypatch):
    _tmp_path, _argv, calls = strict_cli
    job = _job("--custom-instruction", "missing.txt")
    job.prompt_options[CUSTOM_INSTRUCTIONS_SNAPSHOT_FLAG] = True
    job.prompt_options["custom_instructions"] = "Keep names consistent."
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    assert translate.main([
        "--resume", "cli_saved", "--strict", "--no-color",
    ]) == 0
    assert len(calls) == 1


def test_strict_resume_accepts_stored_glossary_terms(strict_cli, monkeypatch):
    _tmp_path, _argv, calls = strict_cli
    job = _job()
    job.prompt_options["glossary_id"] = 7
    job.prompt_options["glossary_terms"] = {"hello": "bonjour"}
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    def fail_if_called():
        pytest.fail("glossary store getter called for stored glossary terms")

    monkeypatch.setattr(translate, "_cli_glossary_store", fail_if_called)

    assert translate.main([
        "--resume", "cli_saved", "--strict", "--no-color",
    ]) == 0
    assert len(calls) == 1


def test_strict_resume_rejects_glossary_id_without_stored_terms(
        strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job()
    job.prompt_options["glossary_id"] = "7"
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)
    def fail_if_called():
        pytest.fail("a resumed job must not reload its stored glossary")

    monkeypatch.setattr(translate, "_cli_glossary_store", fail_if_called)

    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", "cli_saved", "--strict", "--no-color"])
    assert info.value.code == 2
    assert calls == []
    assert "no terms were stored with the job" in capsys.readouterr().err


def test_non_strict_resume_warns_and_continues_without_stored_glossary_terms(
        strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job()
    job.prompt_options["glossary_id"] = 7
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    assert translate.main(["--resume", "cli_saved", "--no-color"]) == 0
    assert len(calls) == 1
    output = capsys.readouterr()
    assert "no terms were stored with the job" in output.out + output.err


def test_non_strict_resume_warns_and_continues_without_stored_custom_instructions(
        strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job("--custom-instruction", "missing.txt")
    job.prompt_options[CUSTOM_INSTRUCTIONS_SNAPSHOT_FLAG] = True
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    assert translate.main(["--resume", "cli_saved", "--no-color"]) == 0
    assert len(calls) == 1
    output = capsys.readouterr()
    assert "no instructions were stored with the job" in output.out + output.err


def test_strict_resume_rejects_noninteger_string_glossary_id(
        strict_cli, monkeypatch, capsys):
    _tmp_path, _argv, calls = strict_cli
    job = _job()
    job.prompt_options["glossary_id"] = "abc"
    monkeypatch.setattr(translate, "CheckpointManager", lambda: object())
    monkeypatch.setattr(translate, "_resume_job", lambda args, manager: job)

    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", "cli_saved", "--strict", "--no-color"])
    assert info.value.code == 2
    assert calls == []
    assert "no terms were stored with the job" in capsys.readouterr().err


@pytest.mark.parametrize(("suffix", "extra", "warning"), [
    (".pdf", ("--refine",), "--refine is ignored"),
    (".txt", ("--auto-glossary", "--glossary-id", "7"),
     "--auto-glossary ignored: --glossary-id"),
    (".txt", ("--auto-glossary", "--glossary", "glossary.json"),
     "--auto-glossary ignored: --glossary"),
    (".txt", ("--auto-glossary", "--refine-only", "-sl", "French"),
     "--auto-glossary ignored in --refine-only"),
    (".txt", ("--refine-only",), "source language (English) differs"),
    (".txt", ("--auto-style", "--custom-instruction", "valid.txt"),
     "--auto-style ignored: --custom-instruction"),
    (".txt", ("--fix-terms", "rules.txt", "--glossary-id", "7"),
     "--glossary-id ignored with --fix-terms"),
    (".txt", ("--fix-terms", "rules.txt", "--auto-style"),
     "--auto-style ignored with --fix-terms"),
    (".txt", ("--fix-terms", "rules.txt", "--tts"),
     "--tts ignored with --fix-terms"),
    (".txt", ("--fix-terms", "rules.txt", "--custom-instruction", "valid.txt"),
     "--custom-instruction ignored with --fix-terms"),
    (".txt", ("--fix-terms", "rules.txt", "--glossary", "glossary.json"),
     "--glossary ignored with --fix-terms"),
    (".txt", ("--fix-terms", "rules.txt", "--auto-glossary"),
     "--auto-glossary ignored with --fix-terms"),
])
def test_strict_rejects_ignored_or_mismatched_cli_inputs(
        strict_cli, monkeypatch, capsys, suffix, extra, warning):
    tmp_path, argv, calls = strict_cli
    source = tmp_path / f"input{suffix}"
    source.write_text("Hello.\n", encoding="utf-8")
    argv[1] = str(source)
    monkeypatch.setattr(translate, "_cli_glossary_store", _ValidStore)
    if "--glossary" in extra:
        (tmp_path / "glossary.json").write_text(
            '{"terms": [{"source": "hello", "target": "bonjour"}]}\n',
            encoding="utf-8"
        )
    if "--custom-instruction" in extra:
        presets = tmp_path / "Custom_Instructions"
        presets.mkdir(exist_ok=True)
        (presets / "valid.txt").write_text(
            "Keep names consistent.\n", encoding="utf-8"
        )
    if "--fix-terms" in extra:
        (tmp_path / "rules.txt").write_text(
            "wrong -> correct\n", encoding="utf-8"
        )

    _strict_error(argv, calls, *extra)
    assert warning in capsys.readouterr().err


@pytest.mark.parametrize(("extra", "warning"), [
    (("--auto-style", "--custom-instruction", "valid.txt"),
     "--auto-style ignored: --custom-instruction"),
    (("--fix-terms", "rules.txt", "--glossary-id", "7"),
     "--glossary-id ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--auto-style"),
     "--auto-style ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--tts"),
     "--tts ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--custom-instruction", "valid.txt"),
     "--custom-instruction ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--custom-instruction", "missing.txt"),
     "--custom-instruction ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--glossary", "missing.json"),
     "--glossary ignored with --fix-terms"),
    (("--fix-terms", "rules.txt", "--auto-glossary"),
     "--auto-glossary ignored with --fix-terms"),
])
def test_ignored_options_warn_by_default(
        strict_cli, capsys, extra, warning):
    tmp_path, argv, calls = strict_cli
    presets = tmp_path / "Custom_Instructions"
    presets.mkdir()
    (presets / "valid.txt").write_text(
        "Keep names consistent.\n", encoding="utf-8"
    )
    (tmp_path / "rules.txt").write_text(
        "wrong -> correct\n", encoding="utf-8"
    )

    assert translate.main([*argv, *extra]) == 0
    assert len(calls) == 1
    output = capsys.readouterr()
    assert warning in output.out + output.err


# --- TTS_ENABLED from .env versus a typed --tts -----------------------------

def test_tts_enabled_in_env_is_not_reported_with_fix_terms(
        strict_cli, monkeypatch, capsys):
    tmp_path, argv, calls = strict_cli
    monkeypatch.setattr("src.tts.tts_config.TTS_ENABLED", True)
    (tmp_path / "rules.txt").write_text("wrong -> correct\n", encoding="utf-8")

    assert translate.main([*argv, "--strict", "--fix-terms", "rules.txt"]) == 0
    assert len(calls) == 1
    assert calls[0].tts is None
    output = capsys.readouterr()
    assert "--tts ignored" not in output.out + output.err


def test_typed_tts_is_rejected_by_strict_even_when_enabled_in_env(
        strict_cli, monkeypatch, capsys):
    tmp_path, argv, calls = strict_cli
    monkeypatch.setattr("src.tts.tts_config.TTS_ENABLED", True)
    (tmp_path / "rules.txt").write_text("wrong -> correct\n", encoding="utf-8")
    _strict_error(argv, calls, "--fix-terms", "rules.txt", "--tts")
    assert "--tts ignored with --fix-terms" in capsys.readouterr().err


@pytest.mark.parametrize(("env_enabled", "extra", "expected"), [
    (False, (), False),
    (False, ("--tts",), True),
    (True, (), True),
    (True, ("--tts",), True),
])
def test_translation_generates_audio_from_flag_or_env(
        monkeypatch, env_enabled, extra, expected):
    monkeypatch.setattr("src.tts.tts_config.TTS_ENABLED", env_enabled)
    tts = _job(*extra).tts
    assert bool(tts) is expected
    if expected:
        assert tts["enabled"] is True
