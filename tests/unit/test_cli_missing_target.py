"""translate.py refuses to translate into no language."""

import pytest

import translate
from src.core.job.config import JobConfig, JobConfigError


@pytest.mark.parametrize("extra,refused", [([], True), (["-tl", "French"], False),
                                           (["--refine-only"], False)])
def test_cli_refuses_a_translation_without_target(tmp_path, monkeypatch, extra, refused):
    monkeypatch.setattr(translate, "DEFAULT_TARGET_LANGUAGE", "")
    source = tmp_path / "a.txt"
    source.write_text("Hello", encoding="utf-8")
    args = translate.build_parser().parse_args(
        ["-i", str(source), "--provider", "ollama", "-m", "fake", *extra])
    if refused:
        with pytest.raises(JobConfigError, match="target language"):
            JobConfig.from_cli_args(args)
    else:
        JobConfig.from_cli_args(args)
