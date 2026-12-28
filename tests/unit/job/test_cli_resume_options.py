"""`translate.py --resume`: the options typed next to it, the id, Ctrl+C."""

import asyncio
import signal
import sqlite3

import pytest

import translate
from src.core import adapters
from src.core.job import JobResult
from src.core.llm.exceptions import RateLimitError
from src.persistence.checkpoint_manager import CheckpointManager

COMPLETE = {'total_chunks': 2, 'completed_chunks': 2, 'failed_chunks': 0, 'unfinished_chunks': 0}


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.utils.notifier.notify", lambda *a, **k: None)
    monkeypatch.setattr("src.config.ENV_FILE_MISSING", False)

    async def no_tts(self, job, output_path):
        return None

    monkeypatch.setattr(translate.CliJobSinks, "run_tts", no_tts)
    (tmp_path / "book.txt").write_text("Hello.\n\nWorld.\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def ran(monkeypatch):
    """The jobs the fake engine received."""
    jobs = []

    async def translate_file(job, ctx):
        jobs.append(job)
        with open(job.output_path, "w", encoding="utf-8") as handle:
            handle.write("Bonjour.\n")
        return JobResult.from_run(COMPLETE, job.output_path, engine_ok=True)

    monkeypatch.setattr(adapters, "translate_file", translate_file)
    return jobs


def _stop(monkeypatch, *, ctrl_c=False):
    """Start a job and stop it before anything is translated."""
    async def translate_file(job, ctx):
        if ctrl_c:
            signal.raise_signal(signal.SIGINT)
            await asyncio.sleep(30)
        raise RateLimitError("429", provider="ollama")

    with monkeypatch.context() as m:
        m.setattr(adapters, "translate_file", translate_file)
        return translate.main([
            "-i", "book.txt", "-sl", "English", "-tl", "French", "-m", "llama3", "--provider", "ollama",
            "--api_endpoint", "http://localhost:11434", "--parallel", "2", "--no-color"])


def _job_id(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "data" / "jobs.db"))
    try:
        (job_id,), = conn.execute("SELECT translation_id FROM translation_jobs")
        return job_id
    finally:
        conn.close()


def test_the_resume_command_is_printed_at_the_start(cli, ran, capsys):
    assert translate.main(["-i", "book.txt", "-sl", "English", "-tl", "French", "-m", "llama3",
                           "--provider", "ollama", "--no-color"]) == 0
    assert f"translate.py --resume {_job_id(cli)}" in capsys.readouterr().out


def test_ctrl_c_prints_the_resume_command_and_exits_one(cli, monkeypatch, capsys):
    assert _stop(monkeypatch, ctrl_c=True) == 1
    job_id = _job_id(cli)
    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert last_line.endswith(f"translate.py --resume {job_id}")
    assert CheckpointManager().get_job(job_id)['status'] == 'interrupted'


def test_a_plain_resume_keeps_the_stored_settings(cli, monkeypatch, ran, capsys):
    _stop(monkeypatch)
    capsys.readouterr()
    assert translate.main(["--resume", _job_id(cli), "--no-color"]) == 0
    (job,) = ran
    assert (job.llm_provider, job.model, job.parallel_workers) == ('ollama', 'llama3', 2)
    assert job.endpoint == "http://localhost:11434"
    assert "ignored" not in capsys.readouterr().out


def test_model_and_parallel_apply_to_the_remaining_work(cli, monkeypatch, ran):
    _stop(monkeypatch)
    # 1 is also the default of --parallel: typing it still counts.
    assert translate.main(["--resume", _job_id(cli), "-m", "mistral-small", "--parallel", "1",
                           "--failure-report", "--no-color"]) == 0
    (job,) = ran
    assert (job.llm_provider, job.model, job.parallel_workers) == ('ollama', 'mistral-small', 1)
    assert job.endpoint == "http://localhost:11434"
    assert job.failure_report is True


def test_another_provider_brings_its_own_model_endpoint_and_key(cli, monkeypatch, ran):
    _stop(monkeypatch)
    monkeypatch.setattr("src.config.POE_MODEL", "poe-default")
    assert translate.main(["--resume", _job_id(cli), "--provider", "poe",
                           "--poe_api_key", "YOUR_API_KEY_HERE", "--no-color"]) == 0
    (job,) = ran
    assert (job.llm_provider, job.model) == ('poe', 'poe-default')
    assert job.provider.api_key == "YOUR_API_KEY_HERE"


def test_another_provider_without_key_is_a_usage_error(cli, monkeypatch, ran):
    _stop(monkeypatch)
    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", _job_id(cli), "--provider", "poe", "--poe_api_key", ""])
    assert info.value.code == 2
    assert ran == []


def test_an_option_that_cannot_change_is_reported(cli, monkeypatch, ran, capsys):
    _stop(monkeypatch)
    job_id = _job_id(cli)
    with pytest.raises(SystemExit) as info:
        translate.main(["--resume", job_id, "-tl", "German", "--strict", "--no-color"])
    assert info.value.code == 2
    assert ran == []

    capsys.readouterr()
    assert translate.main(["--resume", job_id, "-tl", "German", "-o", "x.txt", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "-o, -tl ignored with --resume" in out
    assert ran[0].target_language == "French"


def test_a_web_job_resumed_here_writes_where_the_web_interface_lists_it(cli, monkeypatch, ran):
    server_dir = cli / "translated_files"
    server_dir.mkdir()
    monkeypatch.setattr(translate, "OUTPUT_DIR", str(server_dir))
    CheckpointManager().start_job("trans_1", "txt", {
        'source_language': 'English', 'target_language': 'French', 'model': 'llama3',
        'llm_provider': 'ollama', 'llm_api_endpoint': 'http://localhost:11434',
        'output_filename': 'web.txt', 'file_type': 'txt', 'origin': 'web',
    }, "book.txt")
    assert translate.main(["--resume", "trans_1", "--no-color"]) == 0
    assert (server_dir / "web.txt").exists()
    assert not (cli / "web.txt").exists()
