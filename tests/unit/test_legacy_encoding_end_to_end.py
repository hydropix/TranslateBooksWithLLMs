"""A TXT, Markdown or SRT file in an old encoding, from the upload to the output."""

import asyncio
import io
import json

import pytest
from flask import Flask

import translate
from src.api.blueprints.security_routes import create_security_blueprint
from src.api.handlers import WebJobSinks
from src.core import adapters
from src.core.job import JobConfig, JobResult
from src.core.job.runner import JobRunner
from src.core.llm.exceptions import RateLimitError
from src.core.refine import txt_refiner
from src.persistence.checkpoint_manager import CheckpointManager
from src.utils import text_decoding
from src.utils.encoding_guess import Guess
from src.utils.security import rate_limiter
from tests.job_helpers import make_ctx, make_job

RUSSIAN = "Где ты был вчера вечером?\nЯ не знаю, что делать.\n"
SRT = "".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i},900\n{line}\n\n"
              for i, line in enumerate(RUSSIAN.splitlines(), 1))
COMPLETE = {'total_chunks': 1, 'completed_chunks': 1, 'failed_chunks': 0, 'unfinished_chunks': 0}


# --- upload ------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(rate_limiter, '_requests', {})
    app = Flask(__name__)
    app.register_blueprint(create_security_blueprint(str(tmp_path)))
    return app.test_client()


def _upload(client, name, data):
    return client.post('/api/upload', data={'file': (io.BytesIO(data), name)},
                       content_type='multipart/form-data')


@pytest.mark.parametrize("name,text", [("a.txt", RUSSIAN), ("a.md", RUSSIAN), ("a.srt", SRT)])
def test_upload_tells_the_assumed_encoding_and_the_right_language(client, name, text):
    response = _upload(client, name, (text * 3).encode("cp1251"))
    assert response.status_code == 200, response.json
    assert response.json["source_encoding"] == {
        "codec": "cp1251", "name": "Windows-1251", "unreadable": 0}
    assert response.json["detected_language"] == "Russian"
    assert "source_encoding" not in _upload(client, name, text.encode("utf-8")).json


def test_upload_accepts_a_text_made_only_of_non_ascii_bytes(client):
    assert _upload(client, "a.txt", "我不知道该怎么办你昨天晚上在哪里".encode("gb18030")).status_code == 200


def test_upload_refuses_binary_data_with_a_clear_message(client):
    response = _upload(client, "a.txt", bytes(range(256)) * 8)
    assert response.status_code == 400
    assert "not readable text" in response.json["error"]


# --- the job keeps the encoding of its first run -------------------------------

class _State:
    def __init__(self):
        self.fields = {'stats': {}}

    def exists(self, tid):
        return True

    def set_translation_field(self, tid, key, value):
        self.fields[key] = value

    def get_translation_field(self, tid, key):
        return self.fields.get(key)


def test_a_resume_keeps_the_encoding_of_the_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "book.txt"
    source.write_bytes(RUSSIAN.encode("cp1251"))
    manager = CheckpointManager(db_path=str(tmp_path / "data" / "jobs.db"))
    seen = []

    async def translate_file(job, ctx):
        seen.append(job.source_codec)
        if len(seen) == 1:
            raise RateLimitError("429", provider="ollama")
        with open(job.output_path, "w", encoding="utf-8") as f:
            f.write("ok")
        return JobResult.from_run(COMPLETE, job.output_path, engine_ok=True)

    def run(job, is_resume):
        return asyncio.run(JobRunner(
            job, translation_id="job1", checkpoint_manager=manager, sinks=translate.JobSinks(),
            is_resume=is_resume, engines={"translate_file": translate_file}).run())

    run(make_job(source, tmp_path / "out.txt"), False)
    # A later version could guess otherwise: the stored encoding wins.
    monkeypatch.setattr(text_decoding, "guess_encoding", lambda data: Guess("koi8_u", 0))
    stored = json.loads(json.dumps(manager.get_job("job1")["config"]))
    resumed = JobConfig.from_persisted(stored, output_dir=str(tmp_path))
    run(resumed, True)

    assert seen == ["cp1251", "cp1251"]
    assert text_decoding.read_text_file(source, encoding=resumed.source_codec) == RUSSIAN


def test_the_web_page_receives_the_encoding_with_the_result(tmp_path):
    sent = []
    sinks = WebJobSinks.__new__(WebJobSinks)
    sinks.translation_id, sinks.state = "job1", _State()
    sinks._exists = lambda: True
    sinks._emit = sent.append
    sinks._socket_event = lambda *a: None
    encoding = {"codec": "cp1251", "name": "Windows-1251", "unreadable": 0}
    out = tmp_path / "out.txt"
    out.write_text("ok", encoding="utf-8")
    result = JobResult.from_run(COMPLETE, str(out), engine_ok=True)
    sinks.job_finished(make_job("a.txt", out, extras={"source_encoding": encoding}), result, 1)
    sinks.job_finished(make_job("a.txt", out), result, 1)
    assert sent[0]["source_encoding"] == encoding
    assert "source_encoding" not in sent[1]


# --- command line --------------------------------------------------------------

def test_cli_warns_at_the_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.utils.notifier.notify", lambda *a, **k: None)

    async def translate_file(job, ctx):
        with open(job.output_path, "w", encoding="utf-8") as f:
            f.write("ok")
        return JobResult.from_run(COMPLETE, job.output_path, engine_ok=True)

    monkeypatch.setattr(adapters, "translate_file", translate_file)
    (tmp_path / "book.txt").write_bytes(RUSSIAN.encode("cp1251"))
    assert translate.main(["-i", "book.txt", "-sl", "Russian", "-tl", "French", "-m", "fake",
                           "--provider", "ollama", "--no-color"]) == 0
    out = capsys.readouterr().out
    assert "Windows-1251 (Cyrillic)" in out and "save the file again as UTF-8" in out


# --- the other passes read the source too ----------------------------------------

def test_term_fix_reads_an_old_file(tmp_path):
    from src.core.adapters.term_fix_file import term_fix_file
    from src.core.term_fix import parse_rules_text

    source = tmp_path / "a.txt"
    source.write_bytes("Le café était fermé. Déjà vu.\n".encode("cp1252"))
    logs = []
    job = make_job(source, tmp_path / "out.txt", term_fix={"mode": "literal"})
    asyncio.run(term_fix_file(job, make_ctx(log_callback=lambda k, m="", d=None: logs.append((k, m))),
                              parse_rules_text("café -> bistrot")))
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "Le bistrot était fermé. Déjà vu.\n"
    assert any(k == "input_warning" and "Windows-1252" in m for k, m in logs)


def test_refine_reads_an_old_file(tmp_path, monkeypatch):
    source = tmp_path / "a.txt"
    source.write_bytes(RUSSIAN.encode("cp1251"))
    logs, seen = [], []

    def stop(text, *args, **kwargs):
        seen.append(kwargs.get("text", text))
        raise RuntimeError("enough")

    monkeypatch.setattr(txt_refiner, "split_text_into_chunks", stop, raising=False)
    monkeypatch.setattr("src.core.text_processor.split_text_into_chunks", stop)
    job = make_job(source, tmp_path / "out.txt", operation="refine")
    try:
        asyncio.run(txt_refiner.refine_txt_file(
            job, make_ctx(log_callback=lambda k, m="", d=None: logs.append((k, m)))))
    except RuntimeError:
        pass
    assert seen == [RUSSIAN]
    assert any(k == "input_warning" and "Windows-1251" in m for k, m in logs)
