"""--strict and a reasoning effort the provider refuses.

Everything goes through ``translate.main``, the real runner, engines and
providers; only the far end is fake: a local HTTP server that echoes the text
to translate and refuses parameters on demand.
"""

import json
import re
import sqlite3
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import translate
from src import config
from src.core.job.runner import JobRunner
from src.core.llm.policy import strict_reasoning_effort
from src.core.llm.providers.openrouter import OpenRouterProvider
from tests.characterization import fake_llm

EPUB = Path(__file__).parents[2] / "fixtures" / "translation_sampler.epub"
PARAGRAPHS = [
    f"Paragraph {i}. The quick brown fox jumps over the lazy dog near the river bank, "
    f"and then it rests under an old oak tree for a while."
    for i in range(1, 61)
]
NOT_APPLIED = "the reasoning effort you chose ('high') is NOT applied"


class Server:
    """OpenAI-style server; ``refuse(payload, n)`` returns an error text or None."""

    def __init__(self):
        self.payloads = []
        self.refuse = lambda payload, n: None
        self.catalog = []
        outer = self
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if outer.catalog is None or not self.path.endswith("/models"):
                    return self._reply(503, {"error": "unavailable"})
                self._reply(200, {"data": outer.catalog})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "messages" not in payload:  # context-size probes
                    return self._reply(404, {"error": "not found"})
                with lock:
                    outer.payloads.append(payload)
                    n = len(outer.payloads)
                refusal = outer.refuse(payload, n)
                if refusal:
                    return self._reply(400, {"error": {"message": refusal}})
                source = fake_llm._extract_source_block(payload["messages"][-1]["content"])
                self._reply(200, {
                    "choices": [{"finish_reason": "stop", "message": {
                        "content": f"{config.TRANSLATE_TAG_IN}{source}{config.TRANSLATE_TAG_OUT}"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5}})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def refuse_level(payload, n):
    level = payload.get("reasoning_effort")
    return f"Unsupported value: 'reasoning_effort' does not support '{level}'" if level else None


def refuse_high(payload, n):
    return refuse_level(payload, n) if payload.get("reasoning_effort") == "high" else None


def refuse_high_unnamed(payload, n):
    return "Bad request" if payload.get("reasoning_effort") == "high" else None


@pytest.fixture
def server():
    instance = Server()
    yield instance
    instance.close()


@pytest.fixture
def cli(tmp_path, monkeypatch, server):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.utils.notifier.notify", lambda *a, **k: None)
    monkeypatch.setattr("src.config.ENV_FILE_MISSING", False)
    monkeypatch.setattr(config, "REASONING_EFFORT", "high")
    monkeypatch.setattr(OpenRouterProvider, "_reasoning_overrides", {})
    fake_llm.allow_echo(monkeypatch)

    async def no_tts(self, job, output_path):
        return None

    monkeypatch.setattr(translate.CliJobSinks, "run_tts", no_tts)
    (tmp_path / "book.txt").write_text("\n\n".join(PARAGRAPHS) + "\n", encoding="utf-8")

    def run(*extra, source=tmp_path / "book.txt", model="some-model"):
        return translate.main([
            "-i", str(source), "-o", str(tmp_path / f"out{Path(source).suffix}"),
            "-sl", "English", "-tl", "French", "-m", model, "--provider", "openai",
            "--api_endpoint", server.url, "--parallel", "1", "--no-color", *extra])

    run.path = tmp_path
    return run


def _jobs(path):
    db = path / "data" / "jobs.db"
    if not db.exists():
        return []
    conn = sqlite3.connect(str(db))
    try:
        return conn.execute("SELECT translation_id, status FROM translation_jobs").fetchall()
    finally:
        conn.close()


def _output(capsys):
    captured = capsys.readouterr()
    return captured.out + captured.err


# ------------------------------------------------------------ the refusal

@pytest.mark.parametrize("model", ["some-model", "gpt-5.6-sol"])
def test_strict_stops_on_the_first_refusal_and_resumes(cli, server, capsys, monkeypatch, model):
    server.refuse = refuse_high
    assert cli("--strict", model=model) == 2

    out = _output(capsys)
    assert f"reasoning effort 'high' cannot be applied to model '{model}'" in out
    assert "Rate limited" not in out
    assert len(server.payloads) == 1
    ((job_id, status),) = _jobs(cli.path)
    assert status == "interrupted"
    assert f"--resume {job_id}" in out

    # Still refused: the resumed job stops too. Once cleared, it finishes.
    assert translate.main(["--resume", job_id, "--strict", "--no-color"]) == 2
    monkeypatch.setattr(config, "REASONING_EFFORT", None)
    assert translate.main(["--resume", job_id, "--strict", "--no-color"]) == 0
    text = (cli.path / "out.txt").read_text(encoding="utf-8")
    assert [text.count(p) for p in PARAGRAPHS] == [1] * len(PARAGRAPHS)


@pytest.mark.parametrize("model", ["some-model", "gpt-5.6-sol"])
def test_without_strict_the_job_continues_and_says_so(cli, server, capsys, model):
    server.refuse = refuse_high
    assert cli(model=model) == 0
    assert NOT_APPLIED in _output(capsys)


def test_strict_stops_in_a_parallel_run(cli, server):
    server.refuse = refuse_high
    assert cli("--strict", "--parallel", "4") == 2


def test_strict_stops_when_the_server_does_not_name_the_parameter(cli, server, capsys):
    server.refuse = refuse_high_unnamed
    assert cli("--strict") == 2
    assert "accepted it without" in _output(capsys)
    assert len(server.payloads) == 2


def test_an_unrelated_bad_request_is_not_reported_as_a_refused_level(cli, server, capsys):
    server.refuse = lambda payload, n: "Bad request"
    assert cli("--strict") == 1
    assert "cannot be applied" not in _output(capsys)


def test_strict_with_an_accepted_level_completes(cli, server):
    assert cli("--strict") == 0
    assert {p["reasoning_effort"] for p in server.payloads} == {"high"}


@pytest.mark.parametrize("configured", [None, "none"])
@pytest.mark.parametrize("model", ["some-model", "gpt-5.6-sol"])
def test_strict_ignores_the_off_level_tbl_sends(cli, server, capsys, monkeypatch, configured, model):
    monkeypatch.setattr(config, "REASONING_EFFORT", configured)
    server.refuse = refuse_level
    assert cli("--strict", model=model) == 0
    assert "you chose" not in _output(capsys)


def test_strict_ignores_a_refused_temperature(cli, server):
    server.refuse = lambda payload, n: (
        "'temperature' is not supported" if "temperature" in payload else None)
    assert cli("--strict") == 0


def test_a_runner_is_not_strict_unless_asked(cli, server):
    """The web server builds its runners without ``strict``."""
    assert JobRunner(None, translation_id="x", checkpoint_manager=None).strict is False
    server.refuse = refuse_high
    assert cli("--strict") == 2
    assert strict_reasoning_effort.get() is False


# --------------------------------------------------- auto glossary / style

@pytest.mark.parametrize("flags", [
    ("--auto-glossary",), ("--auto-style",), ("--auto-glossary", "--auto-style")])
def test_strict_stops_during_the_auto_passes(cli, server, capsys, flags):
    server.refuse = refuse_high
    assert cli("--strict", *flags) == 2
    out = _output(capsys)
    assert "cannot be applied to model 'some-model'" in out
    assert "--resume" not in out  # nothing to resume: no checkpoint yet
    assert _jobs(cli.path) == []
    assert len(server.payloads) == len(flags)


def test_auto_passes_still_absorb_the_refusal_without_strict(cli, server):
    server.refuse = refuse_high
    assert cli("--auto-glossary", "--auto-style") == 0


# ------------------------------------- stopped midway, then resumed intact

def _content(path):
    if path.suffix != ".epub":
        return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(path) as book:
        return {name: book.read(name) for name in book.namelist()
                if name.endswith((".xhtml", ".html"))}


@pytest.mark.parametrize("source,extra,stop_at", [
    ("book.txt", (), 0.5),
    ("book.txt", ("--refine",), 0.75),
    (EPUB, (), 0.5),
    (EPUB, ("--refine",), 0.75),
    # The very last request of an EPUB is its packaging metadata.
    (EPUB, (), 1.0),
])
def test_a_stopped_job_resumes_to_the_same_book(cli, server, capsys, source, extra, stop_at):
    source = cli.path / source
    output = cli.path / f"out{source.suffix}"
    assert cli("--strict", *extra, source=source) == 0
    expected, total = _content(output), len(server.payloads)
    output.unlink()

    server.payloads.clear()
    limit = max(2, int(total * stop_at))
    server.refuse = lambda payload, n: refuse_high(payload, n) if n >= limit else None
    capsys.readouterr()
    assert cli("--strict", *extra, source=source) == 2
    job_id = re.search(r"--resume (\S+)", _output(capsys)).group(1)

    server.refuse = lambda payload, n: None
    assert translate.main(["--resume", job_id, "--strict", "--no-color"]) == 0
    assert _content(output) == expected


# -------------------------------------------------------------- OpenRouter

def _model(efforts=None):
    if efforts is None:
        return {"id": "vendor/model", "supported_parameters": ["temperature"]}
    return {"id": "vendor/model", "supported_parameters": ["reasoning"],
            "reasoning": {"mandatory": False, "supported_efforts": efforts}}


@pytest.fixture
def openrouter(cli, server, monkeypatch):
    from src.core.llm.catalog import CatalogCache
    monkeypatch.setattr(OpenRouterProvider, "API_URL", server.url + "/chat/completions")
    monkeypatch.setattr(OpenRouterProvider, "MODELS_URL", server.url + "/models")
    monkeypatch.setattr(OpenRouterProvider, "_catalog", CatalogCache("OpenRouter", retry_seconds=300))

    def run(*extra):
        return cli("--provider", "openrouter", "--openrouter_api_key", "sk-or-xxxxxxxx",
                   *extra, model="vendor/model")
    return run


@pytest.mark.parametrize("catalog,reason", [
    ([_model(["low", "medium"])], "listed levels: low, medium"),
    ([_model()], "listed levels: none"),
    ([], "not in the OpenRouter catalog"),
    (None, "could not be read"),
])
def test_openrouter_unlisted_level(openrouter, server, capsys, caplog, catalog, reason):
    server.catalog = catalog
    assert openrouter("--strict") == 2
    out = _output(capsys)
    assert "reasoning effort 'high' cannot be applied to model 'vendor/model'" in out
    assert reason in out
    assert server.payloads == []

    caplog.clear()
    assert openrouter() == 0
    assert NOT_APPLIED in caplog.text
    # Same once the resolved override is cached for the process.
    assert openrouter("--strict") == 2


def test_openrouter_listed_level_refused_upstream(openrouter, server, capsys):
    server.catalog = [_model(["high"])]
    server.refuse = lambda payload, n: (
        "reasoning is not supported" if payload.get("reasoning", {}).get("effort") else None)
    assert openrouter("--strict") == 2
    assert "the provider rejected it" in _output(capsys)
    assert openrouter() == 0
    assert NOT_APPLIED in _output(capsys)


def test_openrouter_off_is_never_a_refusal(openrouter, server, monkeypatch):
    monkeypatch.setattr(config, "REASONING_EFFORT", None)
    server.catalog = [_model(["high"])]
    server.refuse = lambda payload, n: "reasoning is not supported" if "reasoning" in payload else None
    assert openrouter("--strict") == 0
