"""A prepared sample run is started by one dispatch request only."""

import threading

from flask import Flask

from src.api.blueprints import sample_routes
from src.api.sample_state import SampleStateManager


def _sample_client(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(sample_routes, "_spawn_sample_thread", started.append)
    state = SampleStateManager()
    app = Flask(__name__)
    app.register_blueprint(
        sample_routes.create_sample_blueprint(state, output_dir=str(tmp_path)))
    return app, state, started


def test_double_dispatch_starts_the_sample_once(monkeypatch, tmp_path):
    app, state, started = _sample_client(monkeypatch, tmp_path)
    state.create("s1", [], [], "translate")
    state.set_run_context("s1", {"items": [], "columns": [], "mode": "translate",
                                 "source_language": "", "target_language": "French",
                                 "prompt_options": {}})
    barrier = threading.Barrier(6)
    codes = []

    def dispatch():
        barrier.wait()
        codes.append(app.test_client().post("/api/sample/s1/dispatch", json={}).status_code)

    threads = [threading.Thread(target=dispatch) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(codes) == [200] + [409] * 5
    assert len(started) == 1
