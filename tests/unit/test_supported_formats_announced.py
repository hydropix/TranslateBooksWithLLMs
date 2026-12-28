"""/api/health and /api/config announce every format the engine accepts."""
import pytest
from flask import Flask

from src.api.blueprints.config_routes import create_config_blueprint
from src.core.adapters.translate_file import FILE_TYPE_BY_EXTENSION


@pytest.mark.parametrize("url", ["/api/health", "/api/config"])
def test_supported_formats_match_the_engine(url):
    app = Flask(__name__)
    app.register_blueprint(create_config_blueprint(server_session_id=1))
    formats = app.test_client().get(url).get_json()["supported_formats"]
    assert len(formats) == len(set(formats))
    assert set(formats) == set(FILE_TYPE_BY_EXTENSION.values())
