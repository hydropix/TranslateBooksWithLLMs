"""The Docker image must be reachable with the documented commands.

The app binds to 127.0.0.1 by default. Inside a container that hides it from
`docker run -p`, while the health check, run inside, still passes. The image
sets HOST; outside a container the default must stay the loopback address.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ('README.md', 'docs/DOCKER.md', 'docs/DOCKER_DEPLOYMENT.md')


def _read(name):
    return (ROOT / name).read_text(encoding='utf-8')


def _image_env():
    return dict(re.findall(r'^ENV (\w+)=(\S+)', _read('deployment/Dockerfile'), re.M))


def _bind_address(tmp_path, extra_env):
    """HOST as the app reads it from an empty folder (no .env)."""
    env = {k: v for k, v in os.environ.items() if k != 'HOST'}
    env.update(extra_env, PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf-8')
    result = subprocess.run(
        [sys.executable, '-c', 'import src.config as c; print("HOST=" + c.HOST)'],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding='utf-8', timeout=60)
    return re.search(r'^HOST=(.*)$', result.stdout, re.M).group(1).strip()


def test_the_image_listens_outside_the_container(tmp_path):
    assert _bind_address(tmp_path, {'HOST': _image_env()['HOST']}) == '0.0.0.0'


def test_outside_docker_the_app_stays_on_the_loopback_address(tmp_path):
    assert _bind_address(tmp_path, {}) == '127.0.0.1'


@pytest.mark.parametrize('doc', DOCS)
def test_documented_docker_run_is_private_and_keeps_the_checkpoints(doc):
    commands = re.findall(r'^docker run (?:.*\\\n)*.*$', _read(doc), re.M)
    assert commands or doc == 'docs/DOCKER_DEPLOYMENT.md'
    for command in commands:
        assert '-p 127.0.0.1:5000:5000' in command, command
        assert ':/app/data' in command, command


@pytest.mark.parametrize('doc', DOCS)
def test_documented_dockerfile_exists(doc):
    for command in re.findall(r'^docker build .*$', _read(doc), re.M):
        assert (ROOT / re.search(r'-f (\S+)', command).group(1)).is_file(), command
