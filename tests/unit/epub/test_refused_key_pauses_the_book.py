"""A key refused in the middle of a book costs one request, then pauses the job.

A whole EPUB job through JobRunner; only the HTTP answers are faked.
"""

import asyncio
import json
import re

import httpx
import pytest

import src.core.epub.translator as translator_module
from src.config import INPUT_TAG_IN, INPUT_TAG_OUT, TRANSLATE_TAG_IN, TRANSLATE_TAG_OUT
from src.core.job import JobStatus
from src.core.job.runner import JobRunner
from src.core.llm.providers.mistral import MistralProvider
from src.persistence.checkpoint_manager import CheckpointManager
from tests.job_helpers import make_job
from tests.unit.epub.test_failed_chapter_is_resumed import Sinks, write_epub


def _chapter(name):
    paragraphs = ''.join(f'<p>Paragraph {i} of {name} follows the old river bank.</p>'
                         for i in range(10))
    return (f'<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml">'
            f'<head><title>T</title></head><body>{paragraphs}</body></html>').encode()


@pytest.mark.parametrize('status', [401, 402])
def test_book_pauses_after_one_refused_request_and_resumes(tmp_path, monkeypatch, status):
    write_epub(tmp_path / 'in.epub', {f'c{i}.xhtml': _chapter(f'c{i}') for i in range(3)})
    manager = CheckpointManager(str(tmp_path / 'jobs.db'))
    manager.uploads_dir = tmp_path / 'uploads'
    seen = {'refused': 0, 'sources': []}

    def handler(request):
        body = request.read().decode('utf-8')
        prompt = json.loads(body)['messages'][-1]['content']
        source = prompt.split(INPUT_TAG_IN)[-1].split(INPUT_TAG_OUT)[0].strip()
        if seen['dead'] and 'of c1' in source:
            seen['refused'] += 1
            return httpx.Response(status, json={'message': 'refused'})
        seen['sources'].append(source)
        text = re.sub(r'Paragraph (\d+) of (\w+) follows the old river bank',
                      r'Le paragraphe \1 de \2 suit la vieille rive du fleuve', source)
        return httpx.Response(200, json={
            'choices': [{'message': {'content': TRANSLATE_TAG_IN + text + TRANSLATE_TAG_OUT}}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1}})

    def client(*args, **kwargs):
        provider = MistralProvider(api_key='YOUR_API_KEY_HERE', model='m')
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return provider

    monkeypatch.setattr(translator_module, 'create_llm_client', client)

    def run(resume):
        job = make_job(tmp_path / 'in.epub', tmp_path / 'out.epub', origin='cli')
        return asyncio.run(JobRunner(job, translation_id='cli_key', checkpoint_manager=manager,
                                     sinks=Sinks(), is_resume=resume).run())

    try:
        seen['dead'] = True
        paused = run(False)
        assert paused.status is JobStatus.RATE_LIMITED
        assert 'Rate limited' not in paused.error
        assert seen['refused'] == 1

        seen.update(dead=False, sources=[])
        assert run(True).status is JobStatus.COMPLETED
        assert not any('of c0' in source for source in seen['sources'])
    finally:
        manager.close()
