"""One worker per stored job, one output file per job, across processes."""

import asyncio
import os
import time

import pytest

from src.core.job import JobConfig, JobResult, JobStatus
from src.core.job.runner import JobRunner, JobSinks
from src.core.llm.provider_config import ProviderConfig
from src.persistence.checkpoint_manager import CheckpointManager

COMPLETE = {'total_chunks': 1, 'completed_chunks': 1, 'failed_chunks': 0, 'unfinished_chunks': 0}


class Sinks(JobSinks):
    failed = None

    def job_failed(self, job, error):
        self.failed = error

    def notify(self, event, context):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "book.txt"
    source.write_text("one\n", encoding="utf-8")
    db = str(tmp_path / "data" / "jobs.db")
    return tmp_path, source, CheckpointManager(db_path=db), CheckpointManager(db_path=db)


def _job(tmp_path, source, name="out.txt"):
    return JobConfig(
        operation='translate', file_type='txt', input_path=str(source),
        output_path=str(tmp_path / name), source_language="English", target_language="French",
        provider=ProviderConfig(provider="poe", model="fake", api_key="unused"), origin='cli')


def _runner(job, tid, manager, engine, **kwargs):
    return JobRunner(job, translation_id=tid, checkpoint_manager=manager,
                     sinks=kwargs.pop('sinks', None) or Sinks(),
                     engines={'translate_file': engine}, **kwargs)


def _writes(text, gate=None):
    async def engine(job, ctx):
        if gate is not None:
            await gate.wait()
        with open(job.output_path, "w", encoding="utf-8") as f:
            f.write(text)
        return JobResult.from_run(COMPLETE, job.output_path, engine_ok=True)
    return engine


async def _paused(job, ctx):
    return JobResult.interrupted(output_path=job.output_path)


def _set_owner(manager, tid, *, pid, heartbeat=None):
    conn = manager.db._get_connection()
    conn.execute("UPDATE translation_jobs SET status = 'running', owner_pid = ?, owner_heartbeat = ? "
                 "WHERE translation_id = ?", (pid, heartbeat or time.time(), tid))
    conn.commit()


# -- one output file per job -------------------------------------------------

def test_two_jobs_started_together_write_two_files(env):
    tmp_path, source, first, second = env

    async def both():
        gate = asyncio.Barrier(2)
        return await asyncio.gather(
            _runner(_job(tmp_path, source), 'cli_a', first, _writes("A", gate)).run(),
            _runner(_job(tmp_path, source), 'cli_b', second, _writes("B", gate)).run())

    a, b = asyncio.run(both())
    assert {os.path.basename(a.output_path), os.path.basename(b.output_path)} == {"out.txt", "out (1).txt"}
    assert open(a.output_path, encoding="utf-8").read() == "A"
    assert open(b.output_path, encoding="utf-8").read() == "B"
    assert first.get_job('cli_b')['config']['output_filename'] == os.path.basename(b.output_path)


def test_a_resumed_job_does_not_overwrite_a_file_written_meanwhile(env):
    tmp_path, source, manager, _ = env
    asyncio.run(_runner(_job(tmp_path, source), 'cli_a', manager, _paused).run())
    asyncio.run(_runner(_job(tmp_path, source), 'cli_b', manager, _writes("B")).run())

    job = JobConfig.from_persisted(manager.get_job('cli_a')['config'], input_path=str(source))
    result = asyncio.run(_runner(job, 'cli_a', manager, _writes("A"), is_resume=True).run())

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "B"
    assert result.output_path == str(tmp_path / "out (1).txt")
    # The next resume of the same job goes on with the new name.
    assert manager.get_job('cli_a')['config']['output_filename'] == "out (1).txt"


def test_a_resumed_job_keeps_its_own_file(env):
    """An older finished job once used the same name; its file was deleted."""
    tmp_path, source, manager, _ = env
    asyncio.run(_runner(_job(tmp_path, source), 'cli_old', manager, _writes("old")).run())
    (tmp_path / "out.txt").unlink()
    asyncio.run(_runner(_job(tmp_path, source), 'cli_a', manager, _paused).run())
    (tmp_path / "out.txt").write_text("partial", encoding="utf-8")

    job = JobConfig.from_persisted(manager.get_job('cli_a')['config'], input_path=str(source))
    result = asyncio.run(_runner(job, 'cli_a', manager, _writes("A"), is_resume=True).run())
    assert result.output_path == str(tmp_path / "out.txt")


def test_a_crashed_job_does_not_hold_its_name(env):
    tmp_path, source, manager, _ = env
    asyncio.run(_runner(_job(tmp_path, source), 'cli_a', manager, _paused).run())
    _set_owner(manager, 'cli_a', pid=2 ** 30)
    result = asyncio.run(_runner(_job(tmp_path, source), 'cli_b', manager, _writes("B")).run())
    assert result.output_path == str(tmp_path / "out.txt")


# -- one worker per stored job -----------------------------------------------

def _stored(env):
    tmp_path, source, manager, _ = env
    asyncio.run(_runner(_job(tmp_path, source), 'cli_a', manager, _paused).run())
    return JobConfig.from_persisted(manager.get_job('cli_a')['config'], input_path=str(source))


def test_a_resumed_job_leaves_the_resumable_list_while_it_runs(env):
    manager = env[2]
    job = _stored(env)
    seen = []

    async def engine(job, ctx):
        row = manager.get_job('cli_a')
        seen.append((row['status'], row['owner_pid'], manager.get_resumable_jobs()))
        return await _writes("A")(job, ctx)

    asyncio.run(_runner(job, 'cli_a', manager, engine, is_resume=True).run())
    assert seen == [('running', os.getpid(), [])]


def test_a_job_run_by_a_live_process_cannot_be_resumed(env):
    manager = env[2]
    job = _stored(env)
    _set_owner(manager, 'cli_a', pid=os.getppid())
    calls = []

    async def engine(job, ctx):
        calls.append(1)
        return await _writes("A")(job, ctx)

    sinks = Sinks()
    result = asyncio.run(_runner(job, 'cli_a', manager, engine, is_resume=True, sinks=sinks).run())
    assert result.status is JobStatus.FAILED
    assert 'already running' in sinks.failed
    assert calls == []
    row = manager.get_job('cli_a')
    assert (row['status'], row['owner_pid']) == ('running', os.getppid())


def test_a_job_whose_process_died_can_be_resumed(env):
    manager = env[2]
    job = _stored(env)
    _set_owner(manager, 'cli_a', pid=2 ** 30)
    result = asyncio.run(_runner(job, 'cli_a', manager, _writes("A"), is_resume=True).run())
    assert result.status is JobStatus.COMPLETED


def test_only_one_of_two_processes_claims_a_job(env, monkeypatch):
    first, second = env[2], env[3]
    _stored(env)
    monkeypatch.setattr("src.persistence.database.is_process_alive", lambda pid: True)
    assert first.db.claim_job('cli_a', 111111)
    assert not second.db.claim_job('cli_a', 222222)


def test_cancelled_job_is_interrupted_not_failed(env):
    tmp_path, source, manager, _ = env

    async def cancel_it():
        started = asyncio.Event()

        async def engine(job, ctx):
            started.set()
            await asyncio.sleep(60)

        task = asyncio.ensure_future(_runner(_job(tmp_path, source), 'cli_a', manager, engine).run())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_it())
    assert manager.get_job('cli_a')['status'] == 'interrupted'
