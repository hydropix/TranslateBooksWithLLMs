"""Unit tests for the scripts that publish release files and rerun release builds."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
NO_RUNNER = "The job was not acquired by Runner of type hosted even after multiple attempts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publish = _load("publish_release_asset")
rerun = _load("rerun_unassigned_jobs")


class FakeReleases:
    """Stands in for `gh release`, recording the commands that change something."""

    def __init__(self, exists=False, create_fails=False, race=False):
        self.exists = exists
        self.create_fails = create_fails
        self.race = race
        self.writes = []

    def __call__(self, _release, command, *args):
        if command == "view":
            return 0 if self.exists else 1
        self.writes.append(command)
        if command == "create":
            self.exists = self.race or not self.create_fails
            return 1 if self.create_fails or self.race else 0
        return 0


@pytest.mark.parametrize(
    "releases, code, writes",
    [
        (FakeReleases(exists=True), 0, ["upload"]),
        (FakeReleases(), 0, ["create", "upload"]),
        (FakeReleases(race=True), 0, ["create", "upload"]),
        (FakeReleases(create_fails=True), 1, ["create"]),
    ],
    ids=["existing", "missing", "created-by-another-build", "creation-refused"],
)
def test_publish_never_edits_a_release(monkeypatch, releases, code, writes):
    monkeypatch.setattr(publish, "gh", releases)
    assert publish.main(["x", "v1.0.0", "file.zip"]) == code
    assert releases.writes == writes


def test_initial_notes_exist():
    assert (ROOT / publish.INITIAL_NOTES_FILE).is_file()


class FakeRun:
    """A workflow run whose attempts are lists of (job name, conclusion, message)."""

    def __init__(self, *attempts):
        self.attempts = attempts
        self.current = 1
        self.reruns = []

    def __call__(self, path, method="GET"):
        jobs = self.attempts[self.current - 1]
        if method == "POST":
            self.reruns.append(path)
            self.current += 1
            return None
        if path.endswith("/annotations"):
            message = jobs[int(path.split("/")[1])][2]
            return [{"message": message}] if message else []
        if "/jobs" in path:
            return {"jobs": [
                {"id": i, "name": name, "conclusion": conclusion}
                for i, (name, conclusion, _) in enumerate(jobs)
            ]}
        ok = all(conclusion == "success" for _, conclusion, _ in jobs)
        return {
            "run_attempt": self.current,
            "status": "completed",
            "conclusion": "success" if ok else "failure",
        }


INTEL_OK = ("Intel", "success", None)
ARM_OK = ("ARM", "success", None)
ARM_WAITING = ("ARM", "cancelled", NO_RUNNER)
RERUN_FAILED = "actions/runs/7/rerun-failed-jobs"


@pytest.mark.parametrize(
    "attempts, code, reruns",
    [
        ([[INTEL_OK, ARM_WAITING], [INTEL_OK, ARM_OK]], 0, [RERUN_FAILED]),
        ([[INTEL_OK, ARM_WAITING]] * 3, 1, [RERUN_FAILED] * 2),
        ([[INTEL_OK, ("ARM", "failure", "Process completed with exit code 1.")]], 0, []),
        ([[INTEL_OK, ("ARM", "cancelled", "The run was canceled by @someone.")]], 0, []),
        (
            [[("Intel", "failure", None), ARM_WAITING], [("Intel", "failure", None), ARM_OK]],
            0,
            ["actions/jobs/1/rerun"],
        ),
    ],
    ids=["second-try", "three-attempts-max", "real-failure", "cancelled-by-hand", "mixed"],
)
def test_only_jobs_without_runner_are_rerun(monkeypatch, attempts, code, reruns):
    run = FakeRun(*attempts)
    monkeypatch.setattr(rerun, "api", run)
    monkeypatch.setattr(rerun.time, "sleep", lambda _: None)
    assert rerun.main(["x", "7"]) == code
    assert run.reruns == reruns


def test_rerun_workflow_watches_the_build_workflows():
    """workflow_run matches by name: a renamed build would silently stop being watched."""
    watcher = (WORKFLOWS / "rerun-unassigned-builds.yml").read_text(encoding="utf-8")
    for build in ("build-macos.yml", "build-windows.yml"):
        name = (WORKFLOWS / build).read_text(encoding="utf-8").splitlines()[0]
        assert f"- {name.removeprefix('name: ')}\n" in watcher
