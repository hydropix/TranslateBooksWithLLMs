#!/usr/bin/env python3
"""Rerun the jobs of a workflow run that never got a GitHub-hosted runner.

GitHub cancels a job after about 15 minutes when no runner is free, which is
frequent for Apple Silicon. Only those jobs are rerun, up to MAX_ATTEMPTS
attempts in total. A real build failure is never rerun: the run stays red.

Usage (needs the `gh` CLI, GH_TOKEN and GH_REPO):
    python scripts/rerun_unassigned_jobs.py <run_id>
"""

import json
import os
import subprocess
import sys
import time

MAX_ATTEMPTS = 3
POLL_SECONDS = 30
# Annotation set by GitHub on a job it gave up on for lack of a runner.
NO_RUNNER_MESSAGE = "not acquired by Runner"


def api(path, method="GET"):
    """Call the GitHub API on the current repository and return the parsed JSON."""
    result = subprocess.run(
        ["gh", "api", "--method", method, f"repos/{os.environ['GH_REPO']}/{path}"],
        check=True, stdout=subprocess.PIPE, encoding="utf-8",
    )
    return json.loads(result.stdout) if result.stdout.strip() else None


def wait_for_attempt(run_id, attempt):
    """Wait until the given attempt (or a later one) is completed."""
    while True:
        try:
            run = api(f"actions/runs/{run_id}")
            if run["run_attempt"] >= attempt and run["status"] == "completed":
                return run
        except subprocess.CalledProcessError:
            print("Could not read the run, trying again", flush=True)
        time.sleep(POLL_SECONDS)


def lacked_runner(job):
    annotations = api(f"check-runs/{job['id']}/annotations")
    return any(NO_RUNNER_MESSAGE in (a["message"] or "") for a in annotations)


def main(argv):
    if len(argv) != 2:
        print("Usage: rerun_unassigned_jobs.py <run_id>", file=sys.stderr)
        return 1
    run_id = argv[1]
    attempt = 1

    while True:
        run = wait_for_attempt(run_id, attempt)
        attempt = run["run_attempt"]
        if run["conclusion"] == "success":
            print(f"Attempt {attempt} succeeded")
            return 0

        jobs = api(f"actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")["jobs"]
        unsuccessful = [j for j in jobs if j["conclusion"] not in ("success", "skipped")]
        unassigned = [j for j in unsuccessful if lacked_runner(j)]
        if not unassigned:
            print(f"Attempt {attempt}: no job lacked a runner, nothing to rerun")
            return 0

        names = ", ".join(j["name"] for j in unassigned)
        if attempt >= MAX_ATTEMPTS:
            print(f"::error::Still no runner after {attempt} attempts: {names}")
            return 1

        print(f"Attempt {attempt}: no runner for {names}, rerunning", flush=True)
        if len(unassigned) == len(unsuccessful):
            api(f"actions/runs/{run_id}/rerun-failed-jobs", method="POST")
        else:
            # Something else really failed: rerun one job and leave that failure
            # alone. GitHub only accepts one single-job rerun at a time.
            api(f"actions/jobs/{unassigned[0]['id']}/rerun", method="POST")
        attempt += 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
