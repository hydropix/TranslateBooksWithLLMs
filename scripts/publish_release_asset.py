#!/usr/bin/env python3
"""Attach build files to the GitHub release of a tag.

The release is created only when it does not exist yet. The title and notes of
an existing release are never changed, so notes written by hand are safe
whatever the order in which the platform builds finish.

Usage (needs the `gh` CLI and GH_TOKEN):
    python scripts/publish_release_asset.py v1.8.6 TranslateBook-Windows.zip [...]
"""

import subprocess
import sys

INITIAL_NOTES_FILE = "build/release-install-notes.md"


def gh(*args):
    """Run a gh command and return its exit code. Output goes to the job log."""
    return subprocess.run(["gh", *args]).returncode


def release_exists(tag):
    return gh("release", "view", tag, "--json", "url") == 0


def ensure_release(tag):
    """Make sure the release exists. Safe when several builds call it at once."""
    if release_exists(tag):
        return True
    created = gh(
        "release", "create", tag,
        "--verify-tag", "--title", tag, "--notes-file", INITIAL_NOTES_FILE,
    )
    # A failed creation is fine when another build has just created the release.
    return created == 0 or release_exists(tag)


def main(argv):
    if len(argv) < 3:
        print("Usage: publish_release_asset.py <tag> <file> [<file> ...]", file=sys.stderr)
        return 1
    tag, files = argv[1], argv[2:]
    if not ensure_release(tag):
        print(f"Could not find or create the release {tag}", file=sys.stderr)
        return 1
    return gh("release", "upload", tag, *files, "--clobber")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
