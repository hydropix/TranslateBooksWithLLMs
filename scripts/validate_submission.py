"""
Validate benchmark data files against their schema.

The folder of a file selects its schema: `translations/`, `judgments/`, or
`submissions_v1_archive/` for the old layout. Only the format is checked.

Usage:
    python scripts/validate_submission.py benchmark/data/translations/<model>.json [...]

Exit code 0 if all files are valid, 1 otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import jsonschema

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "benchmark" / "schemas"
SCHEMA_BY_FOLDER = {
    "translations": "translations.schema.json",
    "judgments": "judgments.schema.json",
    "submissions_v1_archive": "submission.schema.json",
}


def _load_validator(folder: str) -> jsonschema.Draft202012Validator:
    with (SCHEMAS_DIR / SCHEMA_BY_FOLDER[folder]).open("r", encoding="utf-8") as f:
        return jsonschema.Draft202012Validator(json.load(f))


def _format_error(err: jsonschema.ValidationError) -> str:
    location = "/".join(str(p) for p in err.absolute_path) or "<root>"
    return f"{location}: {err.message}"


def validate(path: Path) -> list[str]:
    folder = path.resolve().parent.name
    if folder not in SCHEMA_BY_FOLDER or path.suffix != ".json":
        return [f"Expected a .json file directly in one of: {', '.join(SCHEMA_BY_FOLDER)}"]

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return [f"Failed to read JSON: {exc}"]

    # Compared as text: a path can mix list indexes and property names.
    errors = sorted(_load_validator(folder).iter_errors(data), key=lambda e: [str(p) for p in e.absolute_path])
    return [_format_error(e) for e in errors]


def run(paths: Iterable[Path]) -> int:
    failed = 0
    paths = list(paths)
    if not paths:
        print("No files provided.")
        return 0

    for path in paths:
        if not path.is_file():
            print(f"[FAIL] {path}: file not found")
            failed += 1
            continue

        errors = validate(path)
        if errors:
            print(f"[FAIL] {path} ({len(errors)} error(s)):")
            for err in errors[:25]:
                print(f"  - {err}")
            if len(errors) > 25:
                print(f"  ... and {len(errors) - 25} more")
            failed += 1
        else:
            print(f"[OK]   {path}")

    if failed:
        print(f"\n{failed} of {len(paths)} file(s) failed validation.")
        return 1
    print(f"\nAll {len(paths)} file(s) are valid.")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 0
    paths = [Path(p) for p in sys.argv[1:]]
    return run(paths)


if __name__ == "__main__":
    sys.exit(main())
