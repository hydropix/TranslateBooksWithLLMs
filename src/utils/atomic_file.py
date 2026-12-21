"""Replace a file in one step, so a crash never leaves half of it.

A resume file rewritten in place is empty, then partial, while it is being
written: a power cut, a full disk or a killed process in that window destroys
the previous state along with the new one.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Optional

# Windows refuses to replace a file another program holds open. Antivirus and
# search indexers do so for a few milliseconds after each write.
_REPLACE_ATTEMPTS = 6
_REPLACE_DELAY = 0.05


def atomic_write_bytes(path: Path, data: bytes, tmp_dir: Optional[Path] = None) -> None:
    """Write ``data`` to ``path``; on any error the previous file is untouched.

    Args:
        path: Destination; its directory must exist.
        data: Full new content.
        tmp_dir: Where the temporary file goes (default: next to ``path``).
            Must be on the same volume. Pass one when every file of the
            destination directory is meaningful to a reader.
    """
    path = Path(path)
    # Not tempfile.mkstemp: its 0600 mode would follow the file.
    tmp_name = Path(tmp_dir or path.parent) / f'.write-{uuid.uuid4().hex}.tmp'
    try:
        with open(tmp_name, 'xb') as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        _replace(tmp_name, path)
    except BaseException:
        try:
            os.remove(tmp_name)
        except OSError:
            pass
        raise


def _replace(source: Path, destination: Path) -> None:
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(_REPLACE_DELAY * attempt)
