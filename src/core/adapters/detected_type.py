"""Format of a job's input file, shared by translate_file and refine_file."""

import os

from .exceptions import UnsupportedFormatError
from src.core.job import JobContext
from src.utils.file_detector import detect_file_type, detect_file_type_by_content


def detect_job_file_type(input_filepath: str, ctx: JobContext) -> str:
    """Detect the format, by extension first, then by content."""
    _, ext = os.path.splitext(input_filepath.lower())

    # Content decides for files with non-standard extensions (e.g., .log, .text)
    try:
        detected_type = detect_file_type(input_filepath)
    except ValueError:
        detected_type = detect_file_type_by_content(input_filepath)
        if detected_type is None:
            raise UnsupportedFormatError(
                f"Cannot determine file type for: {ext}. "
                f"The file does not appear to be a supported format."
            )

    if detected_type != ext.lstrip('.'):
        ctx.log("file_type_detected",
                f"📄 File with extension '{ext}' detected as '{detected_type.upper()}' format")
    return detected_type
