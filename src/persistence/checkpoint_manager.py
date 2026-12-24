"""
Checkpoint manager for translation job persistence and resume functionality.
"""

import os
import hashlib
import json
import logging
import re
import shutil
import time
from typing import TYPE_CHECKING, Callable, Optional, Dict, List, Any, Tuple
from pathlib import Path
from .database import Database
from src.utils.atomic_file import atomic_write_bytes
from src.utils.security import (
    SecurityError, is_valid_job_id, is_within_directory, resolve_within,
)

if TYPE_CHECKING:
    from src.core.epub.xhtml_translation_state import XHTMLTranslationState


# Uploaded files are stored as "<16 hex chars>_<original name>"; the prefix is
# an implementation detail that must never reach the user interface.
_UPLOAD_PREFIX_RE = re.compile(r'^[0-9a-f]{16}_')


_logger = logging.getLogger(__name__)

# A partial state is two files. These fields do not change while a document is
# translated (and hold its pictures): they go to a companion file, written once
# and named after its content. Everything else is rewritten every few chunks in
# the main file, which names its companion under _SOURCE_REF.
_SOURCE_KEYS = ('chunks', 'original_chunks', 'global_tag_map',
                'original_body_html', 'doc_metadata', 'prompt_options')
_SOURCE_REF = 'source_file'


def _json_bytes(data: Dict[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def _source_prefix(state_file: Path) -> str:
    """Start of the companion names of this state file, and of no other.

    A hash of the state name: of fixed length (a long document name must not
    make a path too long), and never a prefix of another document's.
    """
    return hashlib.sha256(state_file.stem.encode('utf-8')).hexdigest()[:12]


def _source_name(state_file: Path, source: bytes) -> str:
    # Not '.json': the listing of the states must not see it.
    return f"{_source_prefix(state_file)}.{hashlib.sha256(source).hexdigest()[:16]}.source"


def _is_source_name(state_file: Path, name: Any) -> bool:
    """True for a bare companion name of this state file (never a path)."""
    pattern = _source_prefix(state_file) + r'\.[0-9a-f]{16}\.source'
    return isinstance(name, str) and re.fullmatch(pattern, name) is not None


def _read_source(state_file: Path, name: Any) -> Dict[str, Any]:
    """The constant fields of a state, from the companion its main file names."""
    if not _is_source_name(state_file, name):
        raise ValueError(f"Unexpected source file name: {name!r}")
    source = (state_file.parent / name).read_bytes()
    if _source_name(state_file, source) != name:
        raise ValueError(f"Source file does not match its name: {name}")
    data = json.loads(source.decode('utf-8'))
    return {key: data[key] for key in _SOURCE_KEYS}


def _write_source(path: Path, source: bytes) -> bool:
    """Write a companion unless it is already there intact; True if written."""
    try:
        if path.read_bytes() == source:
            return False
    except OSError:
        pass
    atomic_write_bytes(path, source)
    return True


def _remove_sources(state_file: Path, keep: Optional[str] = None) -> None:
    """Remove the companions of this state file, except ``keep``.

    A leftover is never read, so a failure only costs disk space.
    """
    for path in state_file.parent.glob(f"{_source_prefix(state_file)}.*.source"):
        if path.name != keep and _is_source_name(state_file, path.name):
            try:
                path.unlink()
            except OSError as e:
                _logger.warning(f"Could not delete {path}: {e}")


def _strip_upload_prefix(filename: str) -> str:
    """Remove the 16-hex upload prefix from a stored filename, if present."""
    return _UPLOAD_PREFIX_RE.sub('', filename)


class CheckpointManager:
    """
    Manages translation job checkpoints including database persistence
    and file storage for uploaded files.
    """

    # Age below which cleanup_orphan_uploads never deletes an item.
    ORPHAN_GRACE_SECONDS = 3600
    # Same for a single uploaded file: it may still wait in the queue of an
    # open browser tab, which only the browser knows about.
    QUEUED_UPLOAD_GRACE_SECONDS = 7 * 24 * 3600

    def __init__(self, db_path: str = "data/jobs.db", server_session_id: Optional[str] = None):
        """
        Initialize checkpoint manager.

        Args:
            db_path: Path to SQLite database
            server_session_id: Unique identifier for the current server session
        """
        self.db = Database(db_path)
        self.uploads_dir = Path("data/uploads")
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.server_session_id = server_session_id
        # (job, href) -> state file, so a save does not read the file it replaces.
        self._state_files: Dict[Tuple[str, str], Path] = {}

    def job_dir(self, translation_id: str) -> Path:
        """
        Return the upload directory of a job. The only place a job id becomes
        a filesystem path: every caller goes through here.

        Job ids reach this class from URL path segments, so an id such as
        '..', '..\\..' or 'C:\\Users' must never be joined onto uploads_dir
        (shutil.rmtree runs on the result).

        Raises:
            SecurityError: if `translation_id` is not a plain job id or the
                resulting path escapes uploads_dir.
        """
        if not is_valid_job_id(translation_id):
            raise SecurityError(f"Invalid job id: {translation_id!r}")
        job_dir = self.uploads_dir / translation_id
        if not is_within_directory(job_dir, self.uploads_dir):
            raise SecurityError(f"Job directory escapes uploads: {translation_id!r}")
        return job_dir

    def start_job(
        self,
        translation_id: str,
        file_type: str,
        config: Dict[str, Any],
        input_file_path: Optional[str] = None
    ) -> bool:
        """
        Start tracking a new translation job.

        Args:
            translation_id: Unique job identifier
            file_type: Type of file (txt, srt, epub)
            config: Full translation configuration. API keys are stripped at
                persistence (issue #213) — resume re-resolves them from .env
                or the resume request, never from the database.
            input_file_path: Path to input file (will be preserved if it's a temp file)

        Returns:
            True if started successfully
        """
        # Preserve input file first (updates config with preserved_input_path)
        if input_file_path:
            self._preserve_input_file(translation_id, input_file_path, config)

        # Create job in database with updated config and server session ID
        success = self.db.create_job(
            translation_id, file_type, config, self.server_session_id,
            owner_pid=os.getpid(),
        )

        return success

    def get_job(self, translation_id: str) -> Optional[Dict[str, Any]]:
        """
        Get job information by translation ID.

        Args:
            translation_id: Job identifier

        Returns:
            Job dictionary or None if not found
        """
        return self.db.get_job(translation_id)

    def update_job_config(self, translation_id: str, config: Dict[str, Any]) -> bool:
        """
        Update the configuration of an existing job.

        Args:
            translation_id: Job identifier
            config: New configuration dictionary

        Returns:
            True if updated successfully
        """
        return self.db.update_job_config(translation_id, config)

    def _preserve_input_file(
        self,
        translation_id: str,
        input_file_path: str,
        config: Dict[str, Any]
    ):
        """
        Preserve the input file for resume capability.

        Args:
            translation_id: Job identifier
            input_file_path: Original input file path
            config: Translation configuration (will be updated with preserved path)
        """
        # Check if file is in temp directory
        input_path = Path(input_file_path)

        # Only preserve if file exists
        if not input_path.exists():
            _logger.warning(f"Warning: Input file does not exist: {input_file_path}")
            return

        # Always preserve uploaded files for web interface
        # For CLI, only preserve if explicitly needed
        try:
            job_upload_dir = self.job_dir(translation_id)
        except SecurityError as e:
            _logger.warning(f"Not preserving input file: {e}")
            return
        job_upload_dir.mkdir(parents=True, exist_ok=True)

        # Keep the original filename (including any hash prefix)
        preserved_path = job_upload_dir / input_path.name

        try:
            shutil.copy2(input_file_path, preserved_path)
            # Update config with preserved path (stored in DB)
            config['preserved_input_path'] = str(preserved_path)
            _logger.debug(f"Input file preserved: {preserved_path}")
        except Exception as e:
            _logger.warning(f"Warning: Could not preserve input file: {e}")

    def save_checkpoint(
        self,
        translation_id: str,
        chunk_index: int,
        original_text: str,
        translated_text: Optional[str],
        chunk_data: Optional[Dict[str, Any]] = None,
        translation_context: Optional[Dict[str, Any]] = None,
        total_chunks: Optional[int] = None,
        completed_chunks: Optional[int] = None,
        failed_chunks: Optional[int] = None,
        epub_accumulated_stats: Optional[Dict[str, Any]] = None,
        unfinished_units: Optional[Dict[str, List[int]]] = None,
        degraded_units: Optional[Dict[str, List[int]]] = None,
        phase: str = 'translate'
    ) -> bool:
        """
        Save a checkpoint after translating a chunk.

        Args:
            translation_id: Job identifier
            chunk_index: Index of the chunk
            original_text: Original chunk text
            translated_text: Translated text (None if failed)
            chunk_data: Additional chunk metadata
            translation_context: LLM context for continuity
            total_chunks: Total number of chunks
            completed_chunks: Number of completed chunks
            failed_chunks: Number of failed chunks
            unfinished_units: EPUB per-file index of the chunks still to
                translate ({file_href: [chunk_index, ...]}, issue #261).
                Stored verbatim in the progress JSON so the next resume knows
                which files still have to be re-entered.
            degraded_units: EPUB per-file index of the chunks that are
                translated but carry only approximate tag positions (token
                alignment, {file_href: [chunk_index, ...]}). Stored verbatim
                alongside the map above, and kept separate from it on purpose:
                those chunks are never retried automatically (D3), so they must
                not reach the unfinished index, which drives the verdict.
            phase: Checkpoint namespace. 'refine' units are stored apart from
                the translation chunks and never move the job's progress
                pointer, which belongs to the translation.

        Returns:
            True if saved successfully
        """
        # Save chunk
        chunk_status = 'completed' if translated_text else 'failed'
        chunk_saved = self.db.save_chunk(
            translation_id,
            chunk_index,
            original_text,
            translated_text,
            chunk_data,
            chunk_status,
            phase=phase,
        )
        if phase != 'translate':
            return chunk_saved

        # Update job progress
        progress_saved = self.db.update_job_progress(
            translation_id,
            current_chunk_index=chunk_index,
            total_chunks=total_chunks,
            completed_chunks=completed_chunks,
            failed_chunks=failed_chunks,
            epub_accumulated_stats=epub_accumulated_stats,
            unfinished_units=unfinished_units,
            degraded_units=degraded_units
        )

        # Update translation context if provided
        if translation_context:
            self.db.update_translation_context(translation_id, translation_context)

        return chunk_saved and progress_saved

    def load_checkpoint(self, translation_id: str) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint data for a job.

        Args:
            translation_id: Job identifier

        Returns:
            Dictionary containing:
                - job: Job metadata and config
                - chunks: List of completed chunks
                - resume_from_index: Index to resume from
        """
        # Get job data
        job = self.db.get_job(translation_id)
        if not job:
            return None

        # Get chunks
        chunks = self.db.get_chunks(translation_id)

        # Determine resume point.
        #
        # New (uniform) convention: every format stores current_chunk_index as
        # the LAST COMPLETED unit, so resume is always current_chunk_index + 1.
        # New checkpoints carry the 'resume_index_semantics' = 'completed' marker
        # (set at job creation).
        #
        # Legacy fallback (pre-migration checkpoints, no marker): EPUB used to
        # store file_idx + 1 (the next file), so it must NOT add +1; TXT/SRT
        # stored the last completed chunk, so they add +1.
        progress = job['progress']
        file_type = job.get('file_type', 'txt')

        if progress.get('resume_index_semantics') == 'completed':
            resume_from_index = progress['current_chunk_index'] + 1
        elif file_type == 'epub':
            resume_from_index = max(0, progress['current_chunk_index'])
        else:
            resume_from_index = progress['current_chunk_index'] + 1

        failed_chunk_indices = [
            c['chunk_index'] for c in chunks if c.get('status') == 'failed'
        ]

        return {
            'job': job,
            'chunks': chunks,
            'resume_from_index': resume_from_index,
            'failed_chunk_indices': failed_chunk_indices,
            'translation_context': job.get('translation_context'),
            'job_phase': job.get('job_phase') or 'translate',
            'refine_resume_index': self.refine_resume_index(translation_id),
        }

    def refine_resume_index(self, translation_id: str) -> int:
        """Index the refine pass of this job resumes from (0 when none ran)."""
        done = [c['chunk_index'] for c in self.db.get_chunks(translation_id, phase='refine')
                if c.get('status') == 'completed']
        return (max(done) + 1) if done else 0

    def set_job_phase(self, translation_id: str, phase: str) -> bool:
        """Persist the phase the job is entering ('translate' or 'refine')."""
        return self.db.set_job_phase(translation_id, phase)

    def claim_job(self, translation_id: str) -> bool:
        """Take over a stored job to resume it; False if a live process runs it."""
        return self.db.claim_job(translation_id, os.getpid(), self.server_session_id)

    def reserve_output_path(self, translation_id: str,
                            choose: Callable[[Callable[[str], bool]], str]) -> str:
        """Pick and record a job's output file (see Database.reserve_output_path)."""
        return self.db.reserve_output_path(translation_id, choose)

    def touch_owner(self, translation_id: str) -> bool:
        """Heartbeat: this process still runs the job (see owner_still_running)."""
        return self.db.touch_owner(translation_id, os.getpid())

    def get_resumable_jobs(self) -> List[Dict[str, Any]]:
        """
        Get all jobs that can be resumed.

        Returns:
            List of job summaries with progress information
        """
        jobs = self.db.get_resumable_jobs()

        # Enrich with additional info
        for job in jobs:
            progress = job['progress']
            total = progress.get('total_chunks', 0)
            completed = progress.get('completed_chunks', 0)

            if total > 0:
                job['progress_percentage'] = int((completed / total) * 100)
            else:
                job['progress_percentage'] = 0

            # Get input and output file names from config
            config = job['config']

            # Extract input filename (use file_path, then preserved_input_path as fallback)
            input_path = config.get('file_path') or config.get('preserved_input_path', 'unknown')
            if input_path != 'unknown':
                job['input_filename'] = Path(input_path).name
            else:
                job['input_filename'] = 'unknown'

            # Extract output filename
            output_filename = config.get('output_filename', 'unknown')
            job['output_filename'] = output_filename if output_filename != 'unknown' else 'unknown'

        return jobs

    def get_job_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Get the most recently completed jobs, newest first.

        Args:
            limit: Maximum number of rows to return (clamped by the database
                layer to 1..200)

        Returns:
            List of completed job summaries enriched with display fields.
            The raw 'config' stays attached; the HTTP layer strips it.
        """
        jobs = self.db.get_job_history(limit)

        for job in jobs:
            config = job.get('config') or {}
            progress = job.get('progress') or {}

            # Prefer the filename persisted with the job. Rows created before
            # that field existed only carry the on-disk path, whose basename
            # still wears the 16-hex upload prefix.
            input_filename = config.get('input_filename')
            if not input_filename:
                input_path = config.get('file_path') or config.get('preserved_input_path')
                if input_path:
                    input_filename = _strip_upload_prefix(Path(input_path).name)
                else:
                    input_filename = 'unknown'

            job['input_filename'] = input_filename
            job['output_filename'] = config.get('output_filename', 'unknown')
            job['total_chunks'] = progress.get('total_chunks', 0)
            job['completed_chunks'] = progress.get('completed_chunks', 0)

        return jobs

    def reset_running_jobs_on_startup(self) -> int:
        """
        Reset jobs with 'running' status from previous server sessions to 'interrupted'.

        Only resets jobs that have a different server_session_id, preserving
        jobs that are actually running in the current session. This prevents
        browser refreshes from interrupting active translations.

        This should be called on server startup to handle jobs that were
        interrupted by a server crash or restart. These jobs will then
        appear in the resumable jobs list.

        Returns:
            Number of jobs reset
        """
        if not self.server_session_id:
            # Fallback: if no session ID, don't reset anything to be safe
            return 0
        return self.db.reset_running_jobs(self.server_session_id)

    def cleanup_old_jobs(self, max_age_days: int = 30) -> Tuple[int, int]:
        """
        Clean up old jobs and their associated files.

        This removes jobs untouched for max_age_days and cleans up their
        upload directories to prevent database and disk bloat.

        Args:
            max_age_days: Days without activity before a job goes (default 30)

        Returns:
            Tuple of (jobs_deleted, files_cleaned)
        """
        # One list decides both what leaves the database and whose files go.
        old_jobs = self.db.get_expired_job_ids(max_age_days)
        jobs_deleted = self.db.cleanup_old_jobs(max_age_days)
        old_jobs = [job_id for job_id in old_jobs if self.db.get_job(job_id) is None]

        # Clean up upload directories for deleted jobs
        files_cleaned = 0
        for job_id in old_jobs:
            try:
                job_upload_dir = self.job_dir(job_id)
            except SecurityError as e:
                _logger.warning(f"Skipping upload cleanup: {e}")
                continue
            if job_upload_dir.exists():
                try:
                    shutil.rmtree(job_upload_dir)
                    files_cleaned += 1
                except Exception as e:
                    _logger.warning(f"Warning: Could not delete upload directory for {job_id}: {e}")

        return jobs_deleted, files_cleaned

    def cleanup_orphan_uploads(self) -> int:
        """
        Clean up upload files/directories that don't have corresponding jobs in the database.

        These are "orphan" items left behind from previous incomplete cleanups.
        Handles:
        - job folders (trans_xxx from the web UI, cli_xxx from the CLI, ...):
          deleted only when no job row carries that ID
        - hash_filename files (legacy upload files)

        Folders modified within ORPHAN_GRACE_SECONDS are kept: another process
        creates a job folder just before it inserts the job row. Files are kept
        for QUEUED_UPLOAD_GRACE_SECONDS.

        Returns:
            Number of orphan items deleted
        """
        orphans_deleted = 0

        if not self.uploads_dir.exists():
            return 0

        # Get all job IDs and preserved file paths from database
        try:
            import sqlite3
            conn = sqlite3.connect(self.db.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT translation_id, config FROM translation_jobs")
            db_job_ids = set()
            preserved_files = set()  # Full file paths that are referenced
            for row in cursor.fetchall():
                db_job_ids.add(row['translation_id'])
                config = json.loads(row['config'])
                preserved_path = config.get('preserved_input_path', '')
                if preserved_path:
                    # Store the filename to check against orphan files
                    preserved_files.add(Path(preserved_path).name)
            conn.close()
        except Exception as e:
            _logger.warning(f"Warning: Error getting job IDs: {e}")
            return 0

        # Check each item in uploads directory
        for item in self.uploads_dir.iterdir():
            item_name = item.name

            # Skip test folders
            if item_name.startswith('test_'):
                continue

            is_orphan = True

            try:
                grace = (self.ORPHAN_GRACE_SECONDS if item.is_dir()
                         else self.QUEUED_UPLOAD_GRACE_SECONDS)
                if time.time() - item.stat().st_mtime < grace:
                    continue
            except OSError:
                continue

            if item.is_dir():
                # A job folder is named after its job ID, whatever the prefix
                # (trans_ for web jobs, cli_ for CLI jobs). Only a folder no
                # job row points to is an orphan.
                if item_name in db_job_ids:
                    is_orphan = False
            else:
                # It's a file - check if it's referenced by any job
                if item_name in preserved_files:
                    is_orphan = False

            if is_orphan:
                try:
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
                    orphans_deleted += 1
                except Exception as e:
                    _logger.warning(f"Warning: Could not delete orphan {item_name}: {e}")

        return orphans_deleted

    def mark_paused(self, translation_id: str) -> bool:
        """
        Mark a job as paused (user-initiated stop).

        Args:
            translation_id: Job identifier

        Returns:
            True if updated successfully
        """
        return self.db.update_job_progress(translation_id, status='paused')

    def mark_interrupted(self, translation_id: str) -> bool:
        """
        Mark a job as interrupted (unexpected stop/error).

        Args:
            translation_id: Job identifier

        Returns:
            True if updated successfully
        """
        return self.db.update_job_progress(translation_id, status='interrupted')

    def mark_partial(self, translation_id: str) -> bool:
        """
        Mark a job as 'partial' — the translation loop finished but some chunks
        remain in failed state. The job stays resumable so the user can retry
        those chunks without re-running the whole file.
        """
        return self.db.update_job_progress(translation_id, status='partial')

    def mark_error(self, translation_id: str) -> bool:
        """
        Mark a job as errored. The job stays resumable (get_resumable_jobs
        includes 'error'), so the checkpoint must NOT be cleaned up.
        """
        return self.db.update_job_progress(translation_id, status='error')

    def mark_completed(self, translation_id: str) -> bool:
        """
        Mark a job as completed.

        Args:
            translation_id: Job identifier

        Returns:
            True if updated successfully
        """
        return self.db.update_job_progress(translation_id, status='completed')

    def mark_running(self, translation_id: str) -> bool:
        """
        Mark a job as running (resumed).

        Args:
            translation_id: Job identifier

        Returns:
            True if updated successfully
        """
        return self.db.update_job_progress(translation_id, status='running')

    def delete_checkpoint(self, translation_id: str) -> bool:
        """
        Delete a job checkpoint completely (user-initiated cleanup).

        Args:
            translation_id: Job identifier

        Returns:
            True if deleted successfully
        """
        try:
            job_upload_dir = self.job_dir(translation_id)
        except SecurityError as e:
            _logger.warning(f"Refusing to delete checkpoint: {e}")
            return False

        # Delete from database (chunks deleted via CASCADE)
        db_deleted = self.db.delete_job(translation_id)

        # Delete preserved files
        if job_upload_dir.exists():
            try:
                shutil.rmtree(job_upload_dir)
            except Exception as e:
                _logger.warning(f"Warning: Could not delete upload directory: {e}")

        return db_deleted

    def prune_job_data(self, translation_id: str) -> bool:
        """
        Drop the bulky resume data of a job while keeping its database row.

        Called on the success path: the translation_jobs row survives so the
        job can be listed by the history endpoint (and is swept later by
        cleanup_old_jobs), but the checkpoint chunks and the preserved upload
        directory are removed because nothing can resume from them any more.

        This method NEVER touches translation_jobs. Use delete_checkpoint for
        the user-initiated "forget this job entirely" path.

        Args:
            translation_id: Job identifier

        Returns:
            True if the chunks were deleted successfully
        """
        ok = self.db.delete_chunks(translation_id)

        try:
            job_upload_dir = self.job_dir(translation_id)
        except SecurityError as e:
            _logger.warning(f"Not pruning upload directory: {e}")
            return ok
        if job_upload_dir.exists():
            try:
                shutil.rmtree(job_upload_dir)
            except Exception as e:
                _logger.warning(f"Warning: Could not delete upload directory: {e}")

        return ok

    def get_preserved_input_path(self, translation_id: str) -> Optional[str]:
        """
        Get the preserved input file path for a job.

        Args:
            translation_id: Job identifier

        Returns:
            Path to preserved input file or None
        """
        job = self.db.get_job(translation_id)
        if not job:
            return None

        config = job['config']
        preserved_path = config.get('preserved_input_path')

        if preserved_path and Path(preserved_path).exists():
            return preserved_path

        return None

    def save_epub_file(
        self,
        translation_id: str,
        file_href: str,
        file_content: bytes
    ) -> bool:
        """
        Save a translated XHTML file for EPUB reconstruction.

        Args:
            translation_id: Job identifier
            file_href: Relative path within EPUB (e.g., "OEBPS/chapter1.xhtml")
            file_content: Raw file content (bytes)

        Returns:
            True if saved successfully
        """
        try:
            job_dir = self.job_dir(translation_id) / "translated_files"
        except SecurityError as e:
            _logger.error(f"Refusing to save EPUB file: {e}")
            return False
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            # Preserve directory structure, but never outside the job directory:
            # file_href comes from the EPUB manifest and is attacker-controlled
            file_path = resolve_within(job_dir, file_href)
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # The temporary file stays out of translated_files: a leftover
            # there would be restored into the book.
            atomic_write_bytes(file_path, file_content, tmp_dir=job_dir.parent)
            return True
        except SecurityError:
            _logger.error(f"Refusing unsafe EPUB file href: {file_href}")
            return False
        except Exception as e:
            _logger.error(f"Error saving EPUB file {file_href}: {e}")
            return False

    def has_epub_file(self, translation_id: str, file_href: str) -> bool:
        """True when save_epub_file stored a translation of this document."""
        try:
            stored = self.job_dir(translation_id) / "translated_files"
            return resolve_within(stored, file_href).is_file()
        except SecurityError:
            return False

    def restore_epub_files(
        self,
        translation_id: str,
        work_dir: Path
    ) -> bool:
        """
        Restore translated XHTML files from checkpoint to work_dir.

        Args:
            translation_id: Job identifier
            work_dir: Work directory where files should be restored

        Returns:
            True if restore successful
        """
        try:
            translated_files_dir = self.job_dir(translation_id) / "translated_files"
        except SecurityError as e:
            _logger.error(f"Refusing to restore EPUB files: {e}")
            return False
        if not translated_files_dir.exists():
            return False

        try:
            for file_path in translated_files_dir.rglob('*'):
                if file_path.is_file():
                    rel_path = file_path.relative_to(translated_files_dir)
                    try:
                        dest_path = resolve_within(
                            work_dir, str(rel_path).replace('\\', '/')
                        )
                    except SecurityError:
                        _logger.warning(f"Skipping unsafe restored EPUB path: {rel_path}")
                        continue
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file_path, dest_path)
            return True
        except Exception as e:
            _logger.error(f"Error restoring EPUB files: {e}")
            return False

    def _xhtml_state_path(self, translation_id: str, file_href: str) -> Path:
        """
        Compute the on-disk path of an XHTML partial-state file for `file_href`.

        This is the single authority for that name (_state_file handles two
        hrefs sharing it). Issue #261 was caused
        by save/load/delete each recomputing their own sanitised filename
        inline: the file loop deleted with a different key (the temp-dir-
        relative path) than the one the chunk loop saved under (the
        `content_href`), so the delete silently never matched and stale
        "finished" states blocked every retry. Routing every caller through
        this one helper makes that kind of divergence impossible.

        The sanitisation rule (`/` and `\\` replaced with `_`) is kept
        byte-for-byte identical to the original inline version so that state
        files already on disk keep resolving to the same path.

        Raises SecurityError for an invalid job id (see job_dir).

        Does NOT create the parent directory; callers that write must call
        `mkdir(parents=True, exist_ok=True)` on the returned path's parent
        themselves.
        """
        return (self.job_dir(translation_id) / "xhtml_states"
                / f"{self._state_name(file_href)}.json")

    @staticmethod
    def _state_name(file_href: str) -> str:
        # A drive prefix ('C:') would make pathlib treat the name as a
        # drive-relative path and drop the state directory in front of it.
        # Hrefs without ':' keep their historical file name.
        return file_href.replace('/', '_').replace('\\', '_').replace(':', '_')

    def _state_file(self, translation_id: str, file_href: str) -> Path:
        """The state file of this document, for a load, a save or a delete.

        Two hrefs may share the historical name ("a/b.xhtml", "a_b.xhtml").
        The second one gets a name of its own instead of the other's state.
        """
        key = (translation_id, file_href)
        if key not in self._state_files:
            shared = self._xhtml_state_path(translation_id, file_href)
            digest = hashlib.sha256(file_href.encode('utf-8')).hexdigest()[:12]
            own = shared.with_name(f"{shared.stem}.{digest}.json")
            use_own = own.exists() or self._belongs_to_another(shared, file_href)
            self._state_files[key] = own if use_own else shared
        return self._state_files[key]

    @classmethod
    def _belongs_to_another(cls, state_file: Path, file_href: str) -> bool:
        try:
            stored = json.loads(state_file.read_text(encoding='utf-8')).get('file_href')
        except (OSError, ValueError, AttributeError):
            return False  # missing or unreadable: nothing to protect
        return (isinstance(stored, str) and stored != file_href
                and cls._state_name(stored).lower() == cls._state_name(file_href).lower())

    def save_xhtml_partial_state(
        self,
        translation_id: str,
        file_href: str,
        state: 'XHTMLTranslationState'
    ) -> bool:
        """
        Save partial translation state for an XHTML file (chunk-level checkpoint).

        This enables interruption and resume at the chunk level within a single
        XHTML file, rather than only at the file level.

        Args:
            translation_id: Job identifier
            file_href: Relative path in EPUB (e.g., "OEBPS/chapter1.xhtml")
            state: XHTMLTranslationState instance to save

        Returns:
            True if saved successfully
        """
        from datetime import datetime

        try:
            state_file = self._state_file(translation_id, file_href)
        except SecurityError as e:
            _logger.error(f"Refusing to save partial state: {e}")
            return False

        # Update timestamp
        from datetime import timezone
        state.updated_at = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')

        try:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            # These files are the only record of the chunks already translated,
            # and they are saved every few chunks: never written in place.
            # Companion first: the main file never names a missing one.
            data = state.to_dict()
            source = _json_bytes({key: data.pop(key) for key in _SOURCE_KEYS})
            data[_SOURCE_REF] = _source_name(state_file, source)
            new_source = _write_source(state_file.parent / data[_SOURCE_REF], source)
            atomic_write_bytes(state_file, _json_bytes(data))
            if new_source:
                _remove_sources(state_file, keep=data[_SOURCE_REF])

            _logger.debug(f"Partial state saved: {state_file} (chunk {state.current_chunk_index}/{len(state.chunks)})")

            # Update main checkpoint progress with global_stats if available
            # This ensures the UI shows correct progress across all XHTML files
            if state.global_stats:
                self.db.update_job_progress(
                    translation_id=translation_id,
                    current_chunk_index=None,  # Don't update chunk index
                    total_chunks=state.global_stats.get('total_chunks'),
                    completed_chunks=state.global_stats.get('completed_chunks'),
                    failed_chunks=state.global_stats.get('failed_chunks')
                )
                _logger.debug(f"Updated main checkpoint with global stats: {state.global_stats.get('completed_chunks')}/{state.global_stats.get('total_chunks')} chunks")

            return True
        except Exception as e:
            _logger.error(f"Error saving partial state: {e}")
            return False

    def load_xhtml_partial_state(
        self,
        translation_id: str,
        file_href: str
    ) -> Optional['XHTMLTranslationState']:
        """
        Load partial translation state for an XHTML file.

        Args:
            translation_id: Job identifier
            file_href: Relative path in EPUB (e.g., "OEBPS/chapter1.xhtml")

        Returns:
            XHTMLTranslationState instance or None if not found
        """
        from src.core.epub.xhtml_translation_state import XHTMLTranslationState

        try:
            self._state_files.pop((translation_id, file_href), None)
            state_file = self._state_file(translation_id, file_href)
        except SecurityError as e:
            _logger.error(f"Refusing to load partial state: {e}")
            return None

        if not state_file.exists():
            return None

        try:
            with open(state_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # States saved in one file by earlier versions have no companion.
            if _SOURCE_REF in data:
                data.update(_read_source(state_file, data[_SOURCE_REF]))

            state = XHTMLTranslationState.from_dict(data)

            # Validate the loaded state
            if not state.validate():
                _logger.warning(f"Warning: Loaded state is invalid, ignoring: {state_file}")
                return None

            _logger.debug(f"Partial state loaded: {state_file} (resuming from chunk {state.current_chunk_index}/{len(state.chunks)})")
            return state
        except Exception as e:
            _logger.error(f"Error loading partial state: {e}")
            return None

    def delete_xhtml_partial_state(
        self,
        translation_id: str,
        file_href: str
    ) -> bool:
        """
        Delete partial state after successful completion of XHTML file translation.

        Args:
            translation_id: Job identifier
            file_href: Relative path in EPUB

        Returns:
            True if deleted successfully or file didn't exist
        """
        try:
            state_file = self._state_file(translation_id, file_href)
            self._state_files.pop((translation_id, file_href), None)
        except SecurityError as e:
            _logger.warning(f"Refusing to delete partial state: {e}")
            return False

        # Main file first: a stop in between leaves unread companions, not a
        # state without its source.
        if state_file.exists():
            try:
                state_file.unlink()
            except Exception as e:
                _logger.warning(f"Warning: Could not delete partial state: {e}")
                return False
        _remove_sources(state_file)
        return True

    def list_xhtml_partial_states(self, translation_id: str) -> List[str]:
        """
        List all partial states for a translation job.

        Args:
            translation_id: Job identifier

        Returns:
            List of file_href strings that have partial states
        """

        try:
            states_dir = self.job_dir(translation_id) / "xhtml_states"
        except SecurityError as e:
            _logger.warning(f"Not listing partial states: {e}")
            return []
        if not states_dir.exists():
            return []

        states = []
        for state_file in states_dir.glob("*.json"):
            # The sanitised filename cannot be reliably reversed (it is lossy
            # for any href containing an underscore), so read the file_href
            # that was saved inside the payload instead. Fall back to the
            # file stem only if the payload is missing or unreadable.
            file_href = state_file.stem
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                file_href = data.get('file_href') or file_href
            except Exception as e:
                _logger.warning(f"Warning: Could not read partial state {state_file} for listing: {e}")
            states.append(file_href)
        return states

    def close(self):
        """Close database connection."""
        self.db.close()
