"""
Thread-safe translation state management
"""
import atexit
import threading
import time
import copy
import uuid
from datetime import datetime
from typing import Callable, Dict, Any, Optional, TYPE_CHECKING
from src.persistence.checkpoint_manager import CheckpointManager
from src.persistence.database import owner_still_running

if TYPE_CHECKING:
    from src.core.glossary import GlossaryStore


# In-memory job logs are a rolling window: the status endpoint returns the last
# 100 entries and the live view gets every entry over WebSocket, so keeping a
# whole book's worth only grew memory and the deep copies made per request.
MAX_STORED_LOG_ENTRIES = 500


def _append_bounded(logs: list, entry: Any) -> None:
    """Append in place, dropping the oldest entries beyond the cap."""
    logs.append(entry)
    overflow = len(logs) - MAX_STORED_LOG_ENTRIES
    if overflow > 0:
        del logs[:overflow]


# Statuses after which a job's worker is gone for good (a 'rate_limited' job
# counts only once it is interrupted, i.e. paused rather than waiting to
# auto-resume).
TERMINAL_STATUSES = frozenset({'completed', 'partial', 'error', 'interrupted'})

# Finished jobs stay in memory this long so the UI can still replay their
# completion card and resync after a reconnect; the history and resumable
# lists read SQLite, not this registry.
FINISHED_JOB_TTL_SECONDS = 6 * 3600

# Hard cap on finished jobs kept in memory, oldest evicted first.
MAX_FINISHED_JOBS = 200


# What a queue entry asks for: same file and same values mean the same work.
_REQUESTED_WORK_FIELDS = ('source_language', 'target_language', 'refine_only',
                          'refine_after', 'term_fix')


def _requested_work(config: Dict[str, Any]) -> Dict[str, Any]:
    return {k: config.get(k) for k in _REQUESTED_WORK_FIELDS}


def _elapsed(status: Optional[str], stats: Dict[str, Any]) -> Optional[float]:
    """Live elapsed time for an active job, the stored one for a finished job."""
    start = stats.get('start_time')
    if status in ('running', 'queued'):
        return time.time() - start if start else None
    if stats.get('elapsed_time') is not None:
        return stats.get('elapsed_time')
    return time.time() - start if start else None


def new_job_id() -> str:
    """A collision-free job id. Keeps the 'trans_' prefix the upload and
    checkpoint cleanup rely on; the random suffix makes two jobs created in
    the same millisecond distinct."""
    return f"trans_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"


def generate_server_session_id() -> str:
    """Generate a unique session ID for this server instance using timestamp."""
    import time
    return str(int(time.time()))


class TranslationStateManager:
    """Thread-safe manager for translation state"""

    def __init__(self, checkpoint_manager: Optional[CheckpointManager] = None, server_session_id: Optional[str] = None):
        self._translations: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()  # Use RLock to allow nested locking
        # Generate a unique session ID for this server instance
        self.server_session_id = server_session_id or generate_server_session_id()
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            server_session_id=self.server_session_id
        )
        self.glossary_store: Optional["GlossaryStore"] = None
        self._glossary_lock = threading.Lock()
        # Jobs with a live worker thread (running, or asleep waiting to
        # auto-resume after a rate limit). Guards against two workers on one
        # job; see try_claim_worker().
        self._active_workers: set = set()
        self._workers_lock = threading.Lock()

    def try_claim_worker(self, translation_id: str) -> bool:
        """Atomically reserve the job for one new worker.

        Returns False when a worker already owns it (a double-clicked resume,
        or a manual resume while the job waits to auto-resume). The caller
        must call release_worker() if it ends up not starting the worker.
        """
        with self._workers_lock:
            if translation_id in self._active_workers:
                return False
            self._active_workers.add(translation_id)
            return True

    def mark_worker_active(self, translation_id: str) -> None:
        """Record a live worker without the exclusivity check (fresh jobs)."""
        with self._workers_lock:
            self._active_workers.add(translation_id)

    def release_worker(self, translation_id: str) -> None:
        """Forget the job's worker. Called when the worker thread exits."""
        with self._workers_lock:
            self._active_workers.discard(translation_id)

    def is_worker_active(self, translation_id: str) -> bool:
        with self._workers_lock:
            return translation_id in self._active_workers

    def is_job_active(self, translation_id: str) -> bool:
        """True while a worker of this server, or a live CLI run, owns the job."""
        if self.is_worker_active(translation_id):
            return True
        job = self.checkpoint_manager.get_job(translation_id)
        if not isinstance(job, dict) or job.get('status') != 'running':
            return False
        return owner_still_running(job.get('owner_pid'), job.get('owner_heartbeat'))
    
    def _is_finished(self, data: Dict[str, Any]) -> bool:
        status = data.get('status')
        return status in TERMINAL_STATUSES or (status == 'rate_limited' and data.get('interrupted'))

    def evict_finished(self, now: Optional[float] = None) -> int:
        """Drop finished jobs older than the TTL (and beyond the cap).

        A job with a live worker is never evicted. Returns how many went.
        """
        now = time.time() if now is None else now
        with self._workers_lock:
            busy = set(self._active_workers)
        with self._lock:
            finished = []
            for tid, data in self._translations.items():
                if tid in busy or not self._is_finished(data):
                    continue
                finished_at = data.get('finished_at')
                if finished_at is None:
                    data['finished_at'] = finished_at = now
                finished.append((finished_at, tid))
            finished.sort()
            expired = {tid for ts, tid in finished if now - ts > FINISHED_JOB_TTL_SECONDS}
            overflow = len(finished) - len(expired) - MAX_FINISHED_JOBS
            if overflow > 0:
                remaining = [tid for _, tid in finished if tid not in expired]
                expired.update(remaining[:overflow])
            for tid in expired:
                del self._translations[tid]
            return len(expired)

    def create_translation(self, translation_id: str, config: Dict[str, Any]) -> None:
        """Create a new translation entry"""
        self.evict_finished()
        with self._lock:
            self._translations[translation_id] = {
                'status': 'queued',
                'progress': 0,
                'stats': {
                    'start_time': time.time(),
                    'total_chunks': 0,
                    'completed_chunks': 0,
                    'failed_chunks': 0,
                    # OpenRouter cost tracking
                    'openrouter_cost': 0.0,
                    'openrouter_prompt_tokens': 0,
                    'openrouter_completion_tokens': 0,
                    'openrouter_cost_estimated': False
                },
                'logs': [f"[{datetime.now().strftime('%H:%M:%S')}] Translation {translation_id} queued."],
                'result': None,
                'config': config,
                'interrupted': False,
                'output_filepath': None
            }
    
    def create_translation_once(self, translation_id: str, config: Dict[str, Any]) -> Optional[str]:
        """Create the entry unless the same queue entry was already submitted.

        Two browser tabs share one saved queue and can both submit its next
        file. An upload has a unique path, so the path identifies the queue
        entry. While a job on it is unfinished, any second submission is a
        duplicate; afterwards, only one asking for the same work is.

        Returns the id of the job that already covers the request, or None
        when the entry was created.
        """
        path = config.get('file_path')
        requested = _requested_work(config)
        with self._lock:
            if path:
                same_work = None
                for tid, data in self._translations.items():
                    other = data.get('config') or {}
                    if other.get('file_path') != path:
                        continue
                    if not self._is_finished(data):
                        return tid
                    # The worker may rewrite the config (detected language...).
                    if (data.get('requested_work') or _requested_work(other)) == requested:
                        same_work = tid
                if same_work is not None:
                    return same_work
            self.create_translation(translation_id, config)
            self._translations[translation_id]['requested_work'] = requested
            return None

    def discard_translation(self, translation_id: str) -> None:
        """Forget an entry whose worker could not be started."""
        with self._lock:
            self._translations.pop(translation_id, None)

    def update_translation(self, translation_id: str, updates: Dict[str, Any]) -> bool:
        """Update translation state safely"""
        with self._lock:
            if translation_id not in self._translations:
                return False
            
            translation = self._translations[translation_id]
            
            # Handle nested updates for stats
            if 'stats' in updates and isinstance(updates['stats'], dict):
                if 'stats' not in translation:
                    translation['stats'] = {}
                translation['stats'].update(updates['stats'])
                updates = {k: v for k, v in updates.items() if k != 'stats'}
            
            # Handle logs append
            if 'log' in updates:
                if 'logs' not in translation:
                    translation['logs'] = []
                _append_bounded(translation['logs'], updates['log'])
                updates = {k: v for k, v in updates.items() if k != 'log'}
            
            # Update remaining fields
            translation.update(updates)
            return True
    
    def get_translation(self, translation_id: str) -> Optional[Dict[str, Any]]:
        """Get translation state safely"""
        with self._lock:
            if translation_id not in self._translations:
                return None
            # Return a deep copy to prevent external modification of nested objects
            return copy.deepcopy(self._translations[translation_id])
    
    def get_translation_field(self, translation_id: str, field: str, default=None):
        """Get a specific field from translation state"""
        with self._lock:
            if translation_id not in self._translations:
                return default
            return self._translations[translation_id].get(field, default)
    
    def set_translation_field(self, translation_id: str, field: str, value: Any) -> bool:
        """Set a specific field in translation state"""
        with self._lock:
            if translation_id not in self._translations:
                return False
            data = self._translations[translation_id]
            data[field] = value
            if field in ('status', 'interrupted'):
                data['finished_at'] = time.time() if self._is_finished(data) else None
            return True
    
    def append_log(self, translation_id: str, log_entry: Any) -> bool:
        """Append a log entry to the job's bounded in-memory log."""
        with self._lock:
            if translation_id not in self._translations:
                return False
            if 'logs' not in self._translations[translation_id]:
                self._translations[translation_id]['logs'] = []
            _append_bounded(self._translations[translation_id]['logs'], log_entry)
            return True
    
    def merge_stats(self, translation_id: str, stats_update: Dict[str, Any],
                    finalize: Optional[Callable[[Dict[str, Any]], None]] = None
                    ) -> Optional[Dict[str, Any]]:
        """Merge an update into the job's stats and return a private copy.

        ``finalize`` may adjust the merged dict (derived fields) before the
        copy is taken. Everything happens under the lock: HTTP threads deep-
        copy the same dict, so it must never be mutated outside it. Returns
        None when the job does not exist.
        """
        with self._lock:
            if translation_id not in self._translations:
                return None
            stats = self._translations[translation_id].setdefault('stats', {})
            stats.update(stats_update)
            if finalize is not None:
                finalize(stats)
            return copy.deepcopy(stats)

    def get_stats(self, translation_id: str) -> Dict[str, Any]:
        """A private copy of the job's stats ({} when unknown)."""
        with self._lock:
            data = self._translations.get(translation_id)
            return copy.deepcopy(data.get('stats') or {}) if data else {}

    def update_stats(self, translation_id: str, stats_update: Dict[str, Any]) -> bool:
        """Update translation statistics"""
        with self._lock:
            if translation_id not in self._translations:
                return False
            if 'stats' not in self._translations[translation_id]:
                self._translations[translation_id]['stats'] = {}
            self._translations[translation_id]['stats'].update(stats_update)
            return True
    
    def exists(self, translation_id: str) -> bool:
        """Check if translation exists"""
        with self._lock:
            return translation_id in self._translations
    
    def get_all_translations(self) -> Dict[str, Dict[str, Any]]:
        """Get all translations (returns a deep copy)"""
        with self._lock:
            return copy.deepcopy(self._translations)
    
    def get_translation_summaries(self) -> list:
        """Get summaries of all translations for listing"""
        self.evict_finished()
        with self._lock:
            summaries = []
            for tid, data in self._translations.items():
                config = data.get('config', {})
                stats = data.get('stats', {})
                summaries.append({
                    "translation_id": tid,
                    "status": data.get('status'),
                    "progress": data.get('progress'),
                    "start_time": stats.get('start_time'),
                    "output_filename": config.get('output_filename'),
                    "input_filename": config.get('input_filename'),
                    "file_type": config.get('file_type', 'txt'),
                    # Include stats for UI restoration
                    "total_chunks": stats.get('total_chunks', 0),
                    "completed_chunks": stats.get('completed_chunks', 0),
                    "current_phase": stats.get('current_phase'),
                    "enable_refinement": stats.get('enable_refinement', False),
                    # Canonical progress contract (Step 2 seam), alongside the
                    # legacy fields above for back-compat.
                    "percent": stats.get('percent'),
                    "phase": stats.get('phase'),
                    "last_translation": data.get('last_translation'),
                    "input_file": config.get('input_filename'),
                    "failed_chunks": stats.get('failed_chunks', 0),
                    "elapsed_time": _elapsed(data.get('status'), stats),
                    # The same stats the Socket.IO updates carry, so a client
                    # that reconnects can resync the whole progress panel.
                    "stats": copy.deepcopy(stats),
                })
            return sorted(summaries, key=lambda x: x.get('start_time', 0), reverse=True)
    
    def is_interrupted(self, translation_id: str) -> bool:
        """Check if translation is interrupted"""
        with self._lock:
            if translation_id not in self._translations:
                return False
            return self._translations[translation_id].get('interrupted', False)
    
    def set_interrupted(self, translation_id: str, interrupted: bool = True) -> bool:
        """Set interrupted flag for translation"""
        with self._lock:
            if translation_id not in self._translations:
                return False
            self._translations[translation_id]['interrupted'] = interrupted
            return True

    def get_resumable_jobs(self):
        """Get all jobs that can be resumed from database"""
        return self.checkpoint_manager.get_resumable_jobs()

    def restore_job_from_checkpoint(self, translation_id: str) -> bool:
        """
        Restore a job from checkpoint into in-memory state.

        Args:
            translation_id: Job identifier

        Returns:
            True if restored successfully
        """
        checkpoint_data = self.checkpoint_manager.load_checkpoint(translation_id)
        if not checkpoint_data:
            return False

        job = checkpoint_data['job']
        stats = copy.deepcopy(job.get('progress') or {})
        # The stored start_time is when the job was first created. Keeping it
        # made every resumed pass report the whole wall-clock time since then,
        # pauses included, as its elapsed time (issue #285).
        stats['start_time'] = time.time()
        with self._lock:
            # Restore job into in-memory state
            # Use deepcopy for config to prevent mutation of stored config
            self._translations[translation_id] = {
                'status': 'paused',  # Will be set to 'running' when resumed
                'progress': 0,
                'stats': stats,
                'logs': [f"[{datetime.now().strftime('%H:%M:%S')}] Job restored from checkpoint."],
                'result': None,
                'config': copy.deepcopy(job['config']),
                'interrupted': False,
                'output_filepath': job['config'].get('output_filepath'),
                'resume_from_index': checkpoint_data['resume_from_index']
            }

        return True

    def delete_checkpoint(self, translation_id: str) -> bool:
        """
        Delete a checkpoint for a job.

        Args:
            translation_id: Job identifier

        Returns:
            True if deleted successfully
        """
        # Remove from in-memory state if exists
        with self._lock:
            if translation_id in self._translations:
                del self._translations[translation_id]

        # Delete from database
        return self.checkpoint_manager.delete_checkpoint(translation_id)

    def get_checkpoint_manager(self) -> CheckpointManager:
        """Get the checkpoint manager instance"""
        return self.checkpoint_manager

    def get_glossary_store(self) -> "GlossaryStore":
        """Return the shared GlossaryStore, instantiating it on first use.

        A single store is shared by the glossary blueprint and the translation
        handler so we don't end up with multiple stores each leaking
        per-thread SQLite connections.
        """
        if self.glossary_store is not None:
            return self.glossary_store
        with self._glossary_lock:
            if self.glossary_store is None:
                from src.core.glossary import GlossaryStore
                self.glossary_store = GlossaryStore()
            return self.glossary_store

    def close_glossary_store(self) -> None:
        """Close every connection held by the shared GlossaryStore, if any."""
        with self._glossary_lock:
            store = self.glossary_store
            self.glossary_store = None
        if store is not None:
            try:
                store.close_all()
            except Exception:
                pass


# Global instance
_state_manager = TranslationStateManager()


def get_state_manager() -> TranslationStateManager:
    """Get the global state manager instance"""
    return _state_manager


def get_glossary_store() -> "GlossaryStore":
    """Return the process-wide shared GlossaryStore."""
    return _state_manager.get_glossary_store()


@atexit.register
def _shutdown_glossary_store() -> None:
    """Close all GlossaryStore connections on interpreter shutdown."""
    try:
        _state_manager.close_glossary_store()
    except Exception:
        pass