"""
Generic translator orchestrator using the adapter pattern.

This module provides a unified translation workflow that works with any file format
through the FormatAdapter interface.
"""

import re
from typing import Callable, Optional, Dict, Any, TYPE_CHECKING
from pathlib import Path

from .format_adapter import FormatAdapter
from src.core.progress import ProgressReporter

if TYPE_CHECKING:
    from src.core.job import JobConfig, JobContext


class _ValidationFailed:
    """LLM content that failed adapter validation after all retry attempts.

    Carries the best-effort content so already-valid parts (e.g. the SRT
    cues whose markers did come back) survive in the output while the unit
    itself is recorded as failed.
    """

    def __init__(self, content: str):
        self.content = content


def _join_instructions(*parts: str) -> str:
    """Join the non-empty instruction blocks with a blank line."""
    return "\n\n".join(p for p in parts if p)


def _progress_fields(progress: ProgressReporter, restored_count: int,
                     raw_fallback_count: Optional[int] = None) -> Dict[str, Any]:
    """The quality fields of a stats emit (the counts come from the reporter).

    ``unfinished_chunks`` is what the job still owes: every unit without a
    committed translation, failed ones included. It is emitted from the first
    stats update so the key is never absent while the job runs (issue #261,
    D9): a checkpoint resumed with nothing left pending never reaches the
    per-unit emit, and classify_completion must not fall back to the
    historical fallback_used counter in that case.
    """
    fields: Dict[str, Any] = {
        'unfinished_chunks': max(0, progress.total - progress.succeeded),
    }
    if raw_fallback_count is not None:
        fields['raw_fallback_used'] = raw_fallback_count
    fields.update(_run_counters(progress.done, restored_count))
    return fields


def _run_counters(processed_count: int, restored_count: int) -> Dict[str, int]:
    """Per-run twins of the counters the UI's rate context reads.

    The progress payload's `completed_chunks` includes the units restored from
    the checkpoint, so on a resumed run it cannot answer "how much did THIS run
    do?" - which is the denominator the completion card's percentages need.

    The four numerators are structurally 0 here: this pipeline (TXT/SRT/DOCX)
    has no placeholder/token-alignment machinery and never emits their
    accumulated counterparts either, so the UI already reads them as 0. They are
    emitted anyway, so the payload shape is the same for every format and
    `state_manager.update_stats` (which merges key by key) never sees one of
    them appear or vanish mid-job.
    """
    return {
        'run_processed_chunks': max(0, processed_count - restored_count),
        'run_successful_after_retry': 0,
        'run_token_alignment_used': 0,
        'run_fallback_used': 0,
        'run_placeholder_errors': 0,
    }


class GenericTranslator:
    """
    Generic orchestrator for translating files using format adapters.

    This is the single translation engine for TXT and SRT, shared by both the
    web API and the CLI (via src.core.adapters.translate_file). The legacy
    per-format functions it replaced (translate_chunks, the *_with_callbacks
    dispatchers) have been removed.

    It provides a unified workflow:
    1. Prepare file via adapter
    2. Get translation units
    3. Load checkpoint if exists
    4. Translate each unit with LLM
    5. Save each translated unit
    6. Reconstruct output file
    7. Clean up resources
    """

    def __init__(
        self,
        adapter: FormatAdapter,
        checkpoint_manager: Any,  # CheckpointManager
        translation_id: str
    ):
        """
        Initialize the generic translator.

        Args:
            adapter: Format-specific adapter (TxtAdapter, SrtAdapter, etc.)
            checkpoint_manager: Checkpoint manager for resume capability
            translation_id: Unique identifier for this translation job
        """
        self.adapter = adapter
        self.checkpoint_manager = checkpoint_manager
        self.translation_id = translation_id

    async def translate(self, job: "JobConfig", ctx: "JobContext") -> bool:
        """
        Execute the complete translation workflow.

        Args:
            job: The job. Reads the languages, the provider (the client is
                built with ``create_llm_provider(job.provider_for(...))``),
                ``context_window``, ``auto_adjust_context``,
                ``prompt_options``, ``bilingual_output`` (output contains both
                original and translated text) and ``parallel_workers``
                (resolved against the provider; local providers are forced
                back to 1. When 1, behavior is the sequential loop, including
                cross-chunk translation context chaining).
            ctx: Log callback, stats callback (receives ProgressReporter
                payloads: the chunk counts plus unfinished_chunks and the
                run_* twins) and interruption check. The checkpoint
                manager and job id are the ones given to the constructor.

        Returns:
            True if translation completed successfully, False otherwise

        Raises:
            RateLimitError: propagated unchanged so the caller can pause.
        """
        source_language = job.source_language
        target_language = job.target_language
        model_name = job.model
        llm_provider = job.llm_provider
        log_callback = ctx.log_callback
        progress = ProgressReporter(ctx.stats_callback)
        check_interruption_callback = ctx.check_interruption
        bilingual_output = job.bilingual_output
        parallel_workers = job.parallel_workers

        llm_client = None
        try:
            # 1. Prepare file for translation
            if log_callback:
                log_callback("prepare_start", f"Preparing {self.adapter.format_name.upper()} file for translation")

            if not await self.adapter.prepare_for_translation():
                if log_callback:
                    log_callback("prepare_failed", "Failed to prepare file for translation")
                return False
            if log_callback:
                for warning in self.adapter.warnings:
                    log_callback("input_warning", f"⚠️ {warning}")

            # 2. Get translation units
            units = self.adapter.get_translation_units()
            total_units = len(units)

            if total_units == 0:
                if log_callback:
                    log_callback("no_units", "No translation units found in file")
                return False

            if log_callback:
                log_callback("units_found", f"Found {total_units} translation units")

            # Send initial stats with total_chunks
            progress.begin(total_units)
            progress.emit(_progress_fields(progress, 0))

            # 3. Check for checkpoint and resume
            restored_completed = set()
            checkpoint_data = self.checkpoint_manager.load_checkpoint(self.translation_id)

            if checkpoint_data:
                # Re-chunk with the parameters the job was started with, so a
                # chunk-size change between pause and resume cannot shift the
                # indices the stored translations were written against.
                units = await self._align_chunking_with_checkpoint(
                    checkpoint_data, units, log_callback
                )
                total_units = len(units)
                self._follow_moved_units(checkpoint_data, units)
                await self.adapter.resume_from_checkpoint(checkpoint_data)
                # Pending work is derived from per-chunk statuses, not from the
                # progress pointer: the pointer advances past failed units, so
                # resuming from it alone would skip them forever (issue #204).
                # A stored unit only counts when its source text still matches
                # the unit at that index; anything else is re-translated.
                restored_completed = set()
                mismatched = 0
                for c in checkpoint_data.get('chunks', []):
                    idx = c.get('chunk_index', -1)
                    if c.get('status') != 'completed' or not 0 <= idx < total_units:
                        continue
                    stored_source = c.get('original_text')
                    if stored_source is not None and stored_source != units[idx].content:
                        mismatched += 1
                        continue
                    restored_completed.add(idx)
                if mismatched and log_callback:
                    log_callback("checkpoint_mismatch",
                        f"⚠️ {mismatched} checkpointed unit(s) no longer match the source "
                        f"text at their position - they will be translated again")
                if log_callback:
                    log_callback("checkpoint_resumed",
                        f"Resuming: {len(restored_completed)}/{total_units} units already translated")
                # Update stats with resumed progress
                progress.begin(total_units, done=len(restored_completed))
                progress.emit(_progress_fields(progress, len(restored_completed)))
            else:
                # 4. Create new translation job
                self.checkpoint_manager.start_job(
                    translation_id=self.translation_id,
                    file_type=self.adapter.format_name,
                    config={
                        'input_file_path': str(self.adapter.input_file_path),
                        'output_file_path': str(self.adapter.output_file_path),
                        'source_language': source_language,
                        'target_language': target_language,
                        'model_name': model_name,
                        'llm_provider': llm_provider,
                        **self.adapter.config
                    },
                    input_file_path=str(self.adapter.input_file_path)
                )

            # 5. Create the LLM provider (and, for Ollama, the adaptive
            # context manager: same sizing as the EPUB pipeline).
            from src.core.llm.factory import create_llm_provider
            from src.core.translator import generate_translation_request, previous_context_tail
            from src.core.epub.llm_setup import create_context_manager, initial_context_size

            context_window = job.context_window
            auto_adjust_context = job.auto_adjust_context
            initial_context, is_thinking_model = initial_context_size(
                model_name, auto_adjust_context, context_window)
            llm_client = create_llm_provider(job.provider_for(
                context_window=initial_context, log_callback=log_callback))
            context_manager = create_context_manager(
                llm_provider=llm_provider,
                auto_adjust_context=auto_adjust_context,
                initial_context=initial_context,
                is_thinking_model=is_thinking_model,
                log_callback=log_callback,
            )

            # 6. Translate each unit (sequentially, or with continuous concurrency)
            from src.config import (
                resolve_parallel_workers, UNIT_VALIDATION_RETRIES, SAVE_RAW_LLM_RESPONSES
            )
            from src.core.common.parallel import aclosing, iter_ordered_concurrent
            from src.core.llm.exceptions import RateLimitError

            workers = resolve_parallel_workers(llm_provider, parallel_workers)
            sequential = workers == 1
            prompt_options = job.engine_prompt_options()
            max_validation_attempts = 1 + max(0, UNIT_VALIDATION_RETRIES)

            raw_log = self._open_raw_response_log(log_callback) if SAVE_RAW_LLM_RESPONSES else None

            # Acceptance of a well-tagged answer (shared request core): a
            # refusal, a cut-off or runaway answer, or the source copied back
            # when the languages differ is rejected and retried like a
            # validation failure, never saved as translated.
            from src.core.request_core import languages_differ, tagged_answer_problem
            reject_echo = languages_differ(source_language, target_language)

            # Adapters that protect spans with [idN] placeholders (Markdown)
            # use the existing placeholder prompt mode.
            placeholder_format = self.adapter.placeholder_format

            def answer_check(source_text, answer):
                return tagged_answer_problem(answer, source_text, reject_echo=reject_echo)

            last_context = ""
            # Units whose translation was taken from an untagged raw reply:
            # saved, but worth a look, so they are counted and reported.
            raw_fallback_units = set()

            async def _translate_unit(i):
                """Translate one unit. Reads last_context only in sequential mode
                (parallel runs have no stable 'previous translation').

                Results failing adapter validation (e.g. SRT [N] markers
                dropped by the LLM) are retried with a reinforced prompt up
                to max_validation_attempts; after exhaustion the best-effort
                content is returned wrapped in _ValidationFailed.

                A rejected answer (refusal, cut off, runaway, source copied
                back) is retried the same way; if the last attempt was still
                rejected, the unit fails (None): nothing of it is saved."""
                unit = units[i]
                if log_callback:
                    log_callback("unit_start",
                        f"Translating unit {i+1}/{total_units} ({unit.unit_id})")

                base_instructions = _join_instructions(
                    (prompt_options or {}).get('custom_instructions', ''),
                    self.adapter.get_format_instructions(),
                )
                attempt_options = (
                    {**(prompt_options or {}), 'custom_instructions': base_instructions}
                    if base_instructions else prompt_options
                )
                result = None
                rejected = []

                for attempt in range(max_validation_attempts):
                    record_raw = None
                    if raw_log is not None:
                        def record_raw(response, _attempt=attempt + 1):
                            raw_log.record(i, _attempt, response, model_name)

                    result = await generate_translation_request(
                        main_content=unit.content,
                        previous_translation_context=(last_context if sequential else ""),
                        source_language=source_language,
                        target_language=target_language,
                        model=model_name,
                        llm_client=llm_client,
                        log_callback=log_callback,
                        prompt_options=attempt_options,
                        context_manager=context_manager,
                        has_placeholders=placeholder_format is not None,
                        placeholder_format=placeholder_format,
                        raw_response_callback=record_raw,
                        on_raw_fallback=lambda _i=i: raw_fallback_units.add(_i),
                        answer_check=answer_check,
                        on_rejected=rejected.append,
                    )

                    if not result and rejected:
                        # The answer came back but was not a translation.
                        feedback = f"answer rejected: {rejected[-1]}"
                        rejected.clear()
                        if log_callback:
                            log_callback("unit_answer_rejected",
                                f"Unit {i+1}/{total_units}: {feedback} "
                                f"(attempt {attempt+1}/{max_validation_attempts})")
                        reinforced = self.adapter.get_rejection_retry_instructions(feedback)
                        attempt_options = {
                            **(prompt_options or {}),
                            'custom_instructions': _join_instructions(
                                base_instructions, reinforced
                            ),
                        }
                        result = None
                        continue

                    # API failure / empty result: existing failure semantics.
                    if not result:
                        return result

                    feedback = self.adapter.validate_unit_translation(
                        unit.unit_id, result
                    )
                    if feedback is None:
                        return result

                    if log_callback:
                        log_callback("unit_validation_failed",
                            f"Unit {i+1}/{total_units}: {feedback} "
                            f"(attempt {attempt+1}/{max_validation_attempts})")

                    reinforced = self.adapter.get_validation_retry_instructions(feedback)
                    attempt_options = {
                        **(prompt_options or {}),
                        'custom_instructions': _join_instructions(
                            base_instructions, reinforced
                        ),
                    }

                if result is None:
                    if log_callback:
                        log_callback("unit_answer_rejected_exhausted",
                            f"Unit {i+1}/{total_units}: every answer was rejected after "
                            f"{max_validation_attempts} attempts — the unit keeps its "
                            f"source text, is marked failed and will be retried on resume")
                    return None

                if log_callback:
                    log_callback("unit_validation_exhausted",
                        f"Unit {i+1}/{total_units} still incomplete after "
                        f"{max_validation_attempts} attempts — keeping valid "
                        f"parts and marking the unit failed")
                return _ValidationFailed(result)

            async def _save_partial_and_pause(at_index):
                if log_callback:
                    log_callback("translation_interrupted",
                        f"Translation interrupted at unit {at_index+1}/{total_units}")
                # Try to save partial output for TXT/SRT/PGN (fast reconstruction).
                # For EPUB, partial output may not be valid, so we skip it.
                if self.adapter.format_name in ['txt', 'srt', 'pgn', 'md']:
                    try:
                        if log_callback:
                            log_callback("reconstruct_partial", "Saving partial output before interruption")
                        output_bytes = await self.adapter.reconstruct_output(bilingual=bilingual_output)
                        with open(self.adapter.output_file_path, 'wb') as f:
                            f.write(output_bytes)
                    except Exception as e:
                        if log_callback:
                            log_callback("reconstruct_partial_failed",
                                f"Could not save partial output: {str(e)}")
                self.checkpoint_manager.mark_paused(self.translation_id)

            def _emit_unit_progress():
                progress.emit(_progress_fields(
                    progress, len(restored_completed), len(raw_fallback_units)))

            def _record_failure(i, unit):
                if log_callback:
                    log_callback("unit_failed", f"Failed to translate unit {i+1}/{total_units}")
                progress.record(succeeded=False)
                self.checkpoint_manager.save_checkpoint(
                    translation_id=self.translation_id,
                    chunk_index=i,
                    original_text=unit.content,
                    translated_text=None,
                    chunk_data=unit.metadata,
                    total_chunks=total_units,
                    failed_chunks=progress.failed
                )
                _emit_unit_progress()

            # Everything without a committed translation is (re)translated:
            # never-attempted units AND previously failed ones.
            pending = [i for i in range(total_units) if i not in restored_completed]
            rate_limit_error = None
            remaining = len(pending)
            # First not-yet-committed index; used for the pause log message.
            next_index = pending[0] if pending else total_units

            # Continuous concurrency: up to `workers` requests in flight at once,
            # results delivered strictly in index order so checkpoints stay
            # contiguous. should_interrupt stops launching new units; already
            # in-flight ones still complete and commit. aclosing() is required:
            # the rate-limit branch breaks out of the loop, and only closing the
            # generator cancels the requests still in flight.
            async with aclosing(iter_ordered_concurrent(
                pending, workers, _translate_unit, check_interruption_callback
            )) as stream:
                async for i, result in stream:
                    unit = units[i]

                    if isinstance(result, RateLimitError):
                        # Stop before committing this unit so resume restarts at it.
                        rate_limit_error = result
                        break

                    remaining -= 1

                    if isinstance(result, Exception):
                        if log_callback:
                            log_callback("unit_error",
                                f"Error translating unit {i+1}/{total_units}: {str(result)}")
                        _record_failure(i, unit)
                        next_index = i + 1
                        continue

                    if isinstance(result, _ValidationFailed):
                        # Keep whatever parsed (e.g. the cues whose markers came
                        # back) so the output stays best-effort, but record the
                        # unit as failed: the job ends 'partial' and the unit is
                        # fully retranslated on retry (issue #204 mechanics).
                        await self.adapter.save_unit_translation(
                            unit.unit_id, result.content
                        )
                        _record_failure(i, unit)
                        next_index = i + 1
                        continue

                    translated_content = result
                    if translated_content:
                        save_success = await self.adapter.save_unit_translation(
                            unit.unit_id, translated_content
                        )
                        if not save_success:
                            if log_callback:
                                cause = getattr(self.adapter, 'last_error', None)
                                log_callback("save_failed",
                                    f"Failed to save translation for unit {unit.unit_id}"
                                    + (f": {cause}" if cause else ""))
                            progress.record(succeeded=False)
                            _emit_unit_progress()
                            next_index = i + 1
                            continue

                        progress.record()
                        self.checkpoint_manager.save_checkpoint(
                            translation_id=self.translation_id,
                            chunk_index=i,
                            original_text=unit.content,
                            translated_text=translated_content,
                            chunk_data=unit.metadata,
                            total_chunks=total_units,
                            completed_chunks=progress.succeeded
                        )
                        _emit_unit_progress()

                        if sequential:
                            context_text = translated_content
                            if placeholder_format is not None:
                                # Placeholder numbers of another chunk would
                                # only confuse the next request.
                                context_text = re.sub(r'\[id\d+\]\s*', '', context_text)
                            last_context = previous_context_tail(context_text)

                        if log_callback:
                            log_callback("unit_complete",
                                f"Unit {i+1}/{total_units} translated successfully")
                    else:
                        _record_failure(i, unit)

                    next_index = i + 1

            if rate_limit_error is not None:
                # Re-raise to trigger auto-pause (handled by the caller).
                raise rate_limit_error

            # If the scheduler stopped early because interruption was requested,
            # the committed units are persisted; save partial output and pause.
            if (remaining > 0
                    and check_interruption_callback and check_interruption_callback()):
                await _save_partial_and_pause(next_index)
                return False

            if raw_fallback_units and log_callback:
                log_callback("raw_fallback_summary",
                    f"⚠️ {len(raw_fallback_units)} unit(s) came back without translation "
                    f"tags and were saved from the raw response: "
                    f"{sorted(k + 1 for k in raw_fallback_units)}. Check them in the output.")

            # 7. Reconstruct output file
            if log_callback:
                log_callback("reconstruct_start", "Reconstructing output file")

            try:
                output_bytes = await self.adapter.reconstruct_output(bilingual=bilingual_output)

                # Save final file
                with open(self.adapter.output_file_path, 'wb') as f:
                    f.write(output_bytes)

                if log_callback:
                    log_callback("reconstruct_complete",
                        f"Output file written to {self.adapter.output_file_path}")

            except Exception as e:
                if log_callback:
                    log_callback("reconstruct_failed",
                        f"Failed to reconstruct output: {str(e)}")
                return False

            # 8. Cleanup
            await self.adapter.cleanup()

            # 9. Mark job as completed only when every unit is genuinely
            # translated; otherwise keep the checkpoint resumable so the
            # failed units can be retried (issue #204).
            failed_count = progress.failed
            if failed_count == 0 and progress.succeeded == total_units:
                self.checkpoint_manager.mark_completed(self.translation_id)
                if log_callback:
                    log_callback("translation_complete",
                        f"Translation completed successfully: {total_units} units")
                return True
            else:
                self.checkpoint_manager.mark_partial(self.translation_id)
                if log_callback:
                    log_callback("translation_partial",
                        f"Translation completed with {failed_count} failures out of "
                        f"{total_units} units — checkpoint kept for retry")
                return False

        except Exception as e:
            # Re-raise RateLimitError to trigger auto-pause
            from src.core.llm.exceptions import RateLimitError
            if isinstance(e, RateLimitError):
                raise
            if log_callback:
                log_callback("translation_error", f"Translation error: {str(e)}")
            return False
        finally:
            # Ensure cleanup even on error
            try:
                await self.adapter.cleanup()
            except Exception:
                pass
            # The client owns an httpx connection pool; the server runs many
            # jobs in one process, so it must be closed on every exit path.
            if llm_client is not None and hasattr(llm_client, 'close'):
                try:
                    await llm_client.close()
                except Exception:
                    pass

    # Adapter config keys that decide how the input is cut into units.
    CHUNKING_CONFIG_KEYS = ('max_tokens_per_chunk', 'soft_limit_ratio', 'lines_per_block')

    async def _align_chunking_with_checkpoint(self, checkpoint_data, units, log_callback):
        """Re-prepare the adapter with the chunking parameters stored with the job.

        The job config persisted at start_job holds the adapter config the
        units were built with. When the current run was given different
        values (e.g. a changed MAX_TOKENS_PER_CHUNK), the stored ones win,
        exactly like plain_text_pipeline replays its stored segmentation.
        """
        stored = ((checkpoint_data.get('job') or {}).get('config') or {})
        changed = {
            key: stored[key] for key in self.CHUNKING_CONFIG_KEYS
            if key in stored and stored[key] is not None
            and stored[key] != self.adapter.config.get(key)
        }
        if not changed:
            return units
        if log_callback:
            log_callback("checkpoint_chunking_restored",
                f"Resuming with the chunking parameters the job was started with: {changed}")
        self.adapter.config.update(changed)
        if not await self.adapter.prepare_for_translation():
            raise RuntimeError("Could not re-split the input with the checkpoint's chunking parameters")
        return self.adapter.get_translation_units()

    def _follow_moved_units(self, checkpoint_data, units) -> None:
        """Give each stored translation the position its source text has now.

        A new version may cut one passage differently, which shifts every unit
        after it. Without this, all of them would be translated (and paid)
        again although their text is unchanged. Moved units are saved again
        at once, because later saves overwrite the rows of their old position.
        """
        def usable(chunk):
            return (chunk.get('status') == 'completed' and chunk.get('translated_text')
                    and chunk.get('original_text') is not None)

        by_index = {c.get('chunk_index'): c for c in checkpoint_data.get('chunks', []) if usable(c)}
        by_source = {c['original_text']: c for c in by_index.values()}
        moved = []
        for i, unit in enumerate(units):
            if i in by_index and by_index[i]['original_text'] == unit.content:
                continue
            stored = by_source.get(unit.content)
            if stored is not None:
                moved.append({**stored, 'chunk_index': i, 'chunk_data': unit.metadata})
        if not moved:
            return
        taken = {c['chunk_index'] for c in moved}
        checkpoint_data['chunks'] = [
            c for c in checkpoint_data['chunks'] if c.get('chunk_index') not in taken
        ] + moved
        for chunk in moved:
            self.checkpoint_manager.save_checkpoint(
                translation_id=self.translation_id,
                chunk_index=chunk['chunk_index'],
                original_text=chunk['original_text'],
                translated_text=chunk['translated_text'],
                chunk_data=chunk['chunk_data'],
                total_chunks=len(units),
            )

    def _open_raw_response_log(self, log_callback: Optional[Callable]):
        """Open the job's raw-response file next to the checkpoint database.

        Returns None (and logs why) when the file cannot be created, so a
        read-only data directory never stops a translation.
        """
        from src.persistence.raw_response_log import RawResponseLog

        db = getattr(self.checkpoint_manager, 'db', None)
        db_path = getattr(db, 'db_path', None)
        data_dir = Path(db_path).parent if db_path else Path("data")
        try:
            raw_log = RawResponseLog(data_dir, self.translation_id)
        except OSError as e:
            if log_callback:
                log_callback("raw_responses_unavailable",
                    f"Could not open the raw response log: {e}")
            return None
        if log_callback:
            log_callback("raw_responses_enabled",
                f"Raw LLM responses are saved to {raw_log.path}")
        return raw_log

    def __repr__(self) -> str:
        return (
            f"GenericTranslator("
            f"id={self.translation_id}, "
            f"adapter={self.adapter})"
        )
