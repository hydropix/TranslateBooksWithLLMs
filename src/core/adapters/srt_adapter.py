"""
SRT Adapter for the generic translation system.
Handles SRT subtitle file format with local index renumbering.
"""

from typing import List, Dict, Any, Optional

from src.utils.text_decoding import read_text_file

from .format_adapter import FormatAdapter
from .translation_unit import TranslationUnit


class SrtAdapter(FormatAdapter):
    """Adapter for SRT (subtitle) files."""

    def __init__(self, input_file_path: str, output_file_path: str, config: Dict[str, Any]):
        super().__init__(input_file_path, output_file_path, config)
        self.subtitles: List[Dict] = []
        self.blocks: List[List[Dict]] = []
        self.translations: Dict[int, str] = {}  # global_index -> translated_text
        self.processor = None
        # global index of each subtitle, keyed by object identity, so block ->
        # global lookups are O(1) instead of list.index() (O(n) per subtitle).
        self._global_of: Dict[int, int] = {}
        # Built-once cache of translation units; save_unit_translation reuses it
        # instead of rebuilding every block on each save.
        self._units: Optional[List[TranslationUnit]] = None

    async def prepare_for_translation(self) -> bool:
        """Parse SRT file and group subtitles into blocks."""
        try:
            # Import here to avoid circular dependency
            from src.core.srt_processor import SRTProcessor
            self.processor = SRTProcessor()

            # Read and parse SRT
            warnings: List[str] = []
            content = read_text_file(self.input_file_path, warnings=warnings,
                                     encoding=self.config.get('source_encoding'))

            self.subtitles = self.processor.parse_srt(content)
            self.warnings = warnings + list(self.processor.parse_warnings)

            if not self.subtitles:
                return False

            # Group subtitles into blocks for translation. Default falls
            # back to SRT_LINES_PER_BLOCK so the env-configured value
            # (shared with refine) is respected when no per-job override
            # is passed in.
            from src.config import SRT_LINES_PER_BLOCK
            # Fixed-count grouping (no char cap), matches refine semantics.
            lines_per_block = self.config.get('lines_per_block') or SRT_LINES_PER_BLOCK
            self.blocks = self.processor.group_subtitles_for_translation(
                self.subtitles,
                lines_per_block=lines_per_block,
                max_chars_per_block=10 ** 12,
            )

            # Identity-keyed global index map (blocks hold references to the
            # same subtitle dicts), and invalidate any cached units.
            self._global_of = {id(s): i for i, s in enumerate(self.subtitles)}
            self._units = None

            return True

        except Exception as e:
            # Surface the cause instead of a bare "failed to prepare".
            raise RuntimeError(f"Could not read or parse the SRT file: {e}") from e

    def get_translation_units(self) -> List[TranslationUnit]:
        """Create translation units from subtitle blocks (cached after first build)."""
        if self._units is not None:
            return self._units

        units = []

        for block_idx, block in enumerate(self.blocks):
            # Build block text with local indices
            block_text_lines = []
            local_to_global = {}

            for local_idx, subtitle in enumerate(block):
                # Global index of this subtitle (O(1) identity lookup)
                global_idx = self._global_of[id(subtitle)]
                local_to_global[local_idx] = global_idx
                block_text_lines.append(f"[{local_idx}]{subtitle['text']}")

            block_text = '\n'.join(block_text_lines)

            # Context from adjacent blocks
            context_before = ""
            context_after = ""

            if block_idx > 0:
                prev_block = self.blocks[block_idx - 1]
                context_before = prev_block[-1]['text']

            if block_idx < len(self.blocks) - 1:
                next_block = self.blocks[block_idx + 1]
                context_after = next_block[0]['text']

            unit = TranslationUnit(
                unit_id=f"block_{block_idx}",
                content=block_text,
                context_before=context_before,
                context_after=context_after,
                metadata={
                    'block_index': block_idx,
                    'local_to_global': local_to_global,
                    'block_subtitles': [self._global_of[id(s)] for s in block]
                }
            )
            units.append(unit)

        self._units = units
        return units

    def validate_unit_translation(self, unit_id: str, translated_content: str) -> Optional[str]:
        """Check that every cue got its own translation out of the answer.

        The answer is read exactly as save_unit_translation will read it, so a
        marker that is there but empty, or glued inside another cue, counts as
        missing. Cues without a letter or digit ("♪", "...") are not required.
        Returns a feedback message listing the missing markers, or None.
        """
        try:
            block_idx = int(unit_id.split('_')[1])
            unit = self.get_translation_units()[block_idx]
        except (IndexError, ValueError):
            return None

        local_to_global = unit.metadata['local_to_global']
        extracted = self.processor.extract_block_translations_with_remapping(
            translated_content, local_to_global
        )
        missing = sorted(
            local_idx for local_idx, global_idx in local_to_global.items()
            if any(ch.isalnum() for ch in self.subtitles[global_idx].get('text', ''))
            and not extracted.get(global_idx, '').strip()
        )
        if missing:
            markers = ', '.join(f'[{n}]' for n in missing)
            return f"missing subtitle index markers: {markers}"
        return None

    def get_validation_retry_instructions(self, feedback: str) -> str:
        """Reinforce the [N] marker contract on retry."""
        return (
            f"CRITICAL: Your previous response was structurally "
            f"incomplete ({feedback}). You MUST reproduce every "
            f"[N] index marker from the input exactly once, in "
            f"order, each followed by its translation. Do NOT "
            f"merge, drop or renumber markers."
        )

    async def save_unit_translation(self, unit_id: str, translated_content: str) -> bool:
        """Extract translations from block and store by global index."""
        try:
            # Extract block index from unit_id
            block_idx = int(unit_id.split('_')[1])
            units = self.get_translation_units()

            if block_idx >= len(units):
                return False

            unit = units[block_idx]

            # Extract translations using remapping
            local_to_global = unit.metadata['local_to_global']
            block_translations = self.processor.extract_block_translations_with_remapping(
                translated_content,
                local_to_global
            )

            # Store translations by global index
            self.translations.update(block_translations)

            return True

        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    async def reconstruct_output(self, bilingual: bool = False) -> bytes:
        """
        Reconstruct SRT file with translations.

        Args:
            bilingual: If True, include both original and translated text
                      in each subtitle entry (original on first line,
                      translation on second line).

        Returns:
            Complete SRT file as bytes
        """
        try:
            if bilingual:
                # Bilingual mode: keep original and add translation below
                srt_content = self._reconstruct_bilingual_srt()
            else:
                # Standard mode: replace text with translation
                updated_subtitles = self.processor.update_translated_subtitles(
                    self.subtitles,
                    self.translations
                )
                srt_content = self.processor.reconstruct_srt(updated_subtitles)

            return srt_content.encode('utf-8')

        except Exception as e:
            # Never hand back the untranslated source as if it were the
            # output: the caller fails the job and logs this.
            raise RuntimeError(f"Could not rebuild the translated SRT: {e}") from e

    def _reconstruct_bilingual_srt(self) -> str:
        """
        Reconstruct SRT with bilingual format (original + translation).

        Format:
            1
            00:00:01,000 --> 00:00:04,000
            Hello, how are you?
            Bonjour, comment allez-vous ?
        """
        from src.config import ATTRIBUTION_ENABLED, GENERATOR_NAME, GENERATOR_SOURCE

        srt_blocks = []

        for idx, subtitle in enumerate(self.subtitles):
            original_text = subtitle.get('original_text', subtitle['text'])
            translated_text = self.translations.get(idx, original_text)

            block = f"{subtitle['number']}\n"
            block += f"{subtitle['start_time']} --> {subtitle['end_time']}\n"
            block += f"{original_text}\n"
            block += f"{translated_text}\n"

            srt_blocks.append(block)

        # Add signature as comment at the end if enabled
        if ATTRIBUTION_ENABLED:
            signature = f"\n# Translated with {GENERATOR_NAME} (Bilingual)\n"
            signature += f"# {GENERATOR_SOURCE}\n"
            srt_blocks.append(signature)

        return '\n'.join(srt_blocks)

    async def resume_from_checkpoint(self, checkpoint_data: Dict[str, Any]) -> int:
        """Restore translations from checkpoint."""
        try:
            units = self.get_translation_units()

            # Restore translations from completed chunks
            for chunk_data in checkpoint_data.get('chunks', []):
                if chunk_data.get('status') == 'completed':
                    metadata = chunk_data.get('chunk_data', {})
                    translated_text = chunk_data.get('translated_text', '')

                    stored_source = chunk_data.get('original_text')
                    index = chunk_data.get('chunk_index', metadata.get('block_index', -1))
                    if stored_source is not None and 0 <= index < len(units):
                        # Only restore onto the same source block, at the cue
                        # positions of this parse: an older version may have
                        # read fewer cues from the file.
                        if units[index].content != stored_source:
                            continue
                        metadata = units[index].metadata

                    if 'local_to_global' in metadata and translated_text:
                        # Extract translations from stored text
                        # Convert JSON string keys back to integers
                        local_to_global_raw = metadata['local_to_global']
                        local_to_global = {
                            int(k): v for k, v in local_to_global_raw.items()
                        }

                        block_translations = self.processor.extract_block_translations_with_remapping(
                            translated_text,
                            local_to_global
                        )
                        self.translations.update(block_translations)

            return checkpoint_data.get('resume_from_index', 0)

        except Exception as e:
            # A half-restored checkpoint would write source text for units the
            # job counts as translated: fail visibly instead.
            raise RuntimeError(f"Could not restore the SRT checkpoint: {e}") from e

    async def cleanup(self):
        """No cleanup needed for SRT files."""
        pass

    @property
    def format_name(self) -> str:
        """Format identifier."""
        return "srt"
