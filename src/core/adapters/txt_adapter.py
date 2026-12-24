"""
TXT format adapter for the generic translation system.

This adapter handles plain text files by:
1. Reading the entire file into memory
2. Splitting it into token-based chunks
3. Storing translated chunks in memory
4. Reconstructing the output by joining chunks
"""

from typing import List, Dict, Any, Optional

from src.core.chunking.reassembly import join_translated_chunks
from src.utils.text_decoding import read_text_file

from .format_adapter import FormatAdapter
from .translation_unit import TranslationUnit


class TxtAdapter(FormatAdapter):
    """
    Adapter for plain text (.txt) files.

    Uses token-based chunking to split large text files into manageable units
    while preserving context between chunks for translation coherence.
    """

    def __init__(self, input_file_path: str, output_file_path: str, config: Dict[str, Any]):
        """
        Initialize the TXT adapter.

        Args:
            input_file_path: Path to input .txt file
            output_file_path: Path to output translated .txt file
            config: Configuration dict with optional keys:
                - max_tokens_per_chunk: Maximum tokens per chunk (default: from config)
                - soft_limit_ratio: Soft limit for chunk splitting (default: from config)
        """
        super().__init__(input_file_path, output_file_path, config)
        self.text: str = ""
        self.chunks: List[Dict[str, str]] = []
        self.translated_chunks: List[Optional[str]] = []

    async def prepare_for_translation(self) -> bool:
        """
        Read the text file and split it into chunks.

        Returns:
            True if file was successfully read and chunked
        """
        try:
            # Read the entire file
            self.warnings = []
            self.text = read_text_file(self.input_file_path, warnings=self.warnings,
                                       encoding=self.config.get('source_encoding'))

            # Split into chunks using token chunker
            from src.core.text_processor import split_text_into_chunks

            self.chunks = split_text_into_chunks(
                text=self.text,
                max_tokens_per_chunk=self.config.get('max_tokens_per_chunk'),
                soft_limit_ratio=self.config.get('soft_limit_ratio')
            )

            # Initialize translation storage (None = not yet translated)
            self.translated_chunks = [None] * len(self.chunks)

            return True

        except Exception as e:
            raise RuntimeError(f"Could not read or split the text file: {e}") from e

    def get_translation_units(self) -> List[TranslationUnit]:
        """
        Convert chunks into translation units.

        Returns:
            List of TranslationUnit objects, one per chunk
        """
        units = []

        for i, chunk in enumerate(self.chunks):
            unit = TranslationUnit(
                unit_id=f"chunk_{i}",
                content=chunk['main_content'],
                context_before=chunk.get('context_before', ''),
                context_after=chunk.get('context_after', ''),
                metadata={
                    'chunk_index': i,
                    'total_chunks': len(self.chunks)
                }
            )
            units.append(unit)

        return units

    def validate_unit_translation(
        self,
        unit_id: str,
        translated_content: str
    ) -> Optional[str]:
        """
        Flag a translation that is far shorter than its source.

        A model handed a long chunk can stop early or skip whole passages
        while still returning a well-formed answer. Without this check the
        unit would be saved as complete and the gap would only show up when
        someone reads the book.

        Returns:
            None when the length is plausible, otherwise a feedback message.
        """
        import src.config as cfg
        from src.core.chunking.token_chunker import count_tokens

        min_ratio = cfg.MIN_TRANSLATION_LENGTH_RATIO
        if min_ratio <= 0:
            return None

        try:
            chunk_index = int(unit_id.split('_')[1])
            source = self.chunks[chunk_index]['main_content']
        except (IndexError, ValueError, KeyError):
            return None

        source_tokens = count_tokens(source)
        if source_tokens < cfg.MIN_TOKENS_FOR_LENGTH_CHECK:
            return None

        translated_tokens = count_tokens(translated_content)
        if translated_tokens < source_tokens * min_ratio:
            return (
                f"the translation has {translated_tokens} tokens for "
                f"{source_tokens} source tokens, so part of the text was "
                f"probably skipped"
            )
        return None

    async def save_unit_translation(
        self,
        unit_id: str,
        translated_content: str
    ) -> bool:
        """
        Save a translated chunk to memory.

        Args:
            unit_id: Unit identifier (format: "chunk_{index}")
            translated_content: The translated text

        Returns:
            True if save was successful
        """
        try:
            # Extract chunk index from unit_id
            chunk_index = int(unit_id.split('_')[1])

            if 0 <= chunk_index < len(self.translated_chunks):
                self.translated_chunks[chunk_index] = translated_content
                return True
            return False

        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    async def reconstruct_output(self, bilingual: bool = False) -> bytes:
        """
        Reconstruct the complete translated text file.

        If a chunk wasn't translated, uses the original text as fallback.

        Args:
            bilingual: If True, interleave original and translated content
                      with visual separators for language learning.

        Returns:
            Complete translated file as bytes
        """
        if not bilingual:
            # Standard format: join on the separator each chunk was split on, so
            # paragraph breaks survive the chunk seams and a sentence-level split
            # inside a paragraph does not become a new paragraph.
            final_text = join_translated_chunks(
                self.translated_chunks,
                self.chunks,
                fallbacks=[c['main_content'] for c in self.chunks]
            )
            return final_text.encode('utf-8')

        text_chunks = []
        separator = "─" * 40

        for i, translated_chunk in enumerate(self.translated_chunks):
            original = self.chunks[i]['main_content'].strip()
            translated = translated_chunk.strip() if translated_chunk else original

            # Bilingual format: original, blank line, translation, separator
            block = f"{original}\n\n{translated}\n\n{separator}"
            text_chunks.append(block)

        final_text = "\n\n".join(text_chunks)

        # Remove trailing separator in bilingual mode
        if final_text.endswith(separator):
            final_text = final_text[:-len(separator)].rstrip()

        return final_text.encode('utf-8')

    async def resume_from_checkpoint(
        self,
        checkpoint_data: Dict[str, Any]
    ) -> int:
        """
        Restore translated chunks from checkpoint data.

        Args:
            checkpoint_data: Checkpoint data containing 'chunks' list

        Returns:
            Index of the first unit that needs translation (resume point)
        """
        try:
            chunks_data = checkpoint_data.get('chunks', [])

            # Restore each completed chunk
            for chunk_data in chunks_data:
                if chunk_data.get('status') == 'completed':
                    metadata = chunk_data.get('chunk_data', {})
                    chunk_index = metadata.get('chunk_index')
                    translated_text = chunk_data.get('translated_text')

                    if chunk_index is not None and translated_text is not None:
                        if 0 <= chunk_index < len(self.translated_chunks):
                            # Only restore onto the same source text: after a
                            # re-chunking the index may point at another chunk.
                            stored_source = chunk_data.get('original_text')
                            if (stored_source is not None
                                    and stored_source != self.chunks[chunk_index]['main_content']):
                                continue
                            self.translated_chunks[chunk_index] = translated_text

            # Return resume index
            return checkpoint_data.get('resume_from_index', 0)

        except Exception as e:
            raise RuntimeError(f"Could not restore the text checkpoint: {e}") from e

    async def cleanup(self):
        """
        Clean up resources.

        For TXT adapter, there are no temporary resources to clean up.
        """
        # No cleanup needed for TXT files (everything is in memory)
        pass

    @property
    def format_name(self) -> str:
        """
        Get the format identifier.

        Returns:
            "txt"
        """
        return "txt"

    def __repr__(self) -> str:
        return (
            f"TxtAdapter("
            f"input={self.input_file_path.name}, "
            f"output={self.output_file_path.name}, "
            f"chunks={len(self.chunks)})"
        )
