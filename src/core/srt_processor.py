import re
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# One end of a cue's timing. Players accept more than the canonical
# "00:00:01,000", so the parser does too: "." for ",", a one-digit hour, no
# hour at all, no milliseconds.
_TIME = r'(?:(\d{1,3})\s*:\s*)?(\d{1,2})\s*:\s*(\d{1,2})(?:\s*[,.]\s*(\d{1,3}))?'
_TIMING_LINE_RE = re.compile(rf'^\s*{_TIME}\s*--?>\s*{_TIME}(?=\s|$)(.*)$')
# What may follow the timing: "X1:40 X2:600", "position:50%". Anything else on
# the line is the cue's text.
_CUE_SETTINGS_RE = re.compile(r'^(?:\s*\w+:\S+)*\s*$')

# The attribution lines reconstruct_srt() adds after the last cue.
_SIGNATURE_RE = re.compile(r'\n# Translated with [^\n]*\n# [^\n]*\s*\Z')


def _canonical_time(hours, minutes, seconds, millis) -> str:
    return f"{(hours or '0').zfill(2)}:{minutes.zfill(2)}:{seconds.zfill(2)},{(millis or '0').zfill(3)}"


class SRTProcessor:
    def __init__(self):
        # What the last parse_srt() could not read as a cue, for the log.
        self.parse_warnings: List[str] = []

    def parse_srt(self, content: str) -> List[Dict[str, str]]:
        """Read the cues of an SRT file.

        A cue starts at its timing line and runs to the next one, so a missing
        number, a missing blank line between two cues or a blank line inside a
        cue costs no text. Whatever does not belong to a cue is listed in
        ``parse_warnings``.
        """
        self.parse_warnings = []

        # A UTF-8 BOM read as text would glue U+FEFF to the first cue number.
        content = content.lstrip('\ufeff')
        content = content.replace('\r\n', '\n').replace('\r', '\n')
        lines = _SIGNATURE_RE.sub('\n', content).split('\n')

        timings = [(i, m) for i, m in enumerate(map(_TIMING_LINE_RE.match, lines)) if m]

        def number_line(line_index: int) -> Optional[int]:
            """Line of the cue number that goes with the timing on ``line_index``."""
            i = line_index - 1
            while i >= 0 and not lines[i].strip():
                i -= 1
            if i < 0 or not lines[i].strip().isdecimal():
                return None
            # Past a blank line, a number that ends a text is part of that text.
            if i < line_index - 1 and i > 0 and lines[i - 1].strip():
                return None
            return i

        def first_line(line_index: int) -> int:
            """First line of the cue whose timing is on ``line_index``."""
            number_at = number_line(line_index)
            return line_index if number_at is None else number_at

        subtitles: List[Dict[str, str]] = []
        header_end = first_line(timings[0][0]) if timings else len(lines)
        ignored = [line.strip() for line in lines[:header_end] if line.strip()]
        if ignored:
            self.parse_warnings.append(
                f"{len(ignored)} line(s) before the first subtitle are not part of any "
                f"subtitle and are left out, starting with: {ignored[0][:60]!r}")

        for position, (line_index, match) in enumerate(timings):
            number_at = number_line(line_index)
            if number_at is not None:
                number = lines[number_at].strip()
            else:
                number = str(int(subtitles[-1]['number']) + 1) if subtitles else '1'

            end = first_line(timings[position + 1][0]) if position + 1 < len(timings) else len(lines)
            text_lines = lines[line_index + 1:end]
            trailing = match.group(9)
            if not _CUE_SETTINGS_RE.match(trailing):
                text_lines.insert(0, trailing.strip())
            while text_lines and not text_lines[0].strip():
                text_lines.pop(0)
            text = '\n'.join(text_lines).rstrip()

            for line in text_lines:
                if '-->' in line:
                    self.parse_warnings.append(
                        f"Unreadable timing kept as text in subtitle {number}: {line.strip()[:60]!r}")

            subtitles.append({
                'number': number,
                'start_time': _canonical_time(*match.group(1, 2, 3, 4)),
                'end_time': _canonical_time(*match.group(5, 6, 7, 8)),
                'text': text,
                'original_text': text
            })

        logger.info(f"Parsed {len(subtitles)} subtitles from SRT file")
        return subtitles

    def extract_translatable_text(self, subtitles: List[Dict[str, str]]) -> List[Tuple[int, str]]:
        translatable = []

        for idx, subtitle in enumerate(subtitles):
            if subtitle['text'].strip():
                translatable.append((idx, subtitle['text']))

        return translatable

    def update_translated_subtitles(self, subtitles: List[Dict[str, str]],
                                    translations: Dict[int, str]) -> List[Dict[str, str]]:
        for idx, translation in translations.items():
            if 0 <= idx < len(subtitles):
                subtitles[idx]['text'] = translation

        return subtitles

    def reconstruct_srt(self, subtitles: List[Dict[str, str]]) -> str:
        from src.config import ATTRIBUTION_ENABLED, GENERATOR_NAME, GENERATOR_SOURCE

        srt_content = []

        for subtitle in subtitles:
            block = f"{subtitle['number']}\n"
            block += f"{subtitle['start_time']} --> {subtitle['end_time']}\n"
            block += f"{subtitle['text']}\n"

            srt_content.append(block)

        # Add signature as comment at the end if enabled
        if ATTRIBUTION_ENABLED:
            signature = f"\n# Translated with {GENERATOR_NAME}\n"
            signature += f"# {GENERATOR_SOURCE}\n"
            srt_content.append(signature)

        return '\n'.join(srt_content)

    def validate_srt(self, content: str) -> bool:
        return bool(self.parse_srt(content))

    def merge_multiline_subtitles(self, subtitles: List[Dict[str, str]],
                                  max_chars: int = 100) -> List[Dict[str, str]]:
        if not subtitles:
            return subtitles

        merged = []
        current = None

        for subtitle in subtitles:
            if current is None:
                current = subtitle.copy()
            elif (len(current['text']) + len(subtitle['text']) + 1 <= max_chars and
                  self._is_continuation(current['text'], subtitle['text'])):
                current['text'] += ' ' + subtitle['text']
                current['end_time'] = subtitle['end_time']
                if 'merged_numbers' not in current:
                    current['merged_numbers'] = [current['number']]
                current['merged_numbers'].append(subtitle['number'])
            else:
                merged.append(current)
                current = subtitle.copy()

        if current:
            merged.append(current)

        return merged

    def _is_continuation(self, text1: str, text2: str) -> bool:
        terminators = '.!?'

        if not text1 or not text2:
            return False

        ends_with_terminator = text1.rstrip()[-1] in terminators if text1.rstrip() else False
        starts_with_capital = text2.strip()[0].isupper() if text2.strip() else False
        starts_with_i = text2.strip().startswith('I ') or text2.strip() == 'I'

        return not ends_with_terminator and (not starts_with_capital or starts_with_i)

    def group_subtitles_for_translation(self, subtitles: List[Dict[str, str]],
                                        lines_per_block: int = 5,
                                        max_chars_per_block: int = 500) -> List[List[Dict[str, str]]]:
        if not subtitles:
            return []

        blocks = []
        current_block = []
        current_char_count = 0

        for i, subtitle in enumerate(subtitles):
            text = subtitle.get('text', '').strip()

            # A cue without text stays in the file, but there is nothing to send.
            if not text:
                continue

            text_length = len(text)

            would_exceed_lines = len(current_block) >= lines_per_block
            would_exceed_chars = current_char_count + text_length > max_chars_per_block

            if current_block and (would_exceed_lines or would_exceed_chars):
                blocks.append(current_block)
                current_block = []
                current_char_count = 0

            current_block.append(subtitle)
            current_char_count += text_length

        if current_block:
            blocks.append(current_block)

        logger.info(f"Grouped {len(subtitles)} subtitles into {len(blocks)} blocks")
        return blocks

    def extract_block_translations_with_remapping(
        self,
        translated_text: str,
        local_to_global: Dict[int, int]
    ) -> Dict[int, str]:
        """
        Extract translations from a block with LOCAL indices and remap to GLOBAL indices.

        This method expects the translated text to use local indices (0, 1, 2...)
        and remaps them to their original global indices using the provided mapping.

        Args:
            translated_text: Translated text with [N] markers using local indices (0, 1, 2...)
            local_to_global: Dictionary mapping local indices to global indices
                            e.g., {0: 458, 1: 459, 2: 460}

        Returns:
            Dictionary mapping GLOBAL indices to translated text

        Example:
            >>> # LLM returns: "[0]Hello\n[1]World"
            >>> # With mapping: {0: 458, 1: 459}
            >>> result = extract_block_translations_with_remapping(
            ...     "[0]Hello\n[1]World",
            ...     {0: 458, 1: 459}
            ... )
            >>> result
            {458: "Hello", 459: "World"}
        """
        translations = {}

        # Get expected local indices
        expected_local_indices = list(local_to_global.keys())

        preprocessed_text = self._fix_multiple_indices_on_same_line(translated_text, expected_local_indices)
        preprocessed_text = self._split_glued_markers(preprocessed_text, expected_local_indices)
        preprocessed_text = self._fix_missing_indices(preprocessed_text, expected_local_indices)

        lines = preprocessed_text.strip().split('\n')
        current_local_index = None
        current_text_lines = []

        for line in lines:
            index_match = re.match(r'^\[(\d+)\](.*)$', line)

            # "[1999]" is subtitle text: no cue of the block has that index
            if index_match and int(index_match.group(1)) in local_to_global:
                # Save previous subtitle if any
                if current_local_index is not None and current_text_lines:
                    # Map local index to global index
                    global_index = local_to_global.get(current_local_index)
                    if global_index is not None:
                        translations[global_index] = '\n'.join(current_text_lines).strip()

                # Start new subtitle with local index
                current_local_index = int(index_match.group(1))
                remaining_text = index_match.group(2).strip()

                if remaining_text:
                    current_text_lines = [remaining_text]
                else:
                    current_text_lines = []
            else:
                if current_local_index is not None:
                    current_text_lines.append(line)

        # Save last subtitle
        if current_local_index is not None and current_text_lines:
            global_index = local_to_global.get(current_local_index)
            if global_index is not None:
                translations[global_index] = '\n'.join(current_text_lines).strip()

        # An empty entry is a missing one: it must not blank the source cue.
        translations = {idx: text for idx, text in translations.items() if text}

        # Check for missing translations using global indices
        expected_global_indices = set(local_to_global.values())
        missing_global_indices = expected_global_indices - set(translations.keys())
        if missing_global_indices:
            logger.warning(f"Missing translations for global indices: {missing_global_indices}")

        return translations

    def _fix_multiple_indices_on_same_line(self, text: str, expected_indices: List[int]) -> str:
        if not expected_indices:
            return text
        pattern = r'(\S.*?)\s+(\[(?:' + '|'.join(map(str, expected_indices)) + r')\])'
        result = re.sub(pattern, r'\1\n\2', text)

        if result != text:
            logger.info(f"Fixed multiple indices on same line - separated indices onto new lines")

        return result

    @staticmethod
    def _split_glued_markers(text: str, expected_indices: List[int]) -> str:
        """Put each marker glued to the previous cue ("[0]Hello.[1]Bye.") on its own line.

        Only a marker that is missing at the start of a line and directly
        follows the one before it is moved: any other "[3]" is subtitle text.
        """
        def markers():
            return {int(n) for n in re.findall(r'^\[(\d+)\]', text, re.MULTILINE)}

        found = markers()
        ordered = sorted(expected_indices)
        if ordered and ordered[0] not in found:
            # Something glued before the very first marker: "<answer>[0]Hello."
            text = text.replace(f'[{ordered[0]}]', f'\n[{ordered[0]}]', 1)
            found = markers()
        for index in ordered:
            if index in found or index - 1 not in found:
                continue
            text, moved = re.subn(
                rf'^(\[{index - 1}\].*?)(\[{index}\])', r'\1\n\2', text,
                count=1, flags=re.MULTILINE | re.DOTALL)
            if moved:
                found.add(index)
        return text

    def _fix_missing_indices(self, text: str, expected_indices: List[int]) -> str:
        lines = text.strip().split('\n')

        present_indices = set()
        for line in lines:
            match = re.match(r'^\[(\d+)\]', line)
            if match:
                present_indices.add(int(match.group(1)))

        missing_indices = set(expected_indices) - present_indices

        if missing_indices:
            logger.warning(f"LLM forgot to include indices: {sorted(missing_indices)}")

        return text
