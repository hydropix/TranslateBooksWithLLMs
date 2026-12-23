"""
Translation extraction from LLM responses.

This module provides utilities for extracting translations from LLM responses,
handling various response formats including thinking blocks.
"""

import logging
import re
from collections import Counter
from typing import List, Optional

logger = logging.getLogger(__name__)

# Reasoning tag names some models emit around their chain of thought.
_THINKING_TAG_NAMES = ("think", "thinking", "reasoning")
_THINKING_NAMES_RE = "|".join(_THINKING_TAG_NAMES)

_COMPLETE_THINKING_BLOCK = re.compile(
    rf"<({_THINKING_NAMES_RE})>.*?</\1>", re.DOTALL | re.IGNORECASE
)
_THINKING_OPEN = re.compile(rf"<(?:{_THINKING_NAMES_RE})>", re.IGNORECASE)
_THINKING_CLOSE = re.compile(rf"</(?:{_THINKING_NAMES_RE})>", re.IGNORECASE)

# Reasoning formats of other model families, as (opening, closing) patterns.
# These markers are closer to what a book may contain ("[THINK]" on a sign,
# <thought> in a novel), so they count only where a model puts its reasoning:
# at the very start of the response or of the answer block.
_OTHER_REASONING = (
    (r"<(?i:thoughts?)>", r"</(?i:thoughts?)>"),
    (r"<seed:think>", r"</seed:think>"),
    (r"\[THINK\]", r"\[/THINK\]"),                      # Mistral
    (r"◁think▷", r"◁/think▷"),                            # Kimi
    (r"<\|channel>thought\b", r"<channel\|>"),          # Gemma
    (r"(?:<\|start\|>assistant)?<\|channel\|>(?:analysis|commentary)\b[^<]*<\|message\|>",
     r"(?:<\|end\|>|(?=<\|start\|>|<\|channel\|>))"),  # Harmony (gpt-oss)
)
_OTHER_OPEN = "|".join(opening for opening, _ in _OTHER_REASONING)
_OTHER_BLOCK = "|".join(f"{opening}.*?{closing}" for opening, closing in _OTHER_REASONING)
_OTHER_MARKER = re.compile("|".join(
    [_OTHER_OPEN] + [closing for _, closing in _OTHER_REASONING[:-1]]))
_LEADING_OTHER_BLOCKS = re.compile(rf"\s*(?:(?:{_OTHER_BLOCK})\s*)+", re.DOTALL)
_LEADING_OTHER_OPEN = re.compile(rf"\s*(?:{_OTHER_OPEN})")
# The part of the Harmony format that wraps the answer itself.
_HARMONY_FINAL = re.compile(
    r"\s*(?:<\|start\|>assistant)?<\|channel\|>final\b[^<]*<\|message\|>")
_HARMONY_END = re.compile(r"\s*<\|(?:return|end)\|>\s*$")
_ANY_CLOSING_TAG = re.compile(r"</[^<>\n]{1,40}>|\[/[^\[\]\n]{1,40}\]")

# Two blocks sharing this much of their text are two versions of one answer.
SAME_ANSWER_MIN_OVERLAP = 0.5
# A block this close to the whole source is the source repeated before the answer.
SOURCE_ECHO_MIN_OVERLAP = 0.8

# Placeholder contents of the example blocks embedded in the prompts
# (src/prompts/prompts.py). When a model echoes the prompt, these blocks
# appear in the response next to the real translation and must never win.
_PROMPT_EXAMPLE_CONTENTS = frozenset({
    "text...",
    "your translation here",
    "your translated text here",
    "your refined text here",
})


def contains_thinking_tag(text: str) -> bool:
    """True when ``text`` holds a literal reasoning tag (``<think>`` ...)."""
    return bool(_THINKING_OPEN.search(text or "") or _THINKING_CLOSE.search(text or ""))


def may_hold_other_reasoning_marker(source: str) -> bool:
    """True when a reasoning marker in the answer may come from the book.

    Either the source has such a marker, or it has a tagged passage whose name
    the model may have translated (``<pensée>`` to ``<thought>``).
    """
    return bool(_OTHER_MARKER.search(source or "") or _ANY_CLOSING_TAG.search(source or ""))


def text_overlap(text: str, reference: str) -> float:
    """Share of ``text`` found in ``reference``, 0.0 to 1.0.

    Compares sequences of four characters, which works the same with and
    without spaces between words (Chinese, Japanese, Thai).
    """
    def grams(value: str) -> Counter:
        value = " ".join(value.split()).casefold()
        return Counter(value[i:i + 4] for i in range(max(1, len(value) - 3)))

    wanted = grams(text)
    return sum((wanted & grams(reference)).values()) / sum(wanted.values())


class TranslationExtractor:
    """
    Extracts translation text from LLM responses.

    Handles:
        - Extraction between custom tags (e.g., <Translated>...</Translated>)
        - Removal of <think>, <thinking> and <reasoning> blocks, including
          unclosed ones and orphan closing tags
        - Removal of the reasoning formats of other models (<thought>,
          [THINK], channels) at the start of the response or of the answer
        - Responses with several tagged blocks (e.g. the model echoed the
          prompt's example blocks): the last real block wins and the
          returned text never contains a literal tag
        - Malformed closing tags (fuzzy match on the tag prefix)

    Example:
        >>> extractor = TranslationExtractor("<Translated>", "</Translated>")
        >>> response = "<think>reasoning</think><Translated>Hello</Translated>"
        >>> extractor.extract(response)
        'Hello'
    """

    def __init__(self, tag_in: str, tag_out: str):
        """
        Initialize the extractor with custom tags.

        Args:
            tag_in: Opening tag (e.g., "<Translated>")
            tag_out: Closing tag (e.g., "</Translated>")
        """
        self._tag_in = tag_in
        self._tag_out = tag_out
        self._block_start_reasoning = re.compile(
            rf"({re.escape(tag_in)}\s*)(?:(?:{_OTHER_BLOCK})\s*)+", re.DOTALL)
        # The opening tag quoted in the middle of a sentence ("I kept the
        # <TRANSLATION> tags"): words before it on its line, and after it a
        # lowercase word or punctuation. A block that starts looks different.
        self._tag_mention = re.compile(
            rf"(?<=[^\W\d_])[ \t]*[ \t`'\"“«(]{re.escape(tag_in)}(?=[ \t]?[`'\"”».,;)…]|[ \t]+[a-z])")

    def extract(self, response: str, keep_thinking_text: bool = False) -> Optional[str]:
        """
        Extract the translation from a raw LLM response.

        Reasoning blocks are removed first, so translation tags quoted inside
        a model's chain of thought are ignored. When the response holds more
        than one complete block, the last block whose content is not one of
        the prompt's example placeholders is returned: models that echo the
        prompt reproduce its example blocks before the real answer.

        Args:
            response: Raw LLM response text
            keep_thinking_text: The source text itself holds a reasoning tag
                (a book about AI): inside a translation block it is content,
                so only the reasoning outside the blocks is removed.

        Returns:
            Extracted translation, or None if extraction fails
        """
        if not response:
            return None

        response = self._clean(response, keep_thinking_text)
        blocks = self._find_blocks(response)
        if blocks:
            if len(blocks) > 1:
                logger.debug("Response contains %d translation blocks; using the last real one",
                             len(blocks))
            return self._pick_block(blocks)

        # FUZZY FALLBACK: opening tag present but closing tag is malformed.
        # Some models (e.g. Gemini without thinking) write </TRANATION>
        # instead of </TRANSLATION>.
        fuzzy_match = self._find_malformed_close(response)
        if fuzzy_match:
            content = response[:fuzzy_match.start()]
            content = content[content.rfind(self._tag_in) + len(self._tag_in):]
            logger.warning("Fuzzy tag match: closing tag %r was malformed", fuzzy_match.group())
            return content.strip()

        return None

    def _find_malformed_close(self, text: str) -> Optional[re.Match]:
        """The first malformed closing tag after an opening one, if any."""
        start = text.find(self._tag_in)
        name = re.match(r'</(\w+)>', self._tag_out)
        if start < 0 or name is None:
            return None
        fuzzy_close = re.compile(rf'</\w*{re.escape(name.group(1)[:3])}\w*>')
        return fuzzy_close.search(text, start + len(self._tag_in))

    def _clean(self, response: str, keep_thinking_text: bool = False) -> str:
        """The response without its reasoning and its code fence."""
        response = (response or "").strip()
        response = self._remove_other_reasoning(response, keep_thinking_text)
        if keep_thinking_text:
            response = self._remove_outer_think_blocks(response)
        else:
            response = self._remove_think_blocks(response)
        # Some providers (e.g. Gemini) wrap the whole answer in ``` fences
        response = self._remove_markdown_code_blocks(response).strip()
        return self._remove_tag_mentions(response)

    def _remove_other_reasoning(self, response: str, keep_thinking_text: bool) -> str:
        """Remove the reasoning written in the formats of ``_OTHER_REASONING``.

        With ``keep_thinking_text`` only what precedes a translation block is
        removed: an untagged text may be the book's own.
        """
        rest = response
        leading = _LEADING_OTHER_BLOCKS.match(rest)
        if leading:
            rest = rest[leading.end():]
        elif _LEADING_OTHER_OPEN.match(rest):
            # Never closed: it runs up to the last opening translation tag.
            last_tag_in = rest.rfind(self._tag_in)
            rest = rest[last_tag_in:] if last_tag_in >= 0 else ""
        elif not keep_thinking_text:
            rest = self._remove_orphan_reasoning(rest)
        final = _HARMONY_FINAL.match(rest)
        if final:
            rest = _HARMONY_END.sub("", rest[final.end():])
        if keep_thinking_text:
            return rest if self._tag_in in rest else response
        return self._block_start_reasoning.sub(r"\1", rest)

    def _remove_orphan_reasoning(self, response: str) -> str:
        """Drop the text before a closing marker whose opening one was lost."""
        for opening, closing in _OTHER_REASONING[:-1]:
            close = re.search(closing, response)
            if close and not re.search(opening, response) \
                    and self._tag_in not in response[:close.start()]:
                return response[close.end():].lstrip()
        return response

    def _remove_tag_mentions(self, text: str) -> str:
        """Remove the opening tags quoted in a note after a complete block.

        Such a tag is not a second answer. Text that could be one is kept, so
        an answer really cut off or split in parts is still seen as such.
        """
        opening = text.find(self._tag_in)
        close = text.find(self._tag_out, opening) if opening >= 0 else -1
        if close < 0:
            return text
        end = close + len(self._tag_out)
        return text[:end] + self._tag_mention.sub(" ", text[end:])

    def holds_other_reasoning(self, response: str) -> bool:
        """True when ``response`` has a marker of ``_OTHER_REASONING`` where
        :meth:`extract` would read it as reasoning."""
        response = response or ""
        return bool(_LEADING_OTHER_OPEN.match(response)
                    or self._block_start_reasoning.search(response)
                    or self._remove_orphan_reasoning(response) != response)

    def strip_reasoning(self, response: str) -> str:
        """The response without its reasoning blocks; "" when it is only that."""
        return self._clean(response)

    def lost_blocks(self, response: str, source: str,
                    keep_thinking_text: bool = False) -> int:
        """How many answer blocks ``extract`` drops without a replacement.

        Several blocks are fine when the last one is a new version of the
        others (a draft, then its correction), or when the others repeat the
        source or the prompt's examples. Otherwise the model cut its answer in
        parts, and keeping the last one loses the rest.
        """
        blocks = [block for block in self._find_blocks(self._clean(response, keep_thinking_text))
                  if block and block.lower() not in _PROMPT_EXAMPLE_CONTENTS]
        if len(blocks) < 2:
            return 0
        last = blocks[-1]
        return sum(
            1 for block in blocks[:-1]
            if text_overlap(block, last) < SAME_ANSWER_MIN_OVERLAP
            and not (source.strip() and text_overlap(source, block) >= SOURCE_ECHO_MIN_OVERLAP)
        )

    def is_cut_off(self, response: str, keep_thinking_text: bool = False) -> bool:
        """True when the answer stops inside its reasoning or its last block."""
        text = self._clean(response, keep_thinking_text)
        if not text:
            return bool((response or "").strip())
        tail = text[text.rfind(self._tag_out) + 1:]
        return self._tag_in in tail and self._find_malformed_close(tail) is None

    def _find_blocks(self, text: str) -> List[str]:
        """Return the content of every complete tag_in ... tag_out block.

        Each block runs from the opening tag nearest to its closing tag, so
        an unbalanced opening tag earlier in the text can never leak into a
        block's content.
        """
        blocks = []
        cursor = 0
        while True:
            close = text.find(self._tag_out, cursor)
            if close < 0:
                break
            segment = text[cursor:close]
            open_idx = segment.rfind(self._tag_in)
            if open_idx >= 0:
                blocks.append(segment[open_idx + len(self._tag_in):].strip())
            cursor = close + len(self._tag_out)
        return blocks

    def _has_block(self, text: str) -> bool:
        return bool(self._find_blocks(text))

    @staticmethod
    def _pick_block(blocks: List[str]) -> str:
        """Pick the last block that is not a prompt example placeholder."""
        for content in reversed(blocks):
            if content and content.lower() not in _PROMPT_EXAMPLE_CONTENTS:
                return content
        return blocks[-1]

    def _remove_markdown_code_blocks(self, response: str) -> str:
        """
        Remove markdown code block wrappers from response.

        Some providers (notably Gemini) may wrap responses in markdown code blocks
        like ```xml\\n...\\n``` which prevents tag extraction.
        """
        match = re.match(r'^```\w*\s*\n(.*?)\n```\s*$', response, re.DOTALL)
        if match:
            return match.group(1)
        return response

    def _remove_outer_think_blocks(self, response: str) -> str:
        """Remove the reasoning outside the translation blocks only."""
        kept = []
        cursor = 0
        while cursor < len(response):
            tag = response.find(self._tag_in, cursor)
            opening = _THINKING_OPEN.search(response, cursor)
            if opening and (tag < 0 or opening.start() < tag):
                kept.append(response[cursor:opening.start()])
                block = _COMPLETE_THINKING_BLOCK.match(response, opening.start())
                if block is None:  # never closed: it runs up to the last block
                    cursor = max(tag, response.rfind(self._tag_in)) if tag >= 0 else len(response)
                else:
                    cursor = block.end()
                continue
            close = response.find(self._tag_out, tag) if tag >= 0 else -1
            end = close + len(self._tag_out) if close >= 0 else len(response)
            kept.append(response[cursor:end])
            cursor = end
        return ''.join(kept)

    def _remove_think_blocks(self, response: str) -> str:
        """
        Remove reasoning blocks (<think>, <thinking>, <reasoning>) from response.

        These blocks contain the model's internal reasoning; translation tags
        inside them must never be extracted.

        Handles:
            - Complete blocks
            - Orphan closing tags (the opening tag was truncated, e.g. by
              Ollama), including reasoning that itself quotes the closing tag
            - Unclosed opening tags (reasoning that never ended)
        """
        response = _COMPLETE_THINKING_BLOCK.sub('', response)

        # Orphan closing tags: everything before them is reasoning. Prefer the
        # last closing tag that is followed by a complete translation block
        # (reasoning may quote the closing tag). Without such a block, keep
        # the legacy rule: strip only if the prefix holds no opening
        # translation tag, so a truncated answer stays inspectable (#170).
        closes = list(_THINKING_CLOSE.finditer(response))
        if closes:
            for match in reversed(closes):
                if self._has_block(response[match.end():]):
                    return response[match.end():].lstrip()
            first = closes[0]
            if self._tag_in.lower() not in response[:first.end()].lower():
                response = response[first.end():].lstrip()

        # Unclosed opening tag: the reasoning runs up to the last opening
        # translation tag after it (if any), else to the end of the text.
        opening = _THINKING_OPEN.search(response)
        if opening:
            last_tag_in = response.rfind(self._tag_in)
            if last_tag_in > opening.start():
                response = response[:opening.start()] + response[last_tag_in:]
            else:
                response = response[:opening.start()]

        return response
