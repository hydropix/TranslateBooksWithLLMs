"""
Reassembly helpers shared by every format that translates in chunks.

The chunker records, on every chunk, the separator that re-attaches it to the
previous chunk (`join_with`). Joining on that separator restores the source
paragraph structure without inventing a paragraph break in the middle of a
paragraph that was split at sentence level.
"""

import re
from typing import Any, Iterable, Mapping, Optional, Sequence

DEFAULT_JOINER = "\n\n"

_SENTENCE_PUNCTUATION = frozenset(".,;:!?…\"'”’»)")
_OPENERS = frozenset("\"'“‘«(¿¡")
# Scripts written without a space between sentences: kana, CJK ideographs and
# full-width forms.
_UNSPACED_SCRIPT_RE = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")


def join_inline(parts: Iterable[str]) -> str:
    """Concatenate the translations of consecutive cuts of one running text.

    Chunks carry their own edge whitespace, so this is a plain concatenation,
    except where the source had none to carry: Chinese or Japanese sentences
    follow each other directly, and their English translations would come out as
    "the end.Next".
    """
    out = ""
    pieces = []
    for part in parts:
        if not part:
            continue
        if (out and out[-1] in _SENTENCE_PUNCTUATION
                and (part[0].isalnum() or part[0] in _OPENERS)
                and not _UNSPACED_SCRIPT_RE.match(part)):
            pieces.append(" ")
        pieces.append(part)
        out = part
    return "".join(pieces)


def join_pieces(parts: Iterable[str]) -> str:
    """Join the trimmed translations of the pieces of one paragraph.

    With a space, or with nothing between two pieces of Chinese or Japanese.
    """
    result = ""
    for part in parts:
        unspaced = (_UNSPACED_SCRIPT_RE.match(part)
                    and (_UNSPACED_SCRIPT_RE.match(result[-1:]) or result[-1:] in "”’"))
        result += part if not result or unspaced else " " + part
    return result


def join_translated_chunks(
    parts: Sequence[Optional[str]],
    chunks: Sequence[Mapping[str, Any]],
    fallbacks: Optional[Sequence[str]] = None,
) -> str:
    """Join per-chunk output back into a single document.

    Args:
        parts: Per-chunk output text. A falsy entry falls back to `fallbacks`
            at the same index, then to an empty string.
        chunks: The chunk dictionaries the parts came from. Each one may carry
            a `join_with` key holding the separator that re-attaches it to the
            previous chunk.
        fallbacks: Optional per-chunk replacement text used when `parts[i]` is
            falsy (typically the untranslated source content).

    Returns:
        The joined text. A missing or out-of-range `join_with` falls back to
        DEFAULT_JOINER, so chunk dictionaries produced by older checkpoints or
        by any other producer keep working. An empty one means the source had
        nothing between the two chunks (see join_inline).
    """
    pieces = []
    previous = ""

    for i, part in enumerate(parts):
        fallback = fallbacks[i] if fallbacks is not None and i < len(fallbacks) else ""
        text = (part or fallback or "").strip()

        if i > 0:
            joiner = chunks[i].get("join_with") if i < len(chunks) else None
            if joiner == "":
                pieces.append(join_inline([previous, text])[len(previous):])
                previous = text
                continue
            pieces.append(DEFAULT_JOINER if joiner is None else joiner)

        pieces.append(text)
        previous = text

    return "".join(pieces)
