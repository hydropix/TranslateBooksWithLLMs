"""Guess the encoding of an old text file that is not Unicode.

Each candidate encoding turns the same bytes into a different text. The one
kept is the most likely text of a language written with that encoding:

- alphabets: letter statistics of the language profiles shipped with
  ``langdetect`` (already a dependency), one model per language;
- Chinese, Japanese, Korean: how usual the decoded characters are, from the
  layout of the national character sets, which list common ones first.
"""

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

_WESTERN = ('en', 'fr', 'de', 'es', 'it', 'pt', 'nl', 'sv', 'da', 'no', 'fi', 'ca')
_CENTRAL = ('pl', 'cs', 'sk', 'hu', 'hr', 'sl', 'ro', 'sq')
# encoding -> (languages, cost of choosing it: the rarer in old files, the higher)
_ALPHABETIC: Dict[str, Tuple[Tuple[str, ...], float]] = {
    'cp1252': (_WESTERN, 0),
    'cp850': (_WESTERN, 8),
    'mac_roman': (_WESTERN, 8),
    'cp1250': (_CENTRAL, 1),
    'iso8859_2': (_CENTRAL, 3),
    'cp852': (_CENTRAL, 8),
    'cp1251': (('ru', 'uk', 'bg', 'mk'), 0),
    'koi8_u': (('ru', 'uk'), 2),
    'cp866': (('ru', 'uk'), 3),
    'iso8859_5': (('ru', 'uk', 'bg', 'mk'), 4),
    'cp1253': (('el',), 0),
    'iso8859_7': (('el',), 2),
    'cp1254': (('tr',), 1),
    'cp1255': (('he',), 1),
    'cp1256': (('ar', 'fa'), 1),
    'cp1257': (('lt', 'lv', 'et'), 2),
    'cp1258': (('vi',), 3),
    'cp874': (('th',), 1),
}

# codec -> (usual name, script), for the messages.
ENCODING_NAMES = {
    'cp1252': ('Windows-1252', 'Western European'),
    'cp850': ('CP850', 'Western European, DOS'),
    'mac_roman': ('Mac Roman', 'Western European, old Mac'),
    'cp1250': ('Windows-1250', 'Central European'),
    'cp852': ('CP852', 'Central European, DOS'),
    'iso8859_2': ('ISO-8859-2', 'Central European'),
    'cp1251': ('Windows-1251', 'Cyrillic'),
    'koi8_u': ('KOI8', 'Cyrillic'),
    'cp866': ('CP866', 'Cyrillic, DOS'),
    'iso8859_5': ('ISO-8859-5', 'Cyrillic'),
    'cp1253': ('Windows-1253', 'Greek'),
    'iso8859_7': ('ISO-8859-7', 'Greek'),
    'cp1254': ('Windows-1254', 'Turkish'),
    'cp1255': ('Windows-1255', 'Hebrew'),
    'cp1256': ('Windows-1256', 'Arabic'),
    'cp1257': ('Windows-1257', 'Baltic'),
    'cp1258': ('Windows-1258', 'Vietnamese'),
    'cp874': ('Windows-874', 'Thai'),
    'gb18030': ('GB18030', 'Simplified Chinese'),
    'cp950': ('Big5', 'Traditional Chinese'),
    'big5hkscs': ('Big5-HKSCS', 'Traditional Chinese'),
    'cp932': ('Shift-JIS', 'Japanese'),
    'euc_jp': ('EUC-JP', 'Japanese'),
    'cp949': ('CP949', 'Korean'),
}

_SAMPLE_BYTES = 12_000
_UNREADABLE = -14.0      # a byte the encoding does not define, or a control code
_ODD_SYMBOL = -10.0
_USUAL_SYMBOL = -5.0
_USUAL_SYMBOLS = frozenset('“”„«»‘’‚‹›…–—¿¡°№·•€£©®™½§ªº\xa0\xad´♪、。，！？「」『』（）：；～・ー　《》')
_BROKEN_CASE = -4.0      # a capital in the middle of a word
_VOWEL_SIGN = -6.0       # Hebrew and Arabic are rarely written with them
_MISPLACED_SYMBOL = -6.0
# A sign inside a word, or a sign that never starts one: a misread letter.
_MISPLACED_RE = re.compile(r'(?<=[^\W\d_])[^\w\s\x00-\x7f’‘·–—…\xad\u0300-\u0eff](?=[^\W\d_])'
                           r'|(?<![^\W\d_])[®©™°’](?=[^\W\d_])')
_VOWEL_SIGNS_RE = re.compile('[\u0591-\u05c7\u064b-\u0652]')
_WORD_RE = re.compile(r'[^\W\d_]+(?:[\u0300-\u036f\u0e31-\u0e4e]+[^\W\d_]*)*')
# Below this average score per character, the text is not readable.
_MIN_AVERAGE_LETTER = -7.5
_MIN_AVERAGE_IDEOGRAPH = -11.0


class Guess(NamedTuple):
    encoding: str
    unreadable: int  # bytes or characters the encoding could not read


# --- alphabets ---------------------------------------------------------------

@lru_cache(maxsize=None)
def _letter_model(language: str) -> Callable[[str], float]:
    """Log-probability of a lowercase word in ``language``."""
    from langdetect.detector_factory import PROFILES_DIRECTORY

    with open(Path(PROFILES_DIRECTORY) / language, encoding='utf-8') as f:
        profile = json.load(f)['freq']
    grams: Counter = Counter()
    for gram, count in profile.items():
        grams[gram.lower()] += count
    after: Counter = Counter()
    for gram, count in grams.items():
        after[gram[:-1]] += count

    @lru_cache(maxsize=20_000)
    def letter(before: str, char: str) -> float:
        two, one = before + char, before[1:] + char
        return math.log(
            0.70 * grams[two] / (after[before] or 1)
            + 0.25 * grams[one] / (after[before[1:]] or 1)
            + 0.05 * grams[char] / (after[''] or 1)
            + 1e-5)

    @lru_cache(maxsize=20_000)
    def word_score(word: str) -> float:
        padded = f'  {word} '
        return sum(letter(padded[i - 2:i], padded[i]) for i in range(2, len(padded)))

    return word_score


def _symbols_score(text: str) -> float:
    score = 0.0
    for char, count in Counter(text).items():
        if char < '\x80' or char.isalpha() or unicodedata.category(char)[0] == 'M':
            continue
        if char == '\ufffd' or '\x80' <= char <= '\x9f':
            score += _UNREADABLE * count
        else:
            score += (_USUAL_SYMBOL if char in _USUAL_SYMBOLS else _ODD_SYMBOL) * count
    return score


def _alphabetic_score(text: str, languages: Tuple[str, ...]) -> float:
    fixed = _symbols_score(text) + _MISPLACED_SYMBOL * len(_MISPLACED_RE.findall(text))
    text, vowel_signs = _VOWEL_SIGNS_RE.subn('', text)
    fixed += _VOWEL_SIGN * vowel_signs
    words = Counter(_WORD_RE.findall(text))
    for word, count in words.items():
        if not word.isascii() and any(a.islower() and b.isupper() for a, b in zip(word, word[1:])):
            fixed += _BROKEN_CASE * count
    lowered: Counter = Counter()
    for word, count in words.items():
        lowered[word.lower()] += count
    english = _letter_model('en')
    best = -math.inf
    for language in languages:
        model = _letter_model(language)
        # Foreign (ASCII) words are usual in a text of another alphabet.
        score = sum(count * (max(model(word), english(word) - 2) if word.isascii() else model(word))
                    for word, count in lowered.items())
        best = max(best, score)
    return best + fixed


# --- Chinese, Japanese, Korean -------------------------------------------------

def _charset_row(char: str, codec: str) -> Tuple[int, int]:
    try:
        raw = char.encode(codec)
    except UnicodeEncodeError:
        return 0, 0
    return (raw[0], raw[1]) if len(raw) == 2 else (0, 0)


def _chinese_simplified(char: str) -> float:
    lead, trail = _charset_row(char, 'gb2312')
    if 0xB0 <= lead <= 0xD7:
        return 0.85 / 3755
    if lead >= 0xD8:
        return 0.02 / 3008
    if 0xA4 <= _charset_row(char, 'big5')[0] <= 0xC6:
        return 0.08 / 5401  # a traditional character, usual in GBK files
    return 0.002 / 15000


def _chinese_traditional(char: str) -> float:
    lead, _ = _charset_row(char, 'big5')
    if 0xA4 <= lead <= 0xC6:
        return 0.88 / 5401
    return 0.01 / 7652


def _japanese(char: str) -> float:
    if '\u3041' <= char <= '\u309f':
        return 0.50 / 83
    if '\u30a0' <= char <= '\u30ff':
        return 0.12 / 86
    lead, _ = _charset_row(char, 'euc_jp')
    if 0xB0 <= lead <= 0xCF:
        return 0.30 / 2965
    return 0.001 / 7000


def _korean(char: str) -> float:
    if '가' <= char <= '힣':
        return 0.93 / 2350 if _charset_row(char, 'euc_kr') != (0, 0) else 0.002 / 8822
    return 0.002 / 4888


_IDEOGRAPHIC: Dict[str, Tuple[Callable[[str], float], float]] = {
    'gb18030': (_chinese_simplified, 0),
    'cp950': (_chinese_traditional, 0),
    'cp932': (_japanese, 0),
    'euc_jp': (_japanese, 1),
    'cp949': (_korean, 0),
}


def _ideographic_score(text: str, probability: Callable[[str], float]) -> float:
    english = _letter_model('en')
    score = _symbols_score(text)
    for word, count in Counter(re.findall(r'[A-Za-z]+', text)).items():
        score += english(word.lower()) * count
    for char, count in Counter(text).items():
        if char >= '\x80' and char.isalpha():
            score += math.log(probability(char)) * count
    return score


# --- choice --------------------------------------------------------------------

def _sample(data: bytes) -> bytes:
    """The lines that tell encodings apart, from the whole file."""
    lines = [line for line in re.split(rb'[\r\n]+', data) if not line.isascii()]
    total = sum(map(len, lines))
    if total > _SAMPLE_BYTES:
        step = total // _SAMPLE_BYTES + 1
        lines = lines[::step] or lines[:1]
    return b'\n'.join(lines)[:_SAMPLE_BYTES * 2]


def rank_encodings(data: bytes) -> List[Tuple[float, str]]:
    """Every candidate with its score, best first."""
    sample = _sample(data)
    ranked = []
    for encoding, (languages, cost) in _ALPHABETIC.items():
        text = sample.decode(encoding, 'replace')
        if encoding == 'cp1258':
            text = unicodedata.normalize('NFC', text)
        ranked.append((_alphabetic_score(text, languages) - cost, encoding))
    for encoding, (probability, cost) in _IDEOGRAPHIC.items():
        text = sample.decode(encoding, 'replace')
        ranked.append((_ideographic_score(text, probability) - cost, encoding))
    ranked.sort(reverse=True)
    return ranked


def guess_encoding(data: bytes) -> Optional[Guess]:
    """The most likely legacy encoding of ``data``; None when nothing readable comes out."""
    score, encoding = rank_encodings(data)[0]
    text = _sample(data).decode(encoding, 'replace')
    letters = sum(1 for char in text if char.isalpha() or char > '\x7f')
    lowest = _MIN_AVERAGE_IDEOGRAPH if encoding in _IDEOGRAPHIC else _MIN_AVERAGE_LETTER
    if score / max(letters, 1) < lowest:
        return None
    unreadable = count_unreadable(data, encoding)
    if encoding == 'cp950' and unreadable:  # Hong Kong characters
        with_hong_kong = count_unreadable(data, 'big5hkscs')
        if with_hong_kong < unreadable:
            encoding, unreadable = 'big5hkscs', with_hong_kong
    return Guess(encoding, unreadable)


def count_unreadable(data: bytes, encoding: str) -> int:
    return data.decode(encoding, 'replace').count('\ufffd')
