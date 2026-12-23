"""One way to read a text file (TXT, Markdown, SRT) into a string.

Unicode files are read as they are. An older file (Windows, DOS, Shift-JIS...)
does not say which encoding it uses: it is guessed, and the reader is told.
"""

import codecs
import re
import unicodedata
from typing import List, NamedTuple, Optional

from src.utils.encoding_guess import ENCODING_NAMES, count_unreadable, guess_encoding

# UTF-32 first: its little-endian mark starts with the UTF-16 one.
_UTF_BOMS = (
    (codecs.BOM_UTF32_LE, 'utf-32'),
    (codecs.BOM_UTF32_BE, 'utf-32'),
    (codecs.BOM_UTF16_LE, 'utf-16'),
    (codecs.BOM_UTF16_BE, 'utf-16'),
)

_UTF8_SEQUENCE_RE = re.compile(
    rb'[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}')
# Control codes that text files do not contain (tab, line ends, form feed,
# Ctrl+Z and escape are fine).
_BINARY_BYTES = bytes([*range(0, 9), 11, *range(14, 26), *range(28, 32)])
_MAX_BINARY_SHARE = 0.01

_SAVE_AS_UTF8 = "Save it again as UTF-8, then retry."


class UnknownTextEncodingError(ValueError):
    """The file is not text, or its encoding could not be recognised."""


class SourceEncoding(NamedTuple):
    """How a file that is not valid Unicode is read."""

    codec: str       # Python codec name; 'utf-8' for a damaged UTF-8 file
    unreadable: int  # characters replaced by U+FFFD

    @property
    def name(self) -> str:
        """Usual name of the encoding, the same in every language."""
        return 'UTF-8' if self.codec == 'utf-8' else ENCODING_NAMES[self.codec][0]

    @property
    def warning(self) -> str:
        replaced = (f"{self.unreadable} character(s) could not be read and are replaced by "
                    f"'\ufffd'. " if self.unreadable else "")
        if self.codec == 'utf-8':
            return f"This UTF-8 file is damaged: {replaced}Repair the file and retry if this matters."
        script = ENCODING_NAMES[self.codec][1]
        return (f"This file is not in UTF-8. It was read as {self.name} ({script}), the most "
                f"likely encoding: some accents or letters may be wrong. {replaced}"
                f"If the text looks wrong, save the file again as UTF-8, then retry.")

    def as_dict(self) -> dict:
        """The form stored with a job and sent to the web page."""
        return {'codec': self.codec, 'name': self.name, 'unreadable': self.unreadable}


def _unicode_codec(data: bytes) -> str:
    return next((name for bom, name in _UTF_BOMS if data.startswith(bom)), 'utf-8')


def _is_damaged_utf8(data: bytes) -> bool:
    """A few bad bytes among many valid sequences: other encodings hardly ever
    form a valid UTF-8 sequence by chance."""
    return len(_UTF8_SEQUENCE_RE.findall(data)) >= 4 * count_unreadable(data, 'utf-8')


def find_source_encoding(data: bytes, known: Optional[str] = None) -> Optional[SourceEncoding]:
    """The encoding to read ``data`` with, or None when it is valid Unicode.

    Args:
        known: codec a previous run of the same job used. It is kept, so that
            a resume reads the same text whatever the guess has become since.

    Raises:
        UnknownTextEncodingError: binary data, or nothing readable comes out.
    """
    codec = _unicode_codec(data)
    try:
        data.decode(codec)
        return None
    except UnicodeDecodeError as error:
        if codec != 'utf-8':  # it says what it is, and it is damaged
            raise UnknownTextEncodingError(
                f"the file is not valid {codec.upper()} text. {_SAVE_AS_UTF8}") from error
    if known == 'utf-8' or known in ENCODING_NAMES:
        return SourceEncoding(known, count_unreadable(data, known))
    if len(data) - len(data.translate(None, _BINARY_BYTES)) > _MAX_BINARY_SHARE * len(data):
        raise UnknownTextEncodingError(
            f"the file is not readable text (binary data?). If it is a text file, open it in a "
            f"text editor. {_SAVE_AS_UTF8}")
    if _is_damaged_utf8(data):
        return SourceEncoding('utf-8', count_unreadable(data, 'utf-8'))
    guess = guess_encoding(data)
    if guess is None:
        raise UnknownTextEncodingError(
            f"the encoding of the file could not be recognised. {_SAVE_AS_UTF8}")
    return SourceEncoding(*guess)


def decode_text(data: bytes, errors: str = 'strict', universal_newlines: bool = False, *,
                encoding: Optional[str] = None, warnings: Optional[List[str]] = None) -> str:
    """Decode a text file: Unicode as it is, anything older with a guessed encoding.

    A file that cannot be read raises UnknownTextEncodingError, unless ``errors``
    says otherwise (previews and estimates pass 'replace').
    A UTF-8 byte order mark is kept as U+FEFF, for the caller to keep or drop.

    Args:
        universal_newlines: turn CRLF and CR into LF, like a file opened in
            text mode.
        encoding: see ``known`` in find_source_encoding.
        warnings: receives a sentence for the user when the encoding is guessed.
    """
    try:
        source = find_source_encoding(data, encoding)
    except UnknownTextEncodingError:
        if errors == 'strict':
            raise
        text = data.decode(_unicode_codec(data), errors)
    else:
        if source is None:
            text = data.decode(_unicode_codec(data))
        else:
            text = data.decode(source.codec, 'replace')
            if source.codec == 'cp1258':  # accents are separate characters there
                text = unicodedata.normalize('NFC', text)
            if warnings is not None:
                warnings.append(source.warning)
    if universal_newlines:
        text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text


def read_text_file(path, errors: str = 'strict', universal_newlines: bool = True, *,
                   encoding: Optional[str] = None, warnings: Optional[List[str]] = None) -> str:
    """``decode_text`` on the content of ``path``."""
    with open(path, 'rb') as f:
        return decode_text(f.read(), errors, universal_newlines,
                           encoding=encoding, warnings=warnings)
