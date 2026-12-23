"""One way to read a text file (TXT, Markdown, SRT) into a string.

Every format used to decode on its own: TXT and SRT refused anything but UTF-8,
Markdown replaced each unreadable byte with U+FFFD and still reported a
finished translation.
"""

import codecs

# UTF-32 first: its little-endian mark starts with the UTF-16 one.
_UTF_BOMS = (
    (codecs.BOM_UTF32_LE, 'utf-32'),
    (codecs.BOM_UTF32_BE, 'utf-32'),
    (codecs.BOM_UTF16_LE, 'utf-16'),
    (codecs.BOM_UTF16_BE, 'utf-16'),
)


class UnknownTextEncodingError(ValueError):
    """The file is neither UTF-8 nor marked as UTF-16/UTF-32."""


def decode_text(data: bytes, errors: str = 'strict', universal_newlines: bool = False) -> str:
    """Decode a text file: UTF-16/UTF-32 when marked as such, otherwise UTF-8.

    Nothing is guessed: a legacy 8-bit file raises UnknownTextEncodingError,
    unless ``errors`` says otherwise (previews and estimates pass 'replace').
    A UTF-8 byte order mark is kept as U+FEFF, for the caller to keep or drop.

    Args:
        universal_newlines: turn CRLF and CR into LF, like a file opened in
            text mode.
    """
    encoding = next((name for bom, name in _UTF_BOMS if data.startswith(bom)), 'utf-8')
    try:
        text = data.decode(encoding, errors)
    except UnicodeDecodeError as error:
        line = data.count(b'\n', 0, error.start) + 1
        raise UnknownTextEncodingError(
            f"the file is not valid {encoding.upper()} text (first unreadable character "
            f"on line {line}). Save it again as UTF-8, then retry."
        ) from error
    if universal_newlines:
        text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text


def read_text_file(path, errors: str = 'strict', universal_newlines: bool = True) -> str:
    """``decode_text`` on the content of ``path``."""
    with open(path, 'rb') as f:
        return decode_text(f.read(), errors, universal_newlines)
