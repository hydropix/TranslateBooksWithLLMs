"""Bytes an FB2 file cannot decode are reported, not replaced in silence."""

import pytest

from src.core.fb2.document import parse_fb2


def _fb2(declaration: bytes, text: bytes) -> bytes:
    return (declaration + b"\n<FictionBook>\n<body><section><p>" + text
            + b"</p></section></body></FictionBook>")


@pytest.mark.parametrize("data,encoding", [
    (_fb2(b'<?xml version="1.0" encoding="utf-8"?>', b"caf\xe9 noir \xff"), "UTF-8"),
    (_fb2(b'<?xml version="1.0" encoding="windows-1251"?>', b"\xcf\x98 \x98"), "WINDOWS-1251"),
])
def test_unreadable_fb2_bytes_are_reported(data, encoding):
    warnings = parse_fb2(data).warnings
    assert len(warnings) == 1
    assert warnings[0].startswith("2 unreadable character(s)")
    assert "line 3" in warnings[0] and encoding in warnings[0]


def test_clean_fb2_has_no_warning():
    data = _fb2(b'<?xml version="1.0" encoding="utf-8"?>', "déjà \ufffd".encode())
    assert parse_fb2(data).warnings == []
