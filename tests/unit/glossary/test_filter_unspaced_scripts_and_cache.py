"""Terms in scripts without spaces, and the cache of compiled term patterns."""

import pytest

from src.core.glossary import filter as glossary_filter
from src.core.glossary.filter import filter_glossary
from src.core.glossary.models import GlossaryConfig


@pytest.mark.parametrize("term,text", [
    ("สมชาย", "เมื่อวานสมชายไปตลาด"),         # Thai
    ("ນາງ", "ມື້ວານນາງໄປຕະຫຼາດ"),                # Lao
    ("សុខា", "ម្សិលមិញសុខាទៅផ្សារ"),            # Khmer
    ("မောင်", "မနေ့ကမောင်ဈေးသွားတယ်"),           # Burmese
])
def test_term_is_found_inside_unspaced_text(term, text):
    assert filter_glossary(text, {term: "X"})[0] == {term: "X"}


@pytest.mark.parametrize("term,text", [
    ("กา", "ก้าว"),    # a tone mark comes in between
    ("ก", "กิน"),      # combining vowel above
    ("ม", "มา"),       # following vowel, a letter for Unicode
    ("กา", "เกา"),     # preceding vowel of the same syllable
])
def test_thai_term_does_not_cut_a_syllable(term, text):
    assert filter_glossary(text, {term: "X"})[0] == {}


def test_latin_terms_keep_their_word_limits():
    assert filter_glossary("Fantasy", {"Fan": "X"})[0] == {}
    assert filter_glossary("the Fan!", {"Fan": "X"})[0] == {"Fan": "X"}


def test_large_glossary_is_compiled_once(monkeypatch):
    built = []
    original = glossary_filter.term_pattern
    monkeypatch.setattr(glossary_filter, "term_pattern",
                        lambda *a, **k: built.append(a) or original(*a, **k))
    terms = {f"Name{i}": f"Nom{i}" for i in range(1500)}
    filter_glossary("Name3 met Name1499.", terms)
    built.clear()
    assert filter_glossary("Name4 left.", terms)[0] == {"Name4": "Nom4"}
    assert built == []


def test_case_sensitivity_is_part_of_the_cached_pattern():
    assert filter_glossary("the fan", {"Fan": "X"}, GlossaryConfig(case_sensitive=False))[0]
    assert not filter_glossary("the fan", {"Fan": "X"}, GlossaryConfig(case_sensitive=True))[0]
