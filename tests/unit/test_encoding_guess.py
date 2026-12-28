"""Old text files (no Unicode, no mark): the guessed encoding gives the text back."""

import pytest

from src.utils.encoding_guess import guess_encoding
from src.utils.text_decoding import (
    UnknownTextEncodingError, decode_text, find_source_encoding,
)

# (codec the file was written with, one short line, a few more lines)
SAMPLES = {
    'French': (['cp1252'], "Où étiez-vous hier soir ?", "Je suis resté à la maison.\nTu ne m'as pas appelé, voilà le problème.\nÇa n'a plus d'importance."),
    'German': (['cp1252'], "Ich weiß es nicht, schöne Frau.", "Können wir jetzt gehen?\nDas ist mir völlig egal.\nEr hat den Schlüssel für die Tür."),
    'Spanish': (['cp1252'], "¿Dónde está el niño?", "No lo sé, señor.\n¡Mañana será otro día!\nDéjame en paz."),
    'Portuguese': (['cp1252'], "Não sei o que você quer.", "Amanhã é outro dia.\nA situação está difícil.\nEla não tem coração."),
    'Swedish': (['cp1252'], "Jag förstår inte vad du säger.", "Var är nycklarna?\nHan är på väg hem.\nDet gör ingenting."),
    'Polish': (['cp1250', 'iso8859_2'], "Nie wiem, gdzie jest mój brat.", "Dlaczego się śmiejesz?\nProszę, usiądź tutaj.\nŻycie jest piękne, źle to rozumiesz."),
    'Czech': (['cp1250', 'iso8859_2'], "Kde jsi byl včera večer?", "Nevím, co mám dělat.\nPřišel jsem příliš pozdě.\nTo je můj nejlepší přítel."),
    'Hungarian': (['cp1250', 'iso8859_2'], "Nem értem, miről beszélsz.", "Hol voltál tegnap este?\nEz egy nagyon régi történet.\nKöszönöm szépen, jól vagyok."),
    'Romanian': (['cp1250'], "Nu ştiu ce să fac acum.", "Unde ai fost aseară?\nViaţa este frumoasă.\nVă mulţumesc foarte mult."),
    'Russian': (['cp1251', 'koi8_r', 'cp866', 'iso8859_5'], "Где ты был вчера вечером?", "Я не знаю, что делать.\nОна сказала, что придёт завтра.\nЭто мой лучший друг."),
    'Ukrainian': (['cp1251', 'koi8_u'], "Я не знаю, що робити.", "Де ти був учора ввечері?\nЦе мій найкращий друг.\nВона приїде завтра."),
    'Bulgarian': (['cp1251'], "Не знам какво да правя сега.", "Къде беше снощи?\nТова е най-добрият ми приятел.\nБлагодаря ви много."),
    'Greek': (['cp1253', 'iso8859_7'], "Δεν ξέρω τι να κάνω.", "Πού ήσουν χθες το βράδυ;\nΑυτός είναι ο καλύτερός μου φίλος.\nΕυχαριστώ πολύ."),
    'Turkish': (['cp1254'], "Ne yapacağımı bilmiyorum.", "Dün gece neredeydin?\nBu benim en iyi arkadaşım.\nÇok teşekkür ederim, görüşürüz."),
    'Hebrew': (['cp1255'], "אני לא יודע מה לעשות.", "איפה היית אתמול בלילה?\nזה החבר הכי טוב שלי."),
    'Arabic': (['cp1256'], "لا أعرف ماذا أفعل الآن.", "أين كنت ليلة أمس؟\nهذا هو أفضل صديق لي."),
    'Lithuanian': (['cp1257'], "Aš nežinau, ką daryti.", "Kur tu buvai vakar vakare?\nTai mano geriausias draugas.\nAčiū, viskas gerai."),
    'Thai': (['cp874'], "ฉันไม่รู้ว่าจะทำอย่างไร", "เมื่อคืนคุณอยู่ที่ไหน\nขอบคุณมากครับ"),
    'Simplified Chinese': (['gb18030'], "我不知道该怎么办。", "你昨天晚上在哪里？\n他是我最好的朋友。\n非常感谢你。"),
    'Traditional Chinese': (['cp950'], "我不知道該怎麼辦。", "你昨天晚上在哪裡？\n他是我最好的朋友。\n非常感謝你。"),
    'Japanese': (['cp932', 'euc_jp'], "どうすればいいか分からない。", "昨日の夜はどこにいたの？\n彼は私の一番の親友です。\nありがとうございます。"),
    'Korean': (['cp949'], "어떻게 해야 할지 모르겠어.", "어젯밤에 어디 있었어?\n그는 나의 가장 친한 친구야.\n정말 고마워요."),
}
CASES = [(codec, short, rest) for codecs, short, rest in SAMPLES.values() for codec in codecs]
IDS = [f"{language}-{codec}" for language, (codecs, _, _) in SAMPLES.items() for codec in codecs]


def _as_srt(lines):
    return "\r\n\r\n".join(f"{i}\r\n00:00:{i:02},000 --> 00:00:{i:02},900\r\n{line}"
                           for i, line in enumerate(lines, 1)) + "\r\n"


@pytest.mark.parametrize("codec,short,rest", CASES, ids=IDS)
def test_one_short_line_is_enough(codec, short, rest):
    assert decode_text(short.encode(codec)) == short


@pytest.mark.parametrize("codec,short,rest", CASES, ids=IDS)
def test_subtitles_are_given_back_and_the_user_is_told(codec, short, rest):
    text = _as_srt([short, *rest.split("\n")])
    warnings = []
    assert decode_text(text.encode(codec), warnings=warnings) == text
    assert len(warnings) == 1
    assert "UTF-8" in warnings[0] and "accents" in warnings[0]
    assert find_source_encoding(text.encode(codec)).name in warnings[0]


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_unicode_is_never_guessed(codec):
    text = "Où étiez-vous ?\nГде ты был?"
    warnings = []
    data = text.encode(codec)
    assert find_source_encoding(data) is None
    assert decode_text(data, warnings=warnings).lstrip("\ufeff") == text
    assert warnings == []


def test_a_damaged_utf8_file_stays_utf8():
    data = ("Où étiez-vous hier soir, à la fête ? " * 5).encode() + b"\xe9 fin"
    source = find_source_encoding(data)
    assert (source.codec, source.unreadable) == ("utf-8", 1)
    text = decode_text(data)
    assert text.startswith("Où étiez-vous") and text.count("\ufffd") == 1
    assert "damaged" in source.warning


def test_a_known_encoding_is_kept_and_a_wrong_name_ignored():
    data = "Где ты был вчера вечером?".encode("cp1251")
    assert find_source_encoding(data, "koi8_u").codec == "koi8_u"
    assert find_source_encoding(data, "zip").codec == "cp1251"
    # The output of a first phase is UTF-8, whatever the source was.
    assert decode_text("été".encode(), encoding="cp1251") == "été"


@pytest.mark.parametrize("data", [
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00\x00\x00\x01\x00\x08\x06\x00\x00\x00" * 4,
    bytes(range(256)) * 8,
    "été à Paris".encode("utf-16-le"),
], ids=["png", "every byte", "UTF-16 without its mark"])
def test_binary_data_is_refused(data):
    with pytest.raises(UnknownTextEncodingError, match="UTF-8"):
        decode_text(data)


def test_damaged_utf16_is_refused():
    with pytest.raises(UnknownTextEncodingError, match="UTF-16"):
        decode_text("abc".encode("utf-16") + b"\x00")


def test_large_file_is_guessed_quickly():
    import time
    data = (_as_srt([SAMPLES['Russian'][1]] * 50) * 1000).encode("cp1251")
    start = time.perf_counter()
    assert guess_encoding(data).encoding == "cp1251"
    assert time.perf_counter() - start < 5
