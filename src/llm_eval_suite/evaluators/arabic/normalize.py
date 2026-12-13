"""Arabic text normalization shared by every check."""

import re
import unicodedata

TASHKEEL = re.compile(r"[\u064b-\u065f\u0670]")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
WHITESPACE = re.compile(r"\s+")
# A list marker such as "١)" or "(2)" at the start of a line. Dotted forms such as "30." are not
# markers: they may be a number, so they stay in the text and are checked.
LIST_MARKER = re.compile(r"^[ \t]*\(?(\d{1,2})\)[ \t]*", re.MULTILINE)

TATWEEL = "ـ"
ARABIC_THOUSANDS = "٬"
ARABIC_DECIMAL = "٫"

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


def strip_list_markers(text: str) -> str:
    """Remove line-start list markers that run 1, 2, 3, ... in order from the first one.

    Any other marker, such as "45)", stays in the text and is checked as a number. Call before
    `normalize`, which drops line breaks.
    """
    pieces: list[str] = []
    position = 0
    expected = 1
    in_sequence = True
    for match in LIST_MARKER.finditer(text):
        if in_sequence and int(match[1].translate(DIGITS)) == expected:
            pieces.append(text[position : match.start()])
            position = match.end()
            expected += 1
        else:
            in_sequence = False
    pieces.append(text[position:])
    return "".join(pieces)


def normalize(text: str) -> str:
    """Return a form where equivalent Arabic spellings compare as equal."""
    text = unicodedata.normalize("NFKC", text)
    text = INVISIBLE.sub("", text)
    text = TASHKEEL.sub("", text)
    text = text.replace(TATWEEL, "")
    text = text.replace(ARABIC_THOUSANDS, "").replace(ARABIC_DECIMAL, ".")
    text = text.translate(DIGITS).translate(LETTERS)
    return WHITESPACE.sub(" ", text).strip()
