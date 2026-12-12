"""Arabic text normalization shared by every check."""

import re
import unicodedata

TASHKEEL = re.compile(r"[\u064b-\u065f\u0670]")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
WHITESPACE = re.compile(r"\s+")

TATWEEL = "ـ"
ARABIC_THOUSANDS = "٬"
ARABIC_DECIMAL = "٫"

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})


def normalize(text: str) -> str:
    """Return a form where equivalent Arabic spellings compare as equal."""
    text = unicodedata.normalize("NFKC", text)
    text = INVISIBLE.sub("", text)
    text = TASHKEEL.sub("", text)
    text = text.replace(TATWEEL, "")
    text = text.replace(ARABIC_THOUSANDS, "").replace(ARABIC_DECIMAL, ".")
    text = text.translate(DIGITS).translate(LETTERS)
    return WHITESPACE.sub(" ", text).strip()
