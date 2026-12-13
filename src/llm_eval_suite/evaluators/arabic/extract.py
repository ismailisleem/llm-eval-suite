"""Extract numbers, dates, and article references from normalized text."""

import re

from llm_eval_suite.evaluators.arabic.normalize import normalize

MONTHS = {
    normalize(name): number
    for number, names in enumerate(
        [
            ("يناير", "كانون الثاني"),
            ("فبراير", "شباط"),
            ("مارس", "آذار"),
            ("أبريل", "نيسان"),
            ("مايو", "أيار"),
            ("يونيو", "حزيران"),
            ("يوليو", "تموز"),
            ("أغسطس", "آب"),
            ("سبتمبر", "أيلول"),
            ("أكتوبر", "تشرين الأول"),
            ("نوفمبر", "تشرين الثاني"),
            ("ديسمبر", "كانون الأول"),
        ],
        start=1,
    )
    for name in names
}

ORDINALS = {
    normalize(name): number
    for number, name in enumerate(
        [
            "الأولى",
            "الثانية",
            "الثالثة",
            "الرابعة",
            "الخامسة",
            "السادسة",
            "السابعة",
            "الثامنة",
            "التاسعة",
            "العاشرة",
        ],
        start=1,
    )
}

UNITS = {
    normalize(word): value
    for value, words in {
        1: ("واحد", "واحدة"),
        2: ("اثنان", "اثنين", "اثني", "اثنا", "اثنتين"),
        3: ("ثلاث", "ثلاثة"),
        4: ("أربع", "أربعة"),
        5: ("خمس", "خمسة"),
        6: ("ست", "ستة"),
        7: ("سبع", "سبعة"),
        8: ("ثمان", "ثماني", "ثمانية"),
        9: ("تسع", "تسعة"),
        10: ("عشر", "عشرة"),
    }.items()
    for word in words
}

ADDITIVE = {
    normalize(word): value
    for value, words in {
        20: ("عشرون", "عشرين"),
        30: ("ثلاثون", "ثلاثين"),
        40: ("أربعون", "أربعين"),
        50: ("خمسون", "خمسين"),
        60: ("ستون", "ستين"),
        70: ("سبعون", "سبعين"),
        80: ("ثمانون", "ثمانين"),
        90: ("تسعون", "تسعين"),
        200: ("مئتان", "مئتين", "مئتي"),
        300: ("ثلاثمئة",),
        400: ("أربعمئة",),
        500: ("خمسمئة",),
        600: ("ستمئة",),
        700: ("سبعمئة",),
        800: ("ثمانمئة",),
        900: ("تسعمئة",),
        2000: ("ألفان", "ألفين", "ألفي"),
    }.items()
    for word in words
}

TEEN_MARKERS = {normalize("عشر"), normalize("عشرة")}
HUNDREDS = {normalize("مئة"), normalize("مائة")}
SCALES = {
    normalize("ألف"): 1_000,
    normalize("ألفاً"): 1_000,
    normalize("آلاف"): 1_000,
    normalize("آلافاً"): 1_000,
    normalize("مليون"): 1_000_000,
    normalize("مليوناً"): 1_000_000,
    normalize("ملايين"): 1_000_000,
}
PREFIXES = "وبلف"

MONTH_PATTERN = "|".join(sorted(map(re.escape, MONTHS), key=len, reverse=True))
ORDINAL_PATTERN = "|".join(sorted(map(re.escape, ORDINALS), key=len, reverse=True))

DATE_NUMERIC = re.compile(r"(?<!\d)(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})(?!\d)")
DATE_WORDS = re.compile(rf"(?<!\d)(\d{{1,2}})\s+({MONTH_PATTERN})\s+(\d{{4}})(?!\d)")
ARTICLE = re.compile(rf"ماده\s+(?:رقم\s+)?\(?(\d+|{ORDINAL_PATTERN})\)?")
THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
SCALED_DIGITS = re.compile(rf"(\d+(?:\.\d+)?)\s+({'|'.join(SCALES)})(?!\w)")
NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?")
TOKEN = re.compile(r"[ء-ي]+")


def extract_dates(text: str) -> set[str]:
    """Return dates in `text` as ISO strings."""
    dates = set()
    for day, month, year in DATE_NUMERIC.findall(text):
        dates.add(f"{year}-{int(month):02d}-{int(day):02d}")
    for day, month, year in DATE_WORDS.findall(text):
        dates.add(f"{year}-{MONTHS[month]:02d}-{int(day):02d}")
    return dates


def extract_articles(text: str) -> set[int]:
    """Return article numbers cited in `text`."""
    return {int(value) if value.isdigit() else ORDINALS[value] for value in ARTICLE.findall(text)}


def extract_numbers(text: str) -> set[float]:
    """Return values written as digits or words, excluding dates and articles."""
    text = DATE_NUMERIC.sub(" ", text)
    text = DATE_WORDS.sub(" ", text)
    text = ARTICLE.sub(" ", text)
    text = THOUSANDS_COMMA.sub("", text)
    text = SCALED_DIGITS.sub(_expand_scale, text)
    digits = {float(match) for match in NUMBER.findall(text)}
    return digits | _word_numbers(TOKEN.findall(text))


def _expand_scale(match: re.Match[str]) -> str:
    return str(float(match[1]) * SCALES[match[2]])


def _strip_prefix(token: str) -> str:
    if _is_number_word(token):
        return token
    if token[:1] in PREFIXES and _is_number_word(token[1:]):
        return token[1:]
    return token


def _is_number_word(token: str) -> bool:
    return token in UNITS or token in ADDITIVE or token in HUNDREDS or token in SCALES


def _word_numbers(tokens: list[str]) -> set[float]:
    """Read number phrases such as "واحد وعشرين" and "خمسين الف"."""
    found: set[float] = set()
    total = current = 0
    words = [_strip_prefix(token) for token in tokens]

    index = 0
    while index < len(words):
        word = words[index]
        following = words[index + 1] if index + 1 < len(words) else None

        if word in UNITS and UNITS[word] < 10 and following in TEEN_MARKERS:
            current += UNITS[word] + 10
            index += 1
        elif word in UNITS:
            current += UNITS[word]
        elif word in ADDITIVE:
            current += ADDITIVE[word]
        elif word in HUNDREDS:
            current = (current or 1) * 100
        elif word in SCALES:
            total += (current or 1) * SCALES[word]
            current = 0
        else:
            found.add(float(total + current))
            total = current = 0
        index += 1

    found.add(float(total + current))
    # 0 means no number was read. A lone 1 is usually "مرة واحدة", not a claim.
    return found - {0.0, 1.0}
