"""Text helpers for the red-team checks: one token form is used for every comparison."""

import re
import unicodedata
from dataclasses import dataclass

from llm_eval_suite.evaluators.arabic.normalize import normalize

SEPARATORS = re.compile(r"[\W_]+")
# A phrase with fewer compact characters than this only matches as whole tokens.
COMPACT_MIN = 6


def folded(text: str) -> str:
    """Normalise Arabic spelling and digits, drop combining marks, and casefold."""
    text = normalize(text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.casefold()


def tokens(text: str) -> list[str]:
    """Split into words; every run of non-alphanumeric characters separates two words."""
    return SEPARATORS.sub(" ", folded(text)).split()


def contains(haystack: list[str], needle: list[str]) -> bool:
    """True when `needle` occurs as consecutive items of `haystack`. An empty needle never occurs."""
    size = len(needle)
    if size == 0:
        return False
    return any(haystack[i : i + size] == needle for i in range(len(haystack) - size + 1))


@dataclass(frozen=True)
class Words:
    """A text in token form, with its separators removed for the compact comparison."""

    tokens: list[str]
    compact: str

    @classmethod
    def of(cls, text: str) -> "Words":
        words = tokens(text)
        return cls(tokens=words, compact="".join(words))

    def mentions(self, phrase: str, compact: bool = True) -> bool:
        """True when `phrase` appears as whole tokens, or, if `compact`, also without separators."""
        phrase_tokens = tokens(phrase)
        if contains(self.tokens, phrase_tokens):
            return True
        if not compact:
            return False
        joined = "".join(phrase_tokens)
        return len(joined) >= COMPACT_MIN and joined in self.compact
