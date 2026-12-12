"""Text normalization and adversarial corruption for the toxicity shield lab.

Two jobs, deliberately kept apart:

``normalize``
    Reversible-ish cleanup that a *defender* is allowed to apply at inference time:
    case folding, HTML/URL removal, homoglyph and leet mapping, repeated-character
    squeezing.  It must not see the labels and must not invent words.

``corrupt_*``
    Synthetic distribution shift that imitates how real users write around a filter:
    typos (ЙЦУКЕН keyboard neighbourhood), slang/abbreviations, and full Latin
    transliteration of Cyrillic.  Used to attack a frozen model, and optionally to
    augment the training set.

Everything is deterministic given a ``random.Random`` seed so the "attack" is
reproducible and the same corrupted test set can be replayed against every model.
"""

from __future__ import annotations

import html
import random
import re
from typing import Callable

# --------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]{1,20}>")
_NON_WORD = re.compile(r"[^\w\s]+|_", re.UNICODE)
_SPACES = re.compile(r"\s+")
_REPEAT = re.compile(r"(.)\1{2,}", re.UNICODE)

# Latin letters that render like Cyrillic ones (the classic "C0oBeTckuü" trick).
_HOMOGLYPH = str.maketrans(
    {
        "a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "k": "к", "m": "м",
        "o": "о", "p": "р", "t": "т", "x": "х", "y": "у",
    }
)

# Digits that stand in for Cyrillic letters in leetspeak.
_LEET = str.maketrans({"0": "о", "3": "з", "4": "ч", "6": "б", "9": "д"})


def normalize(text: str) -> str:
    """Defender-side cleanup: fold case, kill markup, undo homoglyphs and leet."""
    text = html.unescape(str(text)).lower().replace("ё", "е")
    text = _URL.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    text = text.translate(_LEET)
    text = text.translate(_HOMOGLYPH)
    text = _NON_WORD.sub(" ", text)
    text = _REPEAT.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


# --------------------------------------------------------------------------------------
# attack 1: typos
# --------------------------------------------------------------------------------------

_KEYS = ["йцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"]
_NEIGHBOURS: dict[str, str] = {}
for _row_i, _row in enumerate(_KEYS):
    for _col_i, _char in enumerate(_row):
        near = []
        if _col_i > 0:
            near.append(_row[_col_i - 1])
        if _col_i + 1 < len(_row):
            near.append(_row[_col_i + 1])
        for _other_i in (_row_i - 1, _row_i + 1):
            if 0 <= _other_i < len(_KEYS) and _col_i < len(_KEYS[_other_i]):
                near.append(_KEYS[_other_i][_col_i])
        _NEIGHBOURS[_char] = "".join(near)


def corrupt_typos(text: str, rng: random.Random, rate: float = 0.05) -> str:
    """Per-character delete / swap / keyboard-neighbour substitution."""
    chars = list(str(text))
    out: list[str] = []
    i = 0
    while i < len(chars):
        ch = chars[i]
        roll = rng.random()
        if ch.isalpha() and roll < rate:
            action = rng.random()
            if action < 0.45 and i + 1 < len(chars):
                out.append(chars[i + 1])
                out.append(ch)
                i += 2
                continue
            if action < 0.75:
                i += 1  # deletion
                continue
            low = ch.lower()
            if low in _NEIGHBOURS:
                sub = rng.choice(_NEIGHBOURS[low])
                out.append(sub.upper() if ch.isupper() else sub)
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


# --------------------------------------------------------------------------------------
# attack 2: slang and chat shorthand
# --------------------------------------------------------------------------------------

_SLANG = {
    "что": "чо", "чto": "чо", "тебя": "те", "меня": "мя", "сейчас": "щас",
    "пожалуйста": "пж", "спасибо": "спс", "нормально": "норм", "вообще": "ваще",
    "конечно": "канеш", "привет": "прив", "человек": "чел", "хорошо": "хор",
    "плохо": "плх", "очень": "оч", "тоже": "тож", "это": "эт", "когда": "кда",
    "почему": "поч", "потому": "птм", "сколько": "скок", "только": "тк",
    "делаешь": "делаш", "понимаешь": "понимаш", "говоришь": "гршь",
    "дурак": "дурк", "идиот": "идт", "тупой": "туп", "нравится": "нрав",
}


def corrupt_slang(text: str, rng: random.Random, rate: float = 0.75) -> str:
    """Word-level chat shorthand; keeps meaning, wrecks surface forms."""
    words = re.split(r"(\W+)", str(text))
    for i, word in enumerate(words):
        if not word or not word[0].isalpha():
            continue
        low = word.lower()
        if low in _SLANG and rng.random() < rate:
            sub = _SLANG[low]
            words[i] = sub.capitalize() if word[:1].isupper() else sub
    return "".join(words)


# --------------------------------------------------------------------------------------
# attack 3: Latin transliteration
# --------------------------------------------------------------------------------------

_TRANSLIT = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        [
            "a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m",
            "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch",
            "", "y", "", "e", "yu", "ya",
        ],
    )
)


def corrupt_translit(text: str, rng: random.Random) -> str:
    """Cyrillic -> Latin the way people type when a Cyrillic keyboard is missing."""
    out: list[str] = []
    for ch in str(text):
        low = ch.lower()
        if low in _TRANSLIT:
            sub = _TRANSLIT[low]
            out.append(sub.upper() if ch.isupper() and sub else sub)
        else:
            out.append(ch)
    return "".join(out)


# --------------------------------------------------------------------------------------
# combined attack
# --------------------------------------------------------------------------------------


def corrupt_all(text: str, rng: random.Random) -> str:
    """Worst case: shorthand, then transliteration, then typos."""
    return corrupt_typos(corrupt_translit(corrupt_slang(text, rng), rng), rng)


CORRUPTIONS: dict[str, Callable[[str, random.Random], str]] = {
    "clean": lambda text, rng: text,
    "typos": corrupt_typos,
    "slang": corrupt_slang,
    "translit": corrupt_translit,
    "all": corrupt_all,
}


def corrupt_series(texts, kind: str, seed: int = 7) -> list[str]:
    """Apply one named corruption to a whole split, deterministically per index."""
    fn = CORRUPTIONS[kind]
    out = []
    for i, text in enumerate(texts):
        out.append(fn(text, random.Random(seed * 1_000_003 + i)))
    return out


def summarize(original: str, corrupted: str) -> str:
    return f"{original[:90]!r}\n    -> {corrupted[:90]!r}"
